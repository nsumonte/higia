import os
import json
import torch
import logging
import argparse
import random as _random

from tqdm import tqdm
import torch.distributed as dist
from torch.utils.data import Dataset, DataLoader
import wandb
from accelerate import Accelerator
from transformers import set_seed
import shutil
from jinja2 import Template
from collections import Counter, OrderedDict

from transformers import AutoModelForCausalLM, AutoTokenizer
os.umask(0)

logger = logging.getLogger(__name__)
logging.basicConfig(level="INFO")


# ============================================================
#  TAXONOMÍA DE BLOOM - ORDEN DE COMPLEJIDAD COGNITIVA
# ============================================================

BLOOM_ORDER = OrderedDict([
    ("RECORDAR",    0),
    ("COMPRENDER",  1),
    ("APLICAR",     2),
    ("ANALIZAR",    3),
    ("EVALUAR",     4),
    ("CREAR",       5),
])

def get_bloom_level(taxonomy_str):
    if taxonomy_str is None:
        return -1
    return BLOOM_ORDER.get(taxonomy_str.strip().upper(), -1)


# ============================================================
#              CURRICULUM ORDERING (BLOOM)
# ============================================================

def curriculum_order(data, shuffle_within=True, seed=42):
    rng = _random.Random(seed)

    buckets = {name: [] for name in BLOOM_ORDER.keys()}
    unknown_bucket = []

    for da in data:
        tax = da.get("taxonomia_bloom", "").strip().upper()
        if tax in buckets:
            buckets[tax].append(da)
        else:
            unknown_bucket.append(da)

    if shuffle_within:
        for name in buckets:
            rng.shuffle(buckets[name])
        rng.shuffle(unknown_bucket)

    ordered = []
    for name in BLOOM_ORDER.keys():
        count = len(buckets[name])
        if count > 0:
            ordered.extend(buckets[name])
            print(f"    {name:12s}: {count:>7,} ejemplos")

    if unknown_bucket:
        print(f"    {'DESCONOCIDO':12s}: {len(unknown_bucket):>7,} ejemplos (al final)")
        ordered.extend(unknown_bucket)

    print(f"    {'TOTAL':12s}: {len(ordered):>7,} ejemplos en orden curricular")
    return ordered


# ============================================================
#     DATASET SFT MÉDICO - TOKENIZACIÓN ON-THE-FLY
# ============================================================

class Train_dataset(torch.utils.data.Dataset):
    def __init__(self, config, tokenizer, data_list=None):
        self.config = config
        self.tokenizer = tokenizer

        if data_list is not None:
            self.data = data_list
        else:
            with open(config.data_path, encoding="utf-8") as f:
                self.data = json.load(f)

        newdata = []
        for da in self.data:
            if all(k in da for k in ["Pregunta", "Respuesta"]):
                newdata.append(da)
        print("Datos originales:", len(self.data), "| Datos válidos:", len(newdata))
        self.data = newdata

        if hasattr(config, "max_samples") and config.max_samples > 0:
            self.data = self.data[:config.max_samples]
            print(f"Limitando dataset a {len(self.data)} muestras")

        self.max_seq_len = self.config.max_seq_len
        self.debug = 0

        self.taxonomy_labels = [
            da.get("taxonomia_bloom", "DESCONOCIDO").strip().upper()
            for da in self.data
        ]

        chat_template_llama3 = (
            "{% set loop_messages = messages %}"
            "{% for message in loop_messages %}"
            "{% set content = '<|start_header_id|>' + message['role'] + "
            "'<|end_header_id|>\\n\\n'+ message['content'] | trim + '<|eot_id|>' %}"
            "{% if loop.index0 == 0 %}{% set content = bos_token + content %}{% endif %}"
            "{{ content }}"
            "{% endfor %}"
            "{% if add_generation_prompt %}"
            "{{ '<|start_header_id|>assistant<|end_header_id|>\\n\\n' }}"
            "{% endif %}"
        )

        if not tokenizer.chat_template:
            tokenizer.chat_template = chat_template_llama3

        self.template = Template(tokenizer.chat_template)

    def __getitem__(self, index):
        return self.data[index]

    def get_response(self, da):
        if "Razonamiento_Complejo" in da and da["Razonamiento_Complejo"]:
            temp = "## Thinking\n\n{}\n\n## Final Response\n\n{}"
            return temp.format(da["Razonamiento_Complejo"], da["Respuesta"])
        else:
            return da["Respuesta"]

    def get_prompt(self, da):
        q = da["Pregunta"]
        a = self.get_response(da)
        assert q is not None and a is not None, f"q:{q} a:{a}"

        full_input = self.template.render(
            messages=[
                {"role": "user", "content": q},
                {"role": "assistant", "content": a},
            ],
            bos_token=self.tokenizer.bos_token,
            add_generation_prompt=False,
        )
        input_ids = self.tokenizer.encode(full_input, add_special_tokens=False)

        query = self.template.render(
            messages=[{"role": "user", "content": q}],
            bos_token=self.tokenizer.bos_token,
            add_generation_prompt=True,
        )
        query_ids = self.tokenizer.encode(query, add_special_tokens=False)

        labels = [-100] * len(query_ids) + input_ids[len(query_ids):]
        assert len(labels) == len(input_ids)

        return {
            "input_ids": input_ids[-self.max_seq_len:],
            "labels": labels[-self.max_seq_len:],
        }

    def collate_fn(self, batch):
        data = [self.get_prompt(da) for da in batch]
        input_ids = [item["input_ids"] for item in data]
        labels = [item["labels"] for item in data]

        max_len = max(len(x) for x in input_ids)
        max_len = min(max_len, self.max_seq_len)

        input_ids = [
            item[:max_len] + [self.tokenizer.eos_token_id] * (max_len - len(item))
            for item in input_ids
        ]
        labels = [
            item[:max_len] + [-100] * (max_len - len(item))
            for item in labels
        ]

        if self.debug < 3:
            print("\n===== EJEMPLO DEBUG =====")
            print("Input:", self.tokenizer.decode(input_ids[-1]))
            print(
                "Labels:",
                self.tokenizer.decode([0 if x == -100 else x for x in labels[-1]]),
            )
            print("=========================\n")
            self.debug += 1

        return {
            "input_ids": torch.LongTensor(input_ids),
            "labels": torch.LongTensor(labels),
        }

    def __len__(self):
        return len(self.data)


# ============================================================
#                   MÉTRICA
# ============================================================

class SFTMetric:
    def __init__(self, device):
        self.n_step = 0
        self.right = torch.Tensor([0]).to(device=device)
        self.total = torch.Tensor([0]).to(device=device)
        self.total_loss = torch.Tensor([0]).to(device=device)
        self.world_size = dist.get_world_size()

    def __call__(self, logits, labels, loss):
        return self.update(logits, labels, loss)

    def update(self, logits, labels, loss):
        self.n_step += 1
        with torch.no_grad():
            shift_preds = logits[..., :-1, :].argmax(dim=-1)
            shift_labels = labels[..., 1:]
            self.right += (
                (shift_preds == shift_labels)
                .masked_fill(shift_labels.eq(-100), 0)
                .sum()
                .item()
            )
            self.total += (shift_labels != -100).sum().item()
            self.total_loss += loss.item()

    def get_metric(self, reset=True):
        dist.all_reduce(self.right, op=torch.distributed.ReduceOp.SUM)
        dist.all_reduce(self.total, op=torch.distributed.ReduceOp.SUM)
        dist.all_reduce(self.total_loss, op=torch.distributed.ReduceOp.SUM)

        acc = (self.right / self.total).item()
        loss = self.total_loss.item() / (self.world_size * self.n_step)

        if reset:
            self.n_step = 0
            self.right.fill_(0)
            self.total.fill_(0)
            self.total_loss.fill_(0)

        return acc, loss


# ============================================================
#                      LOOP DE ENTRENAMIENTO
# ============================================================

def train(args):

    accelerator = Accelerator(
        mixed_precision="bf16",
        gradient_accumulation_steps=args.gradient_accumulation_steps,
    )

    if accelerator.is_main_process:
        wandb.init(
            project=args.experiment_name,
            config=vars(args),
            dir=args.log_dir,
            mode="online" if args.wandb_online else "offline",
            name=args.experiment_name,
        )

    accelerator.print(f"Args:\n{args}")

    ds_plugin = getattr(accelerator.state, "deepspeed_plugin", None)
    if ds_plugin is not None:
        ds_plugin.deepspeed_config["train_micro_batch_size_per_gpu"] = args.train_bsz_per_gpu
        ds_plugin.deepspeed_config["train_batch_size"] = (
            args.train_bsz_per_gpu * dist.get_world_size() * accelerator.gradient_accumulation_steps
        )

    # ========== CARGAR MODELO ==========
    load_path = args.model_path
    if args.resume_from:
        ckpt_model = os.path.join(args.resume_from, "tfmr")
        if os.path.exists(ckpt_model):
            load_path = ckpt_model
            accelerator.print(f"✓ Cargando modelo desde checkpoint: {load_path}")

    tokenizer = AutoTokenizer.from_pretrained(load_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        load_path, trust_remote_code=True, torch_dtype=torch.bfloat16,
    )
    model.gradient_checkpointing_enable()

    # Paper recommendation: Adam with β2=0.95 for large batch training
    no_decay = ["bias", "LayerNorm.weight"]
    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": args.weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(
        optimizer_grouped_parameters,
        lr=args.learning_rate,
        betas=(0.9, 0.95),  # Paper: β2=0.95 for large batch SFT
    )

    # ========== CARGAR DATASET CON CURRICULUM ==========
    accelerator.print("Cargando dataset...")
    with open(args.data_path, encoding="utf-8") as f:
        raw_data = json.load(f)
    valid_data = [da for da in raw_data if "Pregunta" in da and "Respuesta" in da]
    accelerator.print(f"  Total: {len(raw_data):,} | Válidos: {len(valid_data):,}")
    del raw_data

    accelerator.print("Aplicando curriculum ordering (Bloom)...")
    train_ordered = curriculum_order(valid_data, shuffle_within=True, seed=args.seed)
    del valid_data

    train_dataset = Train_dataset(args, tokenizer, data_list=train_ordered)

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=args.train_bsz_per_gpu,
        shuffle=False,
        drop_last=True,
        collate_fn=train_dataset.collate_fn,
        num_workers=0,
        pin_memory=True,
    )

    num_training_steps = (
        int(len(train_dataloader) * args.n_epochs)
        // accelerator.gradient_accumulation_steps
        // dist.get_world_size()
    )

    # Paper recommendation: constant LR (no cosine decay, no warmup)
    # "using a constant learning rate could simplify the training process
    #  without compromising performance, and may even offer slight improvements"
    if args.warmup_rates > 0:
        from transformers import get_cosine_schedule_with_warmup
        lr_scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(args.warmup_rates * num_training_steps),
            num_training_steps=num_training_steps,
        )
        accelerator.print("  LR Schedule: Cosine with warmup")
    else:
        lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda step: 1.0)
        accelerator.print("  LR Schedule: Constant (paper recommendation)")

    accelerator.print(
        f"Training steps: {num_training_steps} | "
        f"Steps per epoch: {len(train_dataloader) // accelerator.gradient_accumulation_steps // dist.get_world_size()} | "
        f"Effective batch: {args.train_bsz_per_gpu * dist.get_world_size() * accelerator.gradient_accumulation_steps} | "
        f"Curriculum: RECORDAR → CREAR | "
        f"Checkpoint every: {args.save_every} steps"
    )

    model, optimizer, train_dataloader = accelerator.prepare(
        model, optimizer, train_dataloader
    )

    # ========== RESUME ==========
    start_epoch = 0
    start_step = 0
    global_step = 0

    if args.resume_from:
        state_path = os.path.join(args.resume_from, "training_state.pt")
        if os.path.exists(state_path):
            state = torch.load(state_path, weights_only=False)
            start_epoch = state["epoch"]
            start_step = state["step"] + 1
            global_step = state["global_step"]
            accelerator.print(f"  Resumiendo: epoch={start_epoch}, step={start_step}, global_step={global_step}")

    metric = SFTMetric(device=torch.cuda.current_device())

    def save_checkpoint(epoch, step, global_step, is_intermediate=False):
        tag = f"checkpoint-{epoch}-{global_step}"
        save_dir = os.path.join(args.output_dir, tag)

        if accelerator.is_main_process:
            checkpoint_files = [f for f in os.listdir(args.output_dir) if f.startswith("checkpoint-")]
            if args.max_ckpts > 0 and len(checkpoint_files) >= args.max_ckpts:
                checkpoint_files.sort(key=lambda x: os.path.getctime(os.path.join(args.output_dir, x)))
                shutil.rmtree(os.path.join(args.output_dir, checkpoint_files[0]))
                accelerator.print(f"  Eliminado checkpoint antiguo: {checkpoint_files[0]}")

            os.makedirs(save_dir, exist_ok=True)
            output_dir = os.path.join(save_dir, "tfmr")

            if ds_plugin is None or ds_plugin.zero_stage != 3:
                model.save_pretrained(output_dir, state_dict=accelerator.get_state_dict(model))
            tokenizer.save_pretrained(output_dir)

        if ds_plugin is not None and ds_plugin.zero_stage == 3:
            unwrap_model = accelerator.unwrap_model(model)
            unwrap_model.save_pretrained(
                os.path.join(save_dir, "tfmr"),
                is_main_process=accelerator.is_main_process,
                save_function=accelerator.save,
                state_dict=accelerator.get_state_dict(model),
            )

        accelerator.wait_for_everyone()
        accelerator.save(
            {"epoch": epoch, "step": step, "global_step": global_step},
            os.path.join(save_dir, "training_state.pt"),
        )

        ckpt_type = "intermedio" if is_intermediate else "de época"
        accelerator.print(f"✓ Checkpoint {ckpt_type} guardado: {tag}")

    accelerator.print("DeepSpeed config:")
    if ds_plugin is not None:
        accelerator.print(ds_plugin.deepspeed_config)

    model.train()

    # ================== LOOP PRINCIPAL (CURRICULUM) ==================

    for epoch in range(start_epoch, args.n_epochs):
        accelerator.print(f"\n{'='*60}")
        accelerator.print(f"  EPOCH {epoch+1}/{args.n_epochs} — Curriculum: RECORDAR → CREAR")
        accelerator.print(f"{'='*60}")

        if accelerator.is_main_process:
            train_iter = tqdm(
                enumerate(train_dataloader),
                total=len(train_dataloader),
                desc=f"Epoch {epoch+1}/{args.n_epochs}",
            )
        else:
            train_iter = enumerate(train_dataloader)

        for batch_cnt, batch in train_iter:
            if epoch == start_epoch and batch_cnt < start_step:
                if batch_cnt % 1000 == 0 and accelerator.is_main_process:
                    print(f"  Saltando step {batch_cnt}/{start_step}...")
                continue

            if batch_cnt == 1 and epoch == 0:
                torch.cuda.empty_cache()

            input_ids = batch["input_ids"]
            labels = batch["labels"]

            output = model(
                input_ids=input_ids, labels=labels,
                return_dict=True, use_cache=False,
            )
            loss = output.loss

            metric(output.logits, labels, loss)
            acc, train_loss = metric.get_metric()

            accelerator.backward(loss)

            if (global_step + 1) % accelerator.gradient_accumulation_steps == 0:
                optimizer.step()
                pass  # constant LR, no scheduler step needed
                optimizer.zero_grad()

            global_step += 1

            if accelerator.is_main_process:
                approx_idx = min(batch_cnt * args.train_bsz_per_gpu, len(train_dataset.taxonomy_labels) - 1)
                current_tax = train_dataset.taxonomy_labels[approx_idx] if approx_idx >= 0 else "?"

                train_iter.set_postfix(
                    bloom=current_tax[:4],
                    loss=round(train_loss, 3),
                    acc=round(acc, 3),
                    len=len(input_ids[0]),
                    lr=f"{args.learning_rate}",
                )

            # ==================== LOGGING W&B ====================
            if accelerator.is_main_process and global_step % args.log_every == 0:
                mem_alloc = torch.cuda.memory_allocated() / 1024**3 if torch.cuda.is_available() else 0
                mem_reserved = torch.cuda.memory_reserved() / 1024**3 if torch.cuda.is_available() else 0

                pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
                with torch.no_grad():
                    mask = (input_ids != pad_id)
                    seq_len_mean = mask.sum(dim=1).float().mean().item()
                    seq_len_max = mask.sum(dim=1).max().item()
                    tokens_in_batch = int(mask.sum().item())

                # Gradient norm logging (paper: early dynamics predict final perf)
                total_norm = 0.0
                for p in model.parameters():
                    if p.grad is not None:
                        total_norm += p.grad.data.float().norm(2).item() ** 2
                grad_norm = total_norm ** 0.5

                approx_idx = min(batch_cnt * args.train_bsz_per_gpu, len(train_dataset.taxonomy_labels) - 1)
                bloom_level = get_bloom_level(train_dataset.taxonomy_labels[approx_idx]) if approx_idx >= 0 else -1

                wandb.log({
                    "train/loss": train_loss,
                    "train/accuracy": acc,
                    "train/lr": args.learning_rate,
                    "train/grad_norm": grad_norm,
                    "batch/seq_len_mean": seq_len_mean,
                    "batch/seq_len_max": seq_len_max,
                    "batch/tokens_in_batch": tokens_in_batch,
                    "memory/gpu_allocated_gb": mem_alloc,
                    "memory/gpu_reserved_gb": mem_reserved,
                    "train/epoch": epoch,
                    "train/global_step": global_step,
                    "curriculum/bloom_level": bloom_level,
                    "curriculum/bloom_name": train_dataset.taxonomy_labels[approx_idx] if approx_idx >= 0 else "UNK",
                }, step=global_step)

            # ==================== CHECKPOINT INTERMEDIO ====================
            if args.save_every > 0 and global_step % args.save_every == 0 and global_step > 0:
                accelerator.print(f"\n💾 Guardando checkpoint intermedio (step {global_step})...")
                save_checkpoint(epoch, batch_cnt, global_step, is_intermediate=True)

        # Checkpoint al final de cada época
        accelerator.wait_for_everyone()
        save_checkpoint(epoch, batch_cnt, global_step, is_intermediate=False)

    if accelerator.is_main_process:
        wandb.finish()
        print("✓ Entrenamiento completado.")


# ============================================================
#                           MAIN
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SFT Higia v3 - Paper-Guided Training")

    parser.add_argument("--experiment_name", type=str, default="sft_stage1_higia")
    parser.add_argument("--model_path", required=True, type=str)
    parser.add_argument("--data_path", required=True, type=str)
    parser.add_argument("--max_samples", type=int, default=0)

    parser.add_argument("--output_dir", default="./ckpts", type=str)
    parser.add_argument("--max_ckpts", default=5, type=int)
    parser.add_argument("--log_dir", default="./train_logs", type=str)
    parser.add_argument("--max_seq_len", default=2560, type=int)
    parser.add_argument("--gradient_accumulation_steps", default=30, type=int)
    parser.add_argument("--train_bsz_per_gpu", default=16, type=int)
    parser.add_argument("--weight_decay", default=0.1, type=float)
    parser.add_argument("--learning_rate", default=2e-5, type=float)
    parser.add_argument("--warmup_rates", default=0.0, type=float)
    parser.add_argument("--n_epochs", default=3, type=int)
    parser.add_argument("--log_every", default=10, type=int)
    parser.add_argument("--save_every", default=500, type=int)

    parser.add_argument("--resume_from", default="", type=str)
    parser.add_argument("--wandb_online", action="store_true")
    parser.add_argument("--seed", default=42, type=int)

    args = parser.parse_args()
    args.log_dir = os.path.join(args.log_dir, args.experiment_name)
    args.output_dir = os.path.join(args.output_dir, args.experiment_name)

    os.makedirs(args.log_dir, exist_ok=True)
    os.makedirs(args.output_dir, exist_ok=True)

    set_seed(args.seed)
    train(args)
