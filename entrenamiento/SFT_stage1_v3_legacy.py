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
from transformers import set_seed, get_constant_schedule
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

def curriculum_order(data, shuffle_within=True, seed=42, verbose=True):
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
            if verbose:
                print(f"    {name:12s}: {count:>7,} ejemplos")

    if unknown_bucket:
        if verbose:
            print(f"    {'DESCONOCIDO':12s}: {len(unknown_bucket):>7,} ejemplos (al final)")
        ordered.extend(unknown_bucket)

    if verbose:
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

        self._recompute_taxonomy_labels()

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

        # [SALAMANDRA] ChatML OFICIAL de Salamandra (mismo que su instruct):
        # <|im_start|>{role}\n...<|im_end|>, con turno de sistema y parada en <|im_end|>.
        # El vocab del base (256k, compartido con el instruct) YA incluye <|im_start|>
        # y <|im_end|>, así que no hay que añadir tokens ni hacer resize. El cuerpo del
        # turno assistant sigue llevando ## Thinking / ## Final Response.
        # La query (add_generation_prompt) es prefijo estricto del render completo.
        chat_template_salamandra = (
            "{{ '<|im_start|>system\\n' + system_message + '<|im_end|>\\n' }}"
            "{% for message in messages %}"
            "{% if message['role'] == 'user' %}"
            "{{ '<|im_start|>user\\n' + message['content'] + '<|im_end|>\\n' }}"
            "{% elif message['role'] == 'assistant' %}"
            "{{ '<|im_start|>assistant\\n' + message['content'] + '<|im_end|>' }}"
            "{% endif %}"
            "{% endfor %}"
            "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
        )

        self.system_prompt = getattr(
            config, "system_prompt",
            "Eres un asistente médico experto. Responde de forma precisa y razonada.",
        )

        style = getattr(config, "prompt_style", "auto")

        if style == "salamandra":
            # Verificar que los tokens ChatML existen de verdad (single-token).
            unk = getattr(tokenizer, "unk_token_id", None)
            for tok_str in ["<|im_start|>", "<|im_end|>"]:
                tid = tokenizer.convert_tokens_to_ids(tok_str)
                if tid is None or tid == unk:
                    raise ValueError(
                        f"prompt_style=salamandra pero '{tok_str}' NO es un token único del "
                        f"tokenizer (id={tid}). Salamandra ChatML lo requiere. Si de verdad no "
                        f"existe, habría que añadirlo con add_special_tokens + resize_token_embeddings, "
                        f"o usar --prompt_style llama3."
                    )
            print("✓ prompt_style=salamandra — ChatML oficial, parada = <|im_end|>.")
            chosen = chat_template_salamandra
        elif style == "llama3":
            print("✓ prompt_style=llama3 — plantilla Llama3 (<|start_header_id|>).")
            chosen = chat_template_llama3
        elif style == "chatml":
            print("✓ prompt_style=chatml — usando ChatML del tokenizer.")
            if not tokenizer.chat_template:
                raise ValueError("prompt_style=chatml pero el tokenizer no trae chat_template ChatML.")
            chosen = tokenizer.chat_template
        else:  # auto
            if tokenizer.chat_template:
                print("✓ prompt_style=auto — usando chat_template propio del tokenizer.")
                chosen = tokenizer.chat_template
            else:
                raise ValueError(
                    "prompt_style=auto pero el tokenizer NO trae chat_template. "
                    "Para un base sin plantilla (p.ej. salamandra-7b) pasa --prompt_style salamandra "
                    "(o llama3), NO dejes que caiga a un fallback silencioso."
                )

        tokenizer.chat_template = chosen
        self.template = Template(chosen)

    def _recompute_taxonomy_labels(self):
        # [FASE 1d] recalcular etiquetas de bloom tras cada reordenamiento por época,
        # para que el logging de W&B (curriculum/bloom_*) refleje el orden vigente.
        self.taxonomy_labels = [
            da.get("taxonomia_bloom", "DESCONOCIDO").strip().upper()
            for da in self.data
        ]

    def set_data(self, data_list):
        # [FASE 1d] reemplazar el orden de la época y refrescar etiquetas.
        self.data = data_list
        self._recompute_taxonomy_labels()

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
            eos_token=self.tokenizer.eos_token,
            system_message=self.system_prompt,
            add_generation_prompt=False,
        )
        input_ids = self.tokenizer.encode(full_input, add_special_tokens=False)

        query = self.template.render(
            messages=[{"role": "user", "content": q}],
            bos_token=self.tokenizer.bos_token,
            eos_token=self.tokenizer.eos_token,
            system_message=self.system_prompt,
            add_generation_prompt=True,
        )
        query_ids = self.tokenizer.encode(query, add_special_tokens=False)

        labels = [-100] * len(query_ids) + input_ids[len(query_ids):]
        assert len(labels) == len(input_ids)

        # ============================================================
        # [FASE 1c] TRUNCADO POR LA DERECHA (antes: input_ids[-max:])
        # ------------------------------------------------------------
        # El truncado por la izquierda cortaba el INICIO de la pregunta
        # cuando el ejemplo excedía max_seq_len. En un QA eso puede dejar
        # la pregunta incompleta. Truncamos por la derecha para preservar
        # siempre el prompt (pregunta) intacto; lo que se pierde es la cola
        # del razonamiento, no el enunciado.
        # ============================================================
        # ============================================================
        # [FASE 1c + FIX EOS] Truncado que SIEMPRE preserva:
        #   (1) la pregunta completa, y
        #   (2) el FINAL de la respuesta, incluyendo el <|im_end|> de parada.
        # Si el ejemplo excede max_seq_len, se recorta el INICIO del razonamiento
        # (## Thinking), nunca la respuesta final ni el token de parada.
        # Motivo: truncar por la derecha cortaría el <|im_end|> en CoT largos, y
        # entrenar secuencias sin token de parada empuja al modelo a NO parar
        # (reintroduce el bucle tipo qwen_v1). Cuanto más bajo el max_seq_len,
        # más importa esto.
        # ============================================================
        if len(input_ids) > self.max_seq_len:
            n_query = len(query_ids)
            budget = self.max_seq_len - n_query
            if budget <= 0:
                # Caso extremo: la pregunta sola ya excede el límite.
                input_ids = input_ids[: self.max_seq_len]
                labels = labels[: self.max_seq_len]
            else:
                answer_ids = input_ids[n_query:]
                answer_tail = answer_ids[-budget:]        # conserva final + <|im_end|>
                input_ids = input_ids[:n_query] + answer_tail
                labels = [-100] * n_query + answer_tail

        return {
            "input_ids": input_ids,
            "labels": labels,
        }

    def collate_fn(self, batch):
        data = [self.get_prompt(da) for da in batch]
        input_ids = [item["input_ids"] for item in data]
        labels = [item["labels"] for item in data]

        max_len = max(len(x) for x in input_ids)
        max_len = min(max_len, self.max_seq_len)

        # [FIX] pad con pad_token (si no hay, eos) y construimos attention_mask.
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id

        real_lens = [min(len(x), max_len) for x in input_ids]

        input_ids = [
            item[:max_len] + [pad_id] * (max_len - len(item))
            for item in input_ids
        ]
        labels = [
            item[:max_len] + [-100] * (max_len - len(item))
            for item in labels
        ]
        attention_mask = [
            [1] * n + [0] * (max_len - n)
            for n in real_lens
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
            "attention_mask": torch.LongTensor(attention_mask),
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
        # [FASE 1a] Bajo DeepSpeed el clipping lo ENFORZA el engine vía este campo.
        # Lo fijamos aquí (y también está en configs/ds_zero3.json) para que sea
        # explícito y no quede en "auto".
        ds_plugin.deepspeed_config["gradient_clipping"] = args.max_grad_norm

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

    # ============================================================
    # [FIX EOS] Asegurar un token de parada correcto en TODOS los checkpoints
    # guardados (se heredan del base; si está mal, reaparece el bucle al evaluar).
    #   - ChatML/Qwen: añadir <|im_end|> (248046) además del eos nativo.
    #   - Salamandra/llama3/otros: usar el EOS nativo del tokenizer (</s>).
    # (No afecta el entrenamiento; solo la generación posterior.)
    # ============================================================
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
        accelerator.print(f"  pad_token no definido -> usando eos ({tokenizer.eos_token_id})")

    try:
        gen_cfg = model.generation_config
        eos = gen_cfg.eos_token_id
        if eos is None:
            eos = []
        elif isinstance(eos, int):
            eos = [eos]
        else:
            eos = list(eos)
        # Siempre garantizar el eos nativo.
        if tokenizer.eos_token_id is not None and tokenizer.eos_token_id not in eos:
            eos.append(tokenizer.eos_token_id)

        # Para ChatML (Qwen y Salamandra): añadir <|im_end|> si existe.
        if args.prompt_style in ("chatml", "auto", "salamandra"):
            im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
            unk_id = getattr(tokenizer, "unk_token_id", None)
            if im_end_id is not None and im_end_id != unk_id and im_end_id not in eos:
                eos.append(im_end_id)

        gen_cfg.eos_token_id = eos
        accelerator.print(f"  ✓ generation_config.eos_token_id -> {eos} (prompt_style={args.prompt_style})")
    except Exception as e:
        accelerator.print(f"  (aviso) no pude ajustar el eos: {e}")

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

    # ========== CARGAR DATASET ==========
    accelerator.print("Cargando dataset...")
    with open(args.data_path, encoding="utf-8") as f:
        raw_data = json.load(f)
    valid_data = [da for da in raw_data if "Pregunta" in da and "Respuesta" in da]
    accelerator.print(f"  Total: {len(raw_data):,} | Válidos: {len(valid_data):,}")
    del raw_data

    # base_data conserva TODOS los ejemplos; el orden curricular se recalcula por época.
    base_data = valid_data

    # Orden inicial (época start_epoch) para instanciar el dataset y medir longitudes.
    accelerator.print("Aplicando curriculum ordering (Bloom) — época inicial...")
    train_ordered = curriculum_order(base_data, shuffle_within=True, seed=args.seed)
    train_dataset = Train_dataset(args, tokenizer, data_list=train_ordered)

    def build_epoch_dataloader(epoch):
        # [FASE 1d] Curriculum RECORDAR→CREAR pero con baraja intra-bucket distinta
        # por época (seed = args.seed + epoch). Evita que las 3 épocas terminen SIEMPRE
        # con el mismo bloque CREAR (CoT largo), que sesgaba los gradientes finales
        # hacia respuestas verbosas / overthinking.
        ordered = curriculum_order(
            base_data, shuffle_within=True, seed=args.seed + epoch,
            verbose=accelerator.is_main_process,
        )
        train_dataset.set_data(ordered)
        loader = DataLoader(
            train_dataset,
            batch_size=args.train_bsz_per_gpu,
            shuffle=False,
            drop_last=True,
            collate_fn=train_dataset.collate_fn,
            num_workers=0,
            pin_memory=True,
        )
        return accelerator.prepare(loader)

    # Dataloader de referencia (solo para dimensionar el scheduler de LR).
    ref_dataloader = build_epoch_dataloader(0)

    # [FIX] Pasos de optimizador totales. lr_scheduler.step() se llama 1x por paso
    # de optimizador y por proceso; el dataloader preparado por accelerate ya viene
    # SHARDED por GPU, así que NO hay que dividir otra vez por world_size (hacerlo
    # subdimensionaba el schedule y el cosine caía a ~0 tras ~1/world_size del run).
    steps_per_epoch = len(ref_dataloader) // accelerator.gradient_accumulation_steps
    num_training_steps = steps_per_epoch * args.n_epochs

    # ============================================================
    # [FASE 1b] LR SCHEDULE: warmup + cosine decay (antes: constante).
    # ------------------------------------------------------------
    # Para un base fuerte (Qwen), LR 2e-5 constante sin warmup acelera la
    # over-memorization y degrada la calibración. Recomendado: LR ~1e-5 con
    # warmup 3–5% + decay cosine. Si warmup_rates=0 se cae al schedule constante
    # original (para reproducir el run previo).
    # ============================================================
    if args.warmup_rates > 0:
        from transformers import get_cosine_schedule_with_warmup
        lr_scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(args.warmup_rates * num_training_steps),
            num_training_steps=num_training_steps,
        )
        accelerator.print(
            f"  LR Schedule: Cosine + warmup ({args.warmup_rates:.0%} de {num_training_steps} pasos)"
        )
    else:
        lr_scheduler = get_constant_schedule(optimizer)
        accelerator.print("  LR Schedule: Constant (modo reproducción del run previo)")

    accelerator.print(
        f"Training steps: {num_training_steps} | "
        f"Steps por época: {steps_per_epoch} | "
        f"Batch efectivo: {args.train_bsz_per_gpu * dist.get_world_size() * accelerator.gradient_accumulation_steps} | "
        f"LR: {args.learning_rate:g} | grad_clip: {args.max_grad_norm} | "
        f"Curriculum: RECORDAR → CREAR (rebarajado por época) | "
        f"Checkpoint cada: {args.save_every} steps"
    )

    # Preparamos SOLO modelo + optimizador aquí; los dataloaders se preparan por época.
    model, optimizer = accelerator.prepare(model, optimizer)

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

    # Bajo DeepSpeed el clipping lo hace el engine (gradient_clipping en el config).
    # En el resto de backends (DDP/single-GPU) lo aplicamos manualmente.
    use_manual_clip = (ds_plugin is None)

    # ================== LOOP PRINCIPAL (CURRICULUM) ==================

    for epoch in range(start_epoch, args.n_epochs):
        accelerator.print(f"\n{'='*60}")
        accelerator.print(f"  EPOCH {epoch+1}/{args.n_epochs} — Curriculum: RECORDAR → CREAR (seed {args.seed + epoch})")
        accelerator.print(f"{'='*60}")

        # [FASE 1d] Dataloader de la época (orden curricular con baraja propia).
        # La época inicial ya está construida en ref_dataloader; para el resto
        # (o al reanudar) reconstruimos con el seed correspondiente.
        if epoch == 0 and not args.resume_from:
            train_dataloader = ref_dataloader
        else:
            train_dataloader = build_epoch_dataloader(epoch)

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
            attention_mask = batch["attention_mask"]

            output = model(
                input_ids=input_ids, attention_mask=attention_mask, labels=labels,
                return_dict=True, use_cache=False,
            )
            loss = output.loss

            metric(output.logits, labels, loss)
            acc, train_loss = metric.get_metric()

            accelerator.backward(loss)

            if (global_step + 1) % accelerator.gradient_accumulation_steps == 0:
                # [FASE 1a] Gradient clipping (piso de seguridad contra spikes que
                # corrompen el estado de momentum de Adam). Con DeepSpeed lo hace el
                # engine; aquí solo para backends no-DeepSpeed.
                if use_manual_clip and args.max_grad_norm > 0:
                    accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()
                lr_scheduler.step()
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
                    lr=f"{lr_scheduler.get_last_lr()[0]:.1e}",
                )

            # ==================== LOGGING W&B ====================
            if accelerator.is_main_process and global_step % args.log_every == 0:
                mem_alloc = torch.cuda.memory_allocated() / 1024**3 if torch.cuda.is_available() else 0
                mem_reserved = torch.cuda.memory_reserved() / 1024**3 if torch.cuda.is_available() else 0

                with torch.no_grad():
                    seq_len_mean = attention_mask.sum(dim=1).float().mean().item()
                    seq_len_max = attention_mask.sum(dim=1).max().item()
                    tokens_in_batch = int(attention_mask.sum().item())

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
                    "train/lr": lr_scheduler.get_last_lr()[0],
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

        # reset del start_step para épocas siguientes tras un resume
        start_step = 0

    if accelerator.is_main_process:
        wandb.finish()
        print("✓ Entrenamiento completado.")


# ============================================================
#                           MAIN
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SFT Higia v3 - Fase 1 (Qwen3.5-9B)")

    parser.add_argument("--experiment_name", type=str, default="sft_stage1_higia_qwen_v3")
    parser.add_argument("--model_path", required=True, type=str)
    parser.add_argument("--data_path", required=True, type=str)
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument(
        "--prompt_style", type=str, default="auto",
        choices=["auto", "chatml", "salamandra", "llama3"],
        help="auto=usa chat_template del tokenizer; chatml=Qwen; salamandra=ChatML oficial de Salamandra; llama3=fallback Llama",
    )
    parser.add_argument(
        "--system_prompt", type=str,
        default="Eres un asistente médico experto. Responde de forma precisa y razonada.",
        help="Mensaje de sistema (usado por la plantilla salamandra ChatML).",
    )

    parser.add_argument("--output_dir", default="./ckpts", type=str)
    parser.add_argument("--max_ckpts", default=5, type=int)
    parser.add_argument("--log_dir", default="./train_logs", type=str)
    parser.add_argument("--max_seq_len", default=4096, type=int)
    parser.add_argument("--gradient_accumulation_steps", default=30, type=int)
    parser.add_argument("--train_bsz_per_gpu", default=16, type=int)
    parser.add_argument("--weight_decay", default=0.1, type=float)

    # [FASE 1b] LR más bajo por defecto (antes 2e-5) + warmup activado (antes 0.0).
    parser.add_argument("--learning_rate", default=1e-5, type=float)
    parser.add_argument("--warmup_rates", default=0.03, type=float)
    # [FASE 1a] clipping (antes inexistente).
    parser.add_argument("--max_grad_norm", default=1.0, type=float)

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