import os
import json
import torch
import logging
import argparse
import random as _random

from tqdm import tqdm
import torch.distributed as dist
from torch.utils.data import Dataset, DataLoader
import math
import wandb
from accelerate import Accelerator
from transformers import set_seed, get_constant_schedule
import shutil
from jinja2 import Template
from collections import Counter, OrderedDict

from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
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

def agrupar_por_longitud(data, bsz_global, ventana=50, seed=42, verbose=True,
                         bsz_gpu=None):
    """[LENGTH GROUPING] Reordena para que cada batch tenga longitudes parecidas.

    El collator hace padding al maximo del batch, asi que juntar un ejemplo de
    3000 tokens con uno de 200 desperdicia 2800. Medido sobre el corpus v7 con
    bsz/gpu=2: 31.4% de padding con orden aleatorio, 2.9% agrupando.

    No es packing: los ejemplos siguen separados. El packing no se puede usar
    aqui porque 24 de las 32 capas de Qwen3.5 son atencion lineal y su estado
    recurrente no se puede resetear con una mascara.

    La longitud se estima por caracteres: tokenizar el corpus entero en cada
    epoca costaria mas que el padding ahorrado, y para ordenar basta el orden
    relativo.
    """
    import random as _r
    if bsz_global <= 1 or len(data) < bsz_global * 2:
        return data
    rng = _r.Random(seed)

    def _largo(da):
        return (len(da.get("Pregunta") or "")
                + len(da.get("Razonamiento_Complejo") or "")
                + len(da.get("Respuesta") or ""))

    paso = bsz_global * ventana
    batches = []
    for i in range(0, len(data), paso):
        trozo = sorted(data[i:i + paso], key=_largo)
        for j in range(0, len(trozo), bsz_global):
            batches.append(trozo[j:j + bsz_global])
    # barajar el ORDEN de los batches: si no, la epoca iria de corto a largo,
    # que es un curriculum de longitud que nadie pidio
    rng.shuffle(batches)
    fuera = [da for b in batches for da in b]
    if verbose:
        import statistics as _s
        def _pad(bs):
            t = p = 0
            for b in bs:
                mx = max(_largo(x) for x in b)
                t += mx * len(b); p += mx * len(b) - sum(_largo(x) for x in b)
            return p / t if t else 0
        # el padding REAL lo paga el collator sobre el micro-batch de CADA GPU
        # (bsz_gpu), no sobre el batch global: medirlo a granularidad global
        # infla tanto la linea base como la mejora.
        b = bsz_gpu or bsz_global
        _mk = lambda d: [d[i:i + b] for i in range(0, len(d) - b + 1, b)]
        print(f"    [length-grouping] batch global={bsz_global} (por GPU={b}) "
              f"ventana={ventana} | padding por GPU "
              f"{_pad(_mk(data)):.1%} -> {_pad(_mk(fuera)):.1%}")
    return fuera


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

        # [FORMATO nativo] markdown = comportamiento historico; native = canal
        # <think> de Qwen. getattr para que un config viejo siga funcionando.
        self.response_format = getattr(config, "response_format", "markdown")
        print(f"✓ response_format={self.response_format}")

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
                # [FIX assert] La comprobación de arriba NO basta y por eso el run de
                # julio salió roto: convert_tokens_to_ids() consulta el vocabulario
                # directo y devuelve 5 para '<|im_end|>', pero la plantilla se renderiza
                # como TEXTO y se tokeniza después — y ahí se parte en 7 subwords
                # ['<','|','im','_','end','|','>'] porque el token no está registrado
                # como added/special. El modelo aprende esa secuencia, nunca el id 5,
                # y eos_token_id no dispara jamás en generación.
                ids = tokenizer.encode(tok_str, add_special_tokens=False)
                if len(ids) != 1:
                    raise ValueError(
                        f"prompt_style=salamandra: '{tok_str}' está en el vocabulario (id={tid}) "
                        f"pero al codificar TEXTO se parte en {len(ids)} subwords: {ids}. "
                        f"Entrenar así produce un modelo que emite la cadena literal y nunca el "
                        f"token de parada (fue el bug de higia_salamandra7b_runA_fase1).\n"
                        f"Arréglalo ANTES de entrenar, registrándolos como tokens añadidos:\n"
                        f"  tokenizer.add_special_tokens({{'additional_special_tokens': "
                        f"['<|im_start|>','<|im_end|>']}})\n"
                        f"Los ids 4 y 5 ya existen, así que NO hace falta resize_token_embeddings."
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
        self.taxonomy_labels = [
            da.get("taxonomia_bloom", "DESCONOCIDO").strip().upper()
            for da in self.data
        ]

    def set_data(self, data_list):
        self.data = data_list
        self._recompute_taxonomy_labels()

    def __getitem__(self, index):
        return self.data[index]

    def get_response(self, da):
        cot = da.get("Razonamiento_Complejo") or ""

        # [FORMATO nativo] el razonamiento va DENTRO del canal <think> de Qwen.
        # La plantilla de Qwen3.5 reconoce el <think>...</think> embebido en el
        # content y lo re-emite en el canal, asi que no hay que tocarla.
        # Sin CoT se emite el canal vacio explicito, que es lo que la plantilla
        # produce igual con enable_thinking=False: asi TODOS los ejemplos tienen
        # la misma estructura y el modelo nunca ve un prefijo ambiguo.
        if self.response_format == "native":
            if cot:
                return "<think>\n{}\n</think>\n\n{}".format(cot, da["Respuesta"])
            return "<think>\n\n</think>\n\n{}".format(da["Respuesta"])

        if cot:
            temp = "## Thinking\n\n{}\n\n## Final Response\n\n{}"
            return temp.format(cot, da["Respuesta"])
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
        query = self.template.render(
            messages=[{"role": "user", "content": q}],
            bos_token=self.tokenizer.bos_token,
            eos_token=self.tokenizer.eos_token,
            system_message=self.system_prompt,
            add_generation_prompt=True,
        )

        # [FORMATO nativo] tokenizacion POR CONSTRUCCION. Antes se hacia
        # `labels = [-100]*len(query_ids) + input_ids[len(query_ids):]`, que
        # supone que encode(full_input) empieza con encode(query). No es cierto:
        # query termina en '<think>\n' y full_input sigue con '\n</think>', y el
        # BPE fusiona los dos saltos en un token '\n\n' -- los prefijos divergen
        # en la posicion 10 de 11 y la frontera de labels caia DENTRO de
        # </think>. Cortando por string y concatenando los ids, el prefijo
        # supervisado es exactamente la secuencia que la evaluacion entrega.
        if not full_input.startswith(query):
            raise ValueError(
                "[FORMATO] full_input no empieza con query; la plantilla cambio "
                "y el enmascarado de labels seria incorrecto.\n"
                f"  query : {query[-80:]!r}\n  full  : {full_input[:len(query)][-80:]!r}"
            )
        query_ids = self.tokenizer.encode(query, add_special_tokens=False)
        resp_ids = self.tokenizer.encode(full_input[len(query):],
                                        add_special_tokens=False)
        input_ids = query_ids + resp_ids
        labels = [-100] * len(query_ids) + resp_ids
        assert len(labels) == len(input_ids)

        # [MASK THINK] En los registros SIN razonamiento el canal se emite vacio
        # (`<think>\n\n</think>`) para que todos los ejemplos tengan la misma
        # estructura. Pero esos tokens no deben recibir gradiente: con ~164k
        # registros de conocimiento contra ~14k con CoT, entrenar el cierre
        # vacio enseña "abre y cierra el canal sin pensar", que es lo contrario
        # de lo que se busca. Los hechos entran sin decir nada sobre si toca
        # razonar; la loss cae solo desde la respuesta.
        #
        # La apertura `<think>\n` ya esta en el prompt (query termina ahi), asi
        # que solo hay que tapar el cierre. Se avanza decodificando y se PARA
        # ANTES del token que cruza la frontera: el BPE puede fusionar el
        # `\n\n` final con el primer token de la respuesta, y dejar un salto
        # sin enmascarar es inocuo mientras que comerse el primer token de la
        # respuesta no lo es.
        if self.response_format == "native" and not (
                da.get("Razonamiento_Complejo") or ""):
            _cierre = "\n</think>\n\n"
            _k = 0
            while _k < len(resp_ids):
                _txt = self.tokenizer.decode(resp_ids[: _k + 1])
                if len(_txt) > len(_cierre):
                    break
                if not _cierre.startswith(_txt):
                    break
                _k += 1
            for _j in range(_k):
                labels[len(query_ids) + _j] = -100

        if len(input_ids) > self.max_seq_len:
            n_query = len(query_ids)
            budget = self.max_seq_len - n_query
            if budget <= 0:
                input_ids = input_ids[: self.max_seq_len]
                labels = labels[: self.max_seq_len]
            else:
                answer_ids = input_ids[n_query:]
                answer_tail = answer_ids[-budget:]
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


# ============================================================
#  [TOP-K PARTIAL SFT]  Entrenar solo el bloque superior de capas
# ============================================================

def _p_numel(p):
    """Numero real de elementos de un parametro.

    Bajo DeepSpeed ZeRO-3 con zero3_init_flag=true los parametros llegan ya
    particionados y p.numel() devuelve 0; el tamano real vive en p.ds_numel.
    Sin esto el reporte de "params entrenables" saldria 0.00B y parece un bug.
    """
    n = getattr(p, "ds_numel", None)
    return n if n else p.numel()


def _find_decoder_layers(model):
    """Localiza la ModuleList de capas del decoder sin asumir la arquitectura.

    Necesario porque no toda familia expone model.model.layers: hay modelos con
    el bloque de texto anidado (model.language_model.layers) y otros con nombres
    heredados de GPT-2 (transformer.h).

    Devuelve (layers, modulo_padre, ruta).
    """
    import torch.nn as nn

    RUTAS = (
        "model.layers",
        "layers",
        "transformer.h",
        "model.decoder.layers",
        "model.language_model.layers",
        "language_model.model.layers",
        "model.transformer.h",
    )

    def resolve(path):
        obj = model
        for part in path.split("."):
            obj = getattr(obj, part, None)
            if obj is None:
                return None
        return obj

    for path in RUTAS:
        obj = resolve(path)
        if isinstance(obj, nn.ModuleList) and len(obj) > 0:
            parent = resolve(path.rsplit(".", 1)[0]) if "." in path else model
            return obj, parent, path

    # Fallback: buscar la ModuleList de bloques homogeneos mas superficial.
    # Se excluyen las listas de expertos: en un MoE hay mas expertos (60) que
    # capas (24), asi que sin este filtro elegiriamos la lista equivocada.
    cands = []
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.ModuleList) or len(mod) < 4:
            continue
        if "expert" in name.lower():
            continue
        tipos = {type(m).__name__ for m in mod}
        if len(tipos) <= 2:
            cands.append((name.count("."), -len(mod), name, mod))
    if cands:
        cands.sort()
        _, _, name, mod = cands[0]
        parent_path = name.rsplit(".", 1)[0] if "." in name else None
        parent = model
        if parent_path:
            for part in parent_path.split("."):
                parent = getattr(parent, part)
        return mod, parent, name + " (por busqueda)"

    raise ValueError(
        "No pude localizar la ModuleList de capas del decoder. "
        "Inspecciona la estructura imprimiendo los nombres de las ModuleList "
        "del modelo con named_modules(), y agrega la ruta correcta a la tupla "
        "RUTAS dentro de _find_decoder_layers()."
    )


def freeze_bottom(model, train_top_frac, train_lm_head=True, printer=print):
    """Congela todo el modelo excepto el top `train_top_frac` de capas del decoder.

    Descongela ademas la norm final (alimenta al lm_head) y, si los embeddings
    NO estan atados, el lm_head.

    Devuelve (primera_capa_entrenable, n_capas_totales).
    """
    layers, base, ruta = _find_decoder_layers(model)

    n_layers = len(layers)
    n_train = max(1, int(round(train_top_frac * n_layers)))
    first = n_layers - n_train

    # (a) congelar TODO
    for p in model.parameters():
        p.requires_grad_(False)

    # (b) descongelar el bloque superior
    for i in range(first, n_layers):
        for p in layers[i].parameters():
            p.requires_grad_(True)

    # (c) norm final
    fnorm = None
    for cand in ("norm", "final_layernorm", "ln_f", "final_norm", "norm_f"):
        fnorm = getattr(base, cand, None)
        if fnorm is not None:
            break
    if fnorm is not None:
        for p in fnorm.parameters():
            p.requires_grad_(True)

    # (d) lm_head — OJO con embeddings atados
    tied = bool(getattr(model.config, "tie_word_embeddings", False))
    head_state = "congelado"
    if train_lm_head and hasattr(model, "lm_head"):
        if tied:
            head_state = "OMITIDO (tie_word_embeddings=True)"
            printer(
                "  ADVERTENCIA: tie_word_embeddings=True. Descongelar lm_head "
                "arrastraria la matriz de embeddings de entrada y el grafo de "
                "gradientes llegaria hasta la capa 0, anulando el ahorro y "
                "tocando justo la parte mas sensible al forgetting. Se omite."
            )
        else:
            for p in model.lm_head.parameters():
                p.requires_grad_(True)
            head_state = "entrenable"

    tr = sum(_p_numel(p) for p in model.parameters() if p.requires_grad)
    tot = sum(_p_numel(p) for p in model.parameters())

    printer("=" * 64)
    printer("  [TOP-K PARTIAL SFT]")
    printer(f"  ruta de las capas  : {ruta}")
    printer(f"  capas totales      : {n_layers}")
    printer(f"  capas entrenables  : {first}..{n_layers - 1}  "
            f"({n_train} capas = {n_train / n_layers:.0%})")
    printer(f"  norm final         : "
            f"{'entrenable' if fnorm is not None else 'NO ENCONTRADA'}")
    printer(f"  lm_head            : {head_state}")
    printer(f"  params entrenables : {tr / 1e9:.3f}B / {tot / 1e9:.3f}B "
            f"= {tr / max(tot, 1):.1%}")
    printer("=" * 64)

    if tr == 0:
        raise RuntimeError(
            "0 parametros entrenables tras congelar. Abortando antes de quemar GPU."
        )
    return first, n_layers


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
        ds_plugin.deepspeed_config["gradient_clipping"] = args.max_grad_norm

    # ========== CARGAR MODELO ==========
    load_path = args.model_path
    if args.resume_from:
        ckpt_model = os.path.join(args.resume_from, "tfmr")
        if os.path.exists(ckpt_model):
            load_path = ckpt_model
            accelerator.print(f"✓ Cargando modelo desde checkpoint: {load_path}")

    tokenizer = AutoTokenizer.from_pretrained(load_path, trust_remote_code=True)
    # ============================================================
    # [MoE] Activar output_router_logits SOLO si el modelo es MoE (num_experts).
    # Sin este flag, output.loss = solo cross-entropy, SIN la aux_loss de balanceo
    # de carga -> el router puede colapsar durante el SFT (fallo silencioso).
    # Con él, qwen2_moe suma internamente CE + router_aux_loss_coef * aux_loss.
    # Para modelos densos (Qwen3.5, Salamandra) no tiene num_experts -> no cambia nada.
    # ============================================================
    _cfg = AutoConfig.from_pretrained(load_path, trust_remote_code=True)
    _extra = {}
    if getattr(_cfg, "num_experts", None):
        _extra["output_router_logits"] = True
        accelerator.print(
            f"  ✓ MoE detectado ({_cfg.num_experts} expertos, "
            f"{getattr(_cfg,'num_experts_per_tok','?')} activos/token) "
            f"-> output_router_logits=True (aux_loss ON, coef={getattr(_cfg,'router_aux_loss_coef','?')})"
        )
    model = AutoModelForCausalLM.from_pretrained(
        load_path, trust_remote_code=True, torch_dtype=torch.bfloat16, **_extra,
    )
    # [TOP-K PARTIAL SFT] Eleccion del modo de gradient checkpointing.
    #
    # use_reentrant=False verifica que los tensores recomputados tengan la misma
    # metadata que en el forward. Bajo ZeRO-3 los parametros se LIBERAN tras el
    # forward (shape -> [0]) y la funcion autograd propia de DeepSpeed
    # (deepspeed/runtime/zero/linear.py) los guarda como saved_tensors, asi que
    # el recomputo ve [0] donde habia [8192, 4096] -> CheckpointError.
    #   ZeRO-3  -> modo reentrante (el de siempre). Los bloques congelados nunca
    #              reciben backward, asi que no aparece el error de
    #              "none of output has requires_grad=True".
    #   si no   -> use_reentrant=False, que tolera mejor que la entrada al primer
    #              bloque entrenable no requiera grad.
    _zero3 = (ds_plugin is not None and getattr(ds_plugin, "zero_stage", None) == 3)
    if not args.grad_ckpt:
        accelerator.print("  gradient checkpointing DESACTIVADO (--grad_ckpt 0)")
    elif _zero3:
        # OJO: hay que pasar use_reentrant=True EXPLICITO. En transformers 5.x el
        # default ya es False, asi que llamar gradient_checkpointing_enable() sin
        # argumentos NO da el modo reentrante y se cae igual.
        try:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": True}
            )
            accelerator.print(
                "  gradient checkpointing: use_reentrant=True (requerido con ZeRO-3)"
            )
        except TypeError:
            model.gradient_checkpointing_enable()
            accelerator.print("  gradient checkpointing: default del modelo (fallback)")
    else:
        try:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            accelerator.print("  gradient checkpointing: use_reentrant=False")
        except TypeError:
            model.gradient_checkpointing_enable()
            accelerator.print("  gradient checkpointing: reentrante (fallback)")

    # [TOP-K PARTIAL SFT] congelar el bloque inferior ANTES de construir el optimizer
    if args.train_top_frac < 1.0:
        freeze_bottom(
            model,
            args.train_top_frac,
            train_lm_head=bool(args.train_lm_head),
            printer=accelerator.print,
        )
    else:
        accelerator.print("  train_top_frac=1.0 -> SFT completo (sin congelar)")

    # ============================================================
    # [FIX EOS] Asegurar un token de parada correcto en TODOS los checkpoints.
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
        if tokenizer.eos_token_id is not None and tokenizer.eos_token_id not in eos:
            eos.append(tokenizer.eos_token_id)

        if args.prompt_style in ("chatml", "auto", "salamandra"):
            im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
            unk_id = getattr(tokenizer, "unk_token_id", None)
            if im_end_id is not None and im_end_id != unk_id and im_end_id not in eos:
                eos.append(im_end_id)

        gen_cfg.eos_token_id = eos
        accelerator.print(f"  ✓ generation_config.eos_token_id -> {eos} (prompt_style={args.prompt_style})")
    except Exception as e:
        accelerator.print(f"  (aviso) no pude ajustar el eos: {e}")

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
    # [TOP-K PARTIAL SFT] Filtrar params congelados de los grupos del optimizer.
    # Critico: si se le pasan params con requires_grad=False, DeepSpeed les
    # reserva estados de Adam igual (adios al ahorro de memoria) y en ZeRO-3
    # puede tirar assertion al construir las particiones.
    # Se preserva el agrupamiento por weight_decay que ya venia arriba.
    if args.train_top_frac < 1.0:
        optimizer_grouped_parameters = [
            {**g, "params": [p for p in g["params"] if p.requires_grad]}
            for g in optimizer_grouped_parameters
        ]
        optimizer_grouped_parameters = [
            g for g in optimizer_grouped_parameters if len(g["params"]) > 0
        ]
        _n_tensors = sum(len(g["params"]) for g in optimizer_grouped_parameters)
        accelerator.print(
            f"  optimizer: {_n_tensors} tensores entrenables en "
            f"{len(optimizer_grouped_parameters)} grupos de weight_decay"
        )
        if _n_tensors == 0:
            raise RuntimeError("El optimizer quedo vacio. Abortando.")

    optimizer = torch.optim.AdamW(
        optimizer_grouped_parameters,
        lr=args.learning_rate,
        betas=(0.9, 0.95),
    )

    # ========== CARGAR DATASET ==========
    accelerator.print("Cargando dataset...")
    with open(args.data_path, encoding="utf-8") as f:
        raw_data = json.load(f)
    valid_data = [da for da in raw_data if "Pregunta" in da and "Respuesta" in da]
    accelerator.print(f"  Total: {len(raw_data):,} | Válidos: {len(valid_data):,}")
    del raw_data

    base_data = valid_data

    accelerator.print("Aplicando curriculum ordering (Bloom) — época inicial...")
    train_ordered = curriculum_order(base_data, shuffle_within=True, seed=args.seed)
    train_dataset = Train_dataset(args, tokenizer, data_list=train_ordered)

    def build_epoch_dataloader(epoch):
        ordered = curriculum_order(
            base_data, shuffle_within=True, seed=args.seed + epoch,
            verbose=accelerator.is_main_process,
        )
        # [LENGTH GROUPING] el batch GLOBAL es bsz/gpu x num_processes: los
        # batches se reparten round-robin entre procesos, asi que hay que
        # agrupar a esa granularidad para que cada GPU reciba uno homogeneo.
        if getattr(args, "length_grouping", 1):
            ordered = agrupar_por_longitud(
                ordered,
                args.train_bsz_per_gpu * accelerator.num_processes,
                ventana=getattr(args, "lg_ventana", 50),
                seed=args.seed + epoch,
                verbose=accelerator.is_main_process,
                bsz_gpu=args.train_bsz_per_gpu,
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

    ref_dataloader = build_epoch_dataloader(0)

    steps_per_epoch = len(ref_dataloader) // accelerator.gradient_accumulation_steps
    num_training_steps = steps_per_epoch * args.n_epochs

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

    model, optimizer = accelerator.prepare(model, optimizer)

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
            # [CKPT por epoca] la rotacion antes ordenaba TODOS los checkpoints
            # por ctime y borraba el mas antiguo, sin mirar `is_intermediate`.
            # Con SAVE_EVERY=1850 y 3 epocas se guarda 6 veces, asi que un
            # max_ckpts bajo se comia los de fin de epoca, que son los que
            # interesan para medir la memorizacion epoca a epoca. Ahora los de
            # fin de epoca llevan un marcador PERMANENTE, quedan fuera de la
            # rotacion y NO consumen presupuesto de max_ckpts.
            os.makedirs(args.output_dir, exist_ok=True)
            todos = [f for f in os.listdir(args.output_dir) if f.startswith("checkpoint-")]
            rotables = [
                f for f in todos
                if not os.path.exists(os.path.join(args.output_dir, f, "PERMANENTE"))
            ]
            # se calcula ANTES de los pop() del borrado: `rotables` se muta y
            # len(todos)-len(rotables) sobrecontaria los permanentes.
            n_permanentes = len(todos) - len(rotables)
            if args.max_ckpts > 0:
                rotables.sort(key=lambda x: os.path.getctime(os.path.join(args.output_dir, x)))
                # en bucle, no una sola vez: si max_ckpts baja entre corridas,
                # la carpeta se pone al dia en vez de quedarse pasada de largo.
                while len(rotables) >= args.max_ckpts:
                    viejo = rotables.pop(0)
                    shutil.rmtree(os.path.join(args.output_dir, viejo))
                    accelerator.print(f"  Eliminado checkpoint intermedio antiguo: {viejo}")
            accelerator.print(
                f"  checkpoints: {len(rotables)} rotables + "
                f"{n_permanentes} permanentes (fin de epoca)")

            os.makedirs(save_dir, exist_ok=True)
            # [CKPT por epoca] el marcador se escribe ANTES de los pesos, para
            # que un guardado interrumpido no deje un checkpoint de fin de epoca
            # sin proteger y lo borre la rotacion siguiente.
            if not is_intermediate:
                with open(os.path.join(save_dir, "PERMANENTE"), "w") as _fh:
                    _fh.write(
                        f"fin de la epoca {epoch}\n"
                        f"global_step {global_step}\n"
                        "Este checkpoint esta excluido de la rotacion por max_ckpts.\n"
                        "Borra este fichero si quieres que vuelva a ser rotable.\n")
            output_dir = os.path.join(save_dir, "tfmr")

            if ds_plugin is None or ds_plugin.zero_stage != 3:
                model.save_pretrained(output_dir, state_dict=accelerator.get_state_dict(model))
            tokenizer.save_pretrained(output_dir)

        if ds_plugin is not None and ds_plugin.zero_stage == 3:
            # [FIX MoE+ZeRO-3] No usar save_pretrained aquí: en la rama nueva de
            # Transformers pasa por revert_weight_conversion -> torch.chunk(size=0)
            # y revienta con MoE (qwen2_moe). Consolidamos el state_dict (get_state_dict
            # reúne los shards de todos los ranks) y en rank0 lo escribimos a mano con
            # safetensors + copiamos config/tokenizer/generation_config. Esto NO pasa
            # por la conversión de pesos, así que los 60 expertos se guardan intactos.
            state_dict = accelerator.get_state_dict(model)
            if accelerator.is_main_process:
                from safetensors.torch import save_file
                out_tfmr = os.path.join(save_dir, "tfmr")
                os.makedirs(out_tfmr, exist_ok=True)
                unwrap_model = accelerator.unwrap_model(model)
                # config + generation_config + tokenizer (sin tocar los pesos)
                unwrap_model.config.save_pretrained(out_tfmr)
                if getattr(unwrap_model, "generation_config", None) is not None:
                    unwrap_model.generation_config.save_pretrained(out_tfmr)
                tokenizer.save_pretrained(out_tfmr)
                # pesos: contiguos + en el mismo device, sin conversión
                sd = {k: v.contiguous().cpu() for k, v in state_dict.items()}
                save_file(sd, os.path.join(out_tfmr, "model.safetensors"),
                          metadata={"format": "pt"})
                accelerator.print(f"  ✓ pesos guardados a mano (safetensors, {len(sd)} tensores)")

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

    use_manual_clip = (ds_plugin is None)

    # [METRICAS wandb] estado para el grad_norm real y el acumulado de tokens.
    # `ultimo_grad_norm` se rellena en el paso del optimizer, que es el unico
    # momento en que la norma corresponde al batch efectivo completo.
    ultimo_grad_norm = float("nan")
    ultimo_grad_clip = 0.0
    tok_ema = None   # [LOSS POR TOKEN] media movil de tokens supervisados/micro-batch
    tokens_vistos = 0
    suma_loss_epoca = 0.0
    n_loss_epoca = 0

    for epoch in range(start_epoch, args.n_epochs):
        accelerator.print(f"\n{'='*60}")
        accelerator.print(f"  EPOCH {epoch+1}/{args.n_epochs} — Curriculum: RECORDAR → CREAR (seed {args.seed + epoch})")
        accelerator.print(f"{'='*60}")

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

            # [LOSS POR TOKEN] `output.loss` es la MEDIA por token DENTRO del
            # micro-batch, y DeepSpeed divide por gradient_accumulation_steps.
            # Resultado: cada micro-batch pesa igual sin importar cuantos tokens
            # supervisados tenga. Con el corpus v7 eso distorsiona mucho: un
            # micro-batch de PubMed (~40 tokens supervisados por ejemplo, el
            # <think> vacio va enmascarado) pesa lo mismo que uno de MCQ (~1800),
            # asi que cada token de PubMed cuenta ~45 veces mas que uno de
            # razonamiento.
            #
            # Con batches aleatorios el sesgo se promedia; con agrupado por
            # longitud los micro-batches son homogeneos en tipo y el sesgo se
            # vuelve SISTEMATICO. Se corrige pesando cada micro-batch por su
            # numero de tokens supervisados, normalizado por una media movil
            # para que la magnitud del gradiente no cambie (E[escala]=1).
            #
            # Se loguea la loss SIN pesar, que es la comparable con los runs
            # anteriores; lo que se pesa es solo lo que va al backward.
            _n_tok = int((labels != -100).sum().item())
            if tok_ema is None:
                tok_ema = float(max(1, _n_tok))
            else:
                tok_ema = 0.98 * tok_ema + 0.02 * _n_tok
            loss_backward = loss * (_n_tok / max(1.0, tok_ema))

            metric(output.logits, labels, loss)
            acc, train_loss = metric.get_metric()

            # [METRICAS wandb] tokens SUPERVISADOS (label != -100), que son los
            # que el modelo aprende a emitir; no los del padding ni del prompt.
            with torch.no_grad():
                tokens_vistos += _n_tok
            suma_loss_epoca += float(loss.detach().item())
            n_loss_epoca += 1

            accelerator.backward(loss_backward)

            if (global_step + 1) % accelerator.gradient_accumulation_steps == 0:
                # [METRICAS wandb] la norma del batch efectivo, ANTES del clip.
                # Fuera de aqui los gradientes estan parcialmente acumulados o
                # ya en cero, y el numero no significa nada.
                if use_manual_clip and args.max_grad_norm > 0:
                    _gn = accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                    try:
                        ultimo_grad_norm = float(_gn)
                    except (TypeError, ValueError):
                        pass
                else:
                    try:
                        _eng = getattr(accelerator, "deepspeed_engine_wrapped", None)
                        _eng = getattr(_eng, "engine", None) or model
                        _gn = _eng.get_global_grad_norm()
                        if _gn is not None:
                            ultimo_grad_norm = float(_gn)
                    except Exception:
                        pass   # nunca romper el entrenamiento por una metrica
                if args.max_grad_norm > 0 and ultimo_grad_norm == ultimo_grad_norm:
                    ultimo_grad_clip = 1.0 if ultimo_grad_norm > args.max_grad_norm else 0.0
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

            if accelerator.is_main_process and global_step % args.log_every == 0:
                mem_alloc = torch.cuda.memory_allocated() / 1024**3 if torch.cuda.is_available() else 0
                mem_reserved = torch.cuda.memory_reserved() / 1024**3 if torch.cuda.is_available() else 0

                with torch.no_grad():
                    seq_len_mean = attention_mask.sum(dim=1).float().mean().item()
                    seq_len_max = attention_mask.sum(dim=1).max().item()
                    tokens_in_batch = int(attention_mask.sum().item())

                # [METRICAS wandb] se usa la norma capturada en el paso del
                # optimizer. Recalcularla aqui daba 0 en los pasos de logging que
                # caen justo despues del zero_grad (con log_every=10 y accum=120,
                # uno de cada doce puntos), y en el resto media gradientes
                # parcialmente acumulados en vez del batch efectivo.
                grad_norm = ultimo_grad_norm

                approx_idx = min(batch_cnt * args.train_bsz_per_gpu, len(train_dataset.taxonomy_labels) - 1)
                bloom_level = get_bloom_level(train_dataset.taxonomy_labels[approx_idx]) if approx_idx >= 0 else -1

                # [METRICAS wandb] la loss de HF con labels ya es la NLL media
                # por token, asi que train/nll es el mismo numero con el nombre
                # correcto, y la perplejidad es su exponencial.
                _ppl = math.exp(min(train_loss, 20.0))
                wandb.log({
                    "train/loss": train_loss,
                    "train/nll": train_loss,
                    "train/ppl": _ppl,
                    "train/tokens_seen": tokens_vistos,
                    "train/grad_norm_clipped": ultimo_grad_clip,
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

            if args.save_every > 0 and global_step % args.save_every == 0 and global_step > 0:
                accelerator.print(f"\n💾 Guardando checkpoint intermedio (step {global_step})...")
                save_checkpoint(epoch, batch_cnt, global_step, is_intermediate=True)

        # [METRICAS wandb] media de la epoca, para ver el salto entre epocas
        # sin el ruido del paso a paso. Es donde se nota la memorizacion.
        if accelerator.is_main_process and n_loss_epoca > 0:
            _le = suma_loss_epoca / n_loss_epoca
            wandb.log({
                "train/loss_epoch": _le,
                "train/ppl_epoch": math.exp(min(_le, 20.0)),
                "train/epoch_done": epoch,
                "train/tokens_seen": tokens_vistos,
            }, step=global_step)
            accelerator.print(
                f"  [epoca {epoch}] loss media={_le:.4f}  ppl={math.exp(min(_le,20.0)):.3f}  "
                f"tokens supervisados acumulados={tokens_vistos:,}")
        suma_loss_epoca = 0.0
        n_loss_epoca = 0

        accelerator.wait_for_everyone()
        save_checkpoint(epoch, batch_cnt, global_step, is_intermediate=False)

        start_step = 0

    if accelerator.is_main_process:
        wandb.finish()
        print("✓ Entrenamiento completado.")


# ============================================================
#                           MAIN
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SFT Higia v3 - Fase 1")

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
        "--response_format", type=str, default="markdown",
        choices=["markdown", "native"],
        help="markdown=## Thinking/## Final Response dentro del content (formato "
             "historico, canal <think> vacio); native=el razonamiento va DENTRO "
             "del canal <think>...</think> de Qwen y la respuesta queda como "
             "contenido normal. native es el idiomatico para Qwen3.5 y hace que "
             "la frontera razonamiento->respuesta sea un token unico aprendido.",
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
    parser.add_argument(
        "--length_grouping", type=int, default=1,
        help="[LENGTH GROUPING] 1 = agrupa ejemplos de longitud parecida en el "
             "mismo batch. El collator hace padding al maximo del batch, asi "
             "que esto baja el desperdicio de 31%% a 3%% (bsz/gpu=2). 0 lo apaga.")
    parser.add_argument(
        "--lg_ventana", type=int, default=50,
        help="[LENGTH GROUPING] batches por ventana de ordenacion. Mas grande "
             "= menos padding pero mas correlacion entre composicion del batch "
             "y tipo de registro.")
    parser.add_argument("--weight_decay", default=0.1, type=float)

    parser.add_argument("--learning_rate", default=1e-5, type=float)
    parser.add_argument("--warmup_rates", default=0.03, type=float)
    parser.add_argument("--max_grad_norm", default=1.0, type=float)

    parser.add_argument("--n_epochs", default=3, type=int)
    parser.add_argument("--log_every", default=10, type=int)
    parser.add_argument("--save_every", default=500, type=int)

    parser.add_argument("--resume_from", default="", type=str)
    parser.add_argument("--wandb_online", action="store_true")
    parser.add_argument("--seed", default=42, type=int)

    # ---- [TOP-K PARTIAL SFT] ----
    parser.add_argument(
        "--train_top_frac", type=float, default=1.0,
        help="Fraccion SUPERIOR de capas del decoder que se entrena. "
             "0.2 = top 20%%. 1.0 = SFT completo (comportamiento original).",
    )
    parser.add_argument(
        "--grad_ckpt", type=int, default=1,
        help="1 = gradient checkpointing ON (default). 0 = OFF; con la mayoria de "
             "las capas congeladas puede caber en memoria y es bastante mas rapido.",
    )
    parser.add_argument(
        "--train_lm_head", type=int, default=1,
        help="1 = entrenar lm_head + norm final. Se omite automaticamente si "
             "tie_word_embeddings=True.",
    )

    args = parser.parse_args()
    args.log_dir = os.path.join(args.log_dir, args.experiment_name)
    args.output_dir = os.path.join(args.output_dir, args.experiment_name)

    os.makedirs(args.log_dir, exist_ok=True)
    os.makedirs(args.output_dir, exist_ok=True)

    set_seed(args.seed)
    train(args)