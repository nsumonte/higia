#!/usr/bin/env python3
"""
apply_partial_patch.py
======================
Inyecta ENTRENAMIENTO PARCIAL (solo el bloque superior de capas) en un
SFT_stage1_v3.py existente, SIN tocar nada de lo que ya funciona:
prompt_style, [FIX EOS], max_grad_norm, deteccion MoE / output_router_logits,
ni la rama de guardado manual con safetensors para ZeRO-3.

Estrategia: 4 inserciones quirurgicas sobre anclajes cortos y estables.
No reescribe bloques grandes, asi que sobrevive a futuras ediciones tuyas.

  1. antes de  'def train(args):'              -> funcion freeze_bottom()
  2. sobre     'model.gradient_checkpointing_enable()'
                                               -> use_reentrant=False + llamada a freeze
  3. antes de  'optimizer = torch.optim.AdamW(' -> filtra params congelados
  4. antes de  'args = parser.parse_args()'     -> nuevos flags CLI

Es IDEMPOTENTE: si el marcador ya esta presente, no vuelve a aplicar.

Uso:
  python tools/apply_partial_patch.py \
      --src  $HOME/higia_qwen_v3/train/SFT_stage1_v3.py \
      --dst  train/SFT_stage1_partial.py
"""

import argparse
import os
import py_compile
import sys
import tempfile

MARKER = "[TOP-K PARTIAL SFT]"

# ------------------------------------------------------------------
# 1) Funcion de congelamiento (se inserta a nivel de modulo)
# ------------------------------------------------------------------
FREEZE_FN = '''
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


'''

# ------------------------------------------------------------------
# 2) gradient checkpointing + llamada al congelamiento
# ------------------------------------------------------------------
GC_ANCHOR = "    model.gradient_checkpointing_enable()\n"

GC_NEW = '''    # [TOP-K PARTIAL SFT] Eleccion del modo de gradient checkpointing.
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
'''

# ------------------------------------------------------------------
# 3) el optimizer solo debe ver params entrenables
# ------------------------------------------------------------------
OPT_ANCHOR = "    optimizer = torch.optim.AdamW(\n"

OPT_NEW = '''    # [TOP-K PARTIAL SFT] Filtrar params congelados de los grupos del optimizer.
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
'''

# ------------------------------------------------------------------
# 4) flags CLI
# ------------------------------------------------------------------
ARGS_ANCHOR = "    args = parser.parse_args()\n"

ARGS_NEW = '''    # ---- [TOP-K PARTIAL SFT] ----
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
'''


EDITS = [
    ("funcion freeze_bottom", "def train(args):\n", FREEZE_FN + "def train(args):\n"),
    ("gradient checkpointing + freeze", GC_ANCHOR, GC_NEW),
    ("filtro del optimizer", OPT_ANCHOR, OPT_NEW),
    ("flags CLI", ARGS_ANCHOR, ARGS_NEW),
]


def main():
    ap = argparse.ArgumentParser(description="Inyecta entrenamiento parcial en el trainer de Higia")
    ap.add_argument("--src", required=True, help="trainer original (NO se modifica)")
    ap.add_argument("--dst", required=True, help="trainer parcheado de salida")
    ap.add_argument("--force", action="store_true", help="sobrescribir dst aunque exista")
    a = ap.parse_args()

    if not os.path.isfile(a.src):
        sys.exit(f"ERROR: no existe el trainer origen: {a.src}")

    with open(a.src, encoding="utf-8") as f:
        src = f.read()

    if MARKER in src:
        sys.exit(
            f"ERROR: el archivo origen YA contiene el parche ({MARKER}).\n"
            f"       Apunta --src al trainer limpio de ~/higia_qwen_v3/train/."
        )

    if os.path.exists(a.dst) and not a.force:
        sys.exit(f"ERROR: {a.dst} ya existe. Usa --force para sobrescribir.")

    # --- verificar anclajes ANTES de tocar nada -------------------
    print("Verificando anclajes en el origen...")
    problems = []
    for name, anchor, _ in EDITS:
        n = src.count(anchor)
        flag = "OK" if n == 1 else "FALLA"
        print(f"  [{flag}] {name:34s} ocurrencias={n}")
        if n != 1:
            problems.append(f"{name}: esperaba 1 ocurrencia de {anchor!r}, encontre {n}")
    if problems:
        print("\nERROR: los anclajes no coinciden. Tu trainer cambio de forma.")
        for p in problems:
            print("  - " + p)
        sys.exit(1)

    # --- aplicar --------------------------------------------------
    out = src
    for name, anchor, new in EDITS:
        out = out.replace(anchor, new, 1)

    # --- sanity checks --------------------------------------------
    checks = {
        "def freeze_bottom(": 1,
        "use_reentrant": 1,
        "--grad_ckpt": 1,
        "--train_top_frac": 1,
        "--train_lm_head": 1,
        "if p.requires_grad": 1,
    }
    for needle, expected in checks.items():
        got = out.count(needle)
        if got < expected:
            sys.exit(f"ERROR interno: falta {needle!r} en la salida (got={got})")

    # preservados del original
    for needle in ["prompt_style", "max_grad_norm", "output_router_logits"]:
        if needle in src and needle not in out:
            sys.exit(f"ERROR interno: el parche perdio {needle!r}. Abortando.")

    os.makedirs(os.path.dirname(os.path.abspath(a.dst)) or ".", exist_ok=True)
    with open(a.dst, "w", encoding="utf-8") as f:
        f.write(out)

    # --- compilar -------------------------------------------------
    try:
        with tempfile.TemporaryDirectory() as td:
            py_compile.compile(a.dst, cfile=os.path.join(td, "t.pyc"), doraise=True)
    except py_compile.PyCompileError as e:
        sys.exit(f"ERROR: el archivo parcheado no compila:\n{e}")

    added = len(out.splitlines()) - len(src.splitlines())
    print(f"\nOK  {a.dst}")
    print(f"    {len(src.splitlines())} -> {len(out.splitlines())} lineas (+{added})")
    print("    compila correctamente y conserva prompt_style / FIX EOS / MoE / grad_clip")


if __name__ == "__main__":
    main()
