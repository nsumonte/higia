#!/usr/bin/env python3
"""
compare_to_base.py
==================
Verifica EMPIRICAMENTE que el entrenamiento parcial hizo lo que creemos:
compara un checkpoint contra el modelo base, capa por capa, e imprime la
diferencia maxima de pesos.

Lo que se espera ver:
  - capas congeladas -> diff == 0 exacto
  - capas entrenadas -> diff > 0
  - el borde de la tabla debe caer donde freeze_bottom dijo que caia

Esto detecta fallos que verify_ckpt.py NO ve: un congelamiento que no aplico,
un guardado que escribio pesos base, o un lm_head que se movio cuando debia
estar congelado.

Lee tensores de a uno con safetensors (no carga el modelo completo), asi que
corre en CPU y con poca RAM.

Uso:
  python tools/compare_to_base.py \
      --base $HF_HOME/hub/models--Qwen--Qwen3.5-9B/snapshots/<hash> \
      --ckpt /data/higia_train/ckpts/<exp>/checkpoint-0-3732/tfmr

  # si no sabes la ruta del base, --base acepta el repo id y lo resuelve por cache
  python tools/compare_to_base.py --base Qwen/Qwen3.5-9B --ckpt <...>/tfmr
"""

import argparse
import json
import os
import re
import sys
from collections import defaultdict

from safetensors import safe_open

LAYER_RE = re.compile(r"^(?P<pre>.*?)layers\.(?P<idx>\d+)\.(?P<rest>.*)$")


def resolve_dir(path):
    """Acepta un directorio local o un repo id de HF (buscando en la cache)."""
    if os.path.isdir(path):
        return path
    try:
        from huggingface_hub import snapshot_download
        print(f"  resolviendo {path} desde la cache de HF...")
        return snapshot_download(path, allow_patterns=["*.safetensors*", "*.json"])
    except Exception as e:
        sys.exit(f"ERROR: no pude resolver {path}: {e}")


def build_index(d):
    """key -> archivo safetensors que la contiene."""
    idx_path = os.path.join(d, "model.safetensors.index.json")
    if os.path.exists(idx_path):
        with open(idx_path, encoding="utf-8") as f:
            wm = json.load(f)["weight_map"]
        return {k: os.path.join(d, v) for k, v in wm.items()}

    mapping = {}
    shards = sorted(
        f for f in os.listdir(d)
        if f.endswith(".safetensors")
    )
    if not shards:
        sys.exit(f"ERROR: no encontre .safetensors en {d}")
    for s in shards:
        p = os.path.join(d, s)
        with safe_open(p, framework="pt") as f:
            for k in f.keys():
                mapping[k] = p
    return mapping


class Reader:
    def __init__(self, d):
        self.dir = d
        self.index = build_index(d)
        self._handles = {}

    def keys(self):
        return set(self.index)

    def get(self, key):
        p = self.index[key]
        if p not in self._handles:
            self._handles[p] = safe_open(p, framework="pt")
        return self._handles[p].get_tensor(key)


# Transformaciones candidatas para reconciliar esquemas de nombres distintos.
# Caso real: AutoModelForCausalLM carga la variante SOLO-TEXTO de un modelo
# multimodal, asi que el ckpt guarda 'model.layers.N.*' mientras el base del Hub
# tiene 'model.language_model.layers.N.*'. Sin normalizar, la interseccion de
# claves es vacia y no se puede comparar nada.
TRANSFORMS = [
    ("sin cambios", lambda k: k),
    ("quitar 'language_model.'", lambda k: k.replace("language_model.", "")),
    ("quitar 'text_model.'", lambda k: k.replace("text_model.", "")),
    ("quitar 'model.' inicial", lambda k: k[6:] if k.startswith("model.") else k),
]


def pick_normalization(kb, kc):
    """Elige la combinacion de transformaciones que maximiza la interseccion."""
    mejor = None
    for nb, fb in TRANSFORMS:
        for nc, fc in TRANSFORMS:
            mb = {fb(k): k for k in kb}
            mc = {fc(k): k for k in kc}
            n = len(set(mb) & set(mc))
            if mejor is None or n > mejor[0]:
                mejor = (n, nb, nc, mb, mc)
    n, nb, nc, mb, mc = mejor
    if nb != "sin cambios" or nc != "sin cambios":
        print(f"\n  Normalizacion de claves aplicada para poder comparar:")
        print(f"    base -> {nb}")
        print(f"    ckpt -> {nc}")
        print(f"    {n} claves en comun tras normalizar")
    return mb, mc


def diff_stats(a, b):
    """(max |diff|, cambio relativo Frobenius ||delta|| / ||W_base||).

    El cambio relativo es lo que dice si el entrenamiento movio los pesos lo
    suficiente para cambiar el comportamiento, o si apenas los roza. Con pocos
    pasos de optimizador un diff absoluto no nulo puede ser irrelevante.
    """
    if a.shape != b.shape:
        return None, None
    af, bf = a.float(), b.float()
    delta = bf - af
    mx = delta.abs().max().item()
    nb = af.norm().item()
    rel = (delta.norm().item() / nb) if nb > 0 else float("nan")
    return mx, rel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="dir o repo id del modelo base")
    ap.add_argument("--ckpt", required=True, help="dir del checkpoint (.../tfmr)")
    ap.add_argument("--expect_first_trainable", type=int, default=None,
                    help="primera capa que DEBERIA haberse entrenado; si se pasa, "
                         "el script falla con exit!=0 si la tabla no coincide")
    ap.add_argument("--expect_lm_head", type=int, choices=[0, 1], default=None,
                    help="1 = el lm_head deberia haber cambiado; 0 = deberia estar intacto")
    a = ap.parse_args()

    base_dir = resolve_dir(a.base)
    ckpt_dir = resolve_dir(a.ckpt)
    print(f"  base : {base_dir}")
    print(f"  ckpt : {ckpt_dir}")

    rb, rc = Reader(base_dir), Reader(ckpt_dir)
    mb, mc = pick_normalization(rb.keys(), rc.keys())
    kb, kc = set(mb), set(mc)

    solo_base = kb - kc
    solo_ckpt = kc - kb
    if solo_base:
        print(f"\n  AVISO: {len(solo_base)} tensores del base NO estan en el ckpt")
        for k in sorted(solo_base)[:6]:
            print(f"    - {mb[k]}")
    if solo_ckpt:
        print(f"\n  AVISO: {len(solo_ckpt)} tensores del ckpt NO estan en el base")
        for k in sorted(solo_ckpt)[:6]:
            print(f"    + {mc[k]}")

    comunes = kb & kc

    # agrupar por indice de capa
    por_capa = defaultdict(list)
    otros = []
    for k in comunes:
        m = LAYER_RE.match(k)
        if m:
            por_capa[int(m.group("idx"))].append(k)
        else:
            otros.append(k)

    if not por_capa:
        sys.exit("ERROR: no encontre tensores con patron 'layers.<n>.'")

    n_layers = max(por_capa) + 1
    print(f"\n  {len(comunes)} tensores comunes, {n_layers} capas detectadas")

    print("\n" + "=" * 66)
    print("  DIFERENCIA MAXIMA DE PESOS POR CAPA")
    print("=" * 66)
    print(f"  {'capa':>5}  {'tens':>5}  {'max |diff|':>12}  {'cambio rel':>11}   estado")
    print("  " + "-" * 62)

    cambiadas = []
    rel_por_capa = {}
    for i in sorted(por_capa):
        peor = 0.0
        peor_rel = 0.0
        n = 0
        for k in sorted(por_capa[i]):
            d, rel = diff_stats(rb.get(mb[k]), rc.get(mc[k]))
            if d is None:
                print(f"  {i:>5}  SHAPE MISMATCH en {k}")
                continue
            peor = max(peor, d)
            if rel == rel:  # descartar NaN
                peor_rel = max(peor_rel, rel)
            n += 1
        movida = peor_rel > 5e-3
        if movida:
            cambiadas.append(i)
        rel_por_capa[i] = peor_rel
        print(f"  {i:>5}  {n:>5}  {peor:>12.3e}  {peor_rel:>11.2e}   "
              f"{'ENTRENADA' if movida else 'congelada'}")

    print("=" * 66)

    # tensores fuera de las capas (embeddings, norm final, lm_head, vision)
    print("\n  TENSORES FUERA DEL DECODER")
    print("  " + "-" * 62)
    interes = [k for k in otros
               if any(t in k for t in ("lm_head", "embed_tokens", "norm", "ln_f"))]
    lm_head_movido = None
    for k in sorted(interes):
        d, rel = diff_stats(rb.get(mb[k]), rc.get(mc[k]))
        estado = "ENTRENADO" if (rel or 0) > 5e-3 else "congelado"
        print(f"  {k[:38]:<38} {d:>11.3e} {(rel or 0):>10.2e}  {estado}")
        if "lm_head" in k:
            lm_head_movido = (rel or 0) > 5e-3
    n_vision = len([k for k in otros if "vis" in k.lower()])
    if n_vision:
        print(f"  ({n_vision} tensores de la torre de vision, no comparados en detalle)")

    # resumen
    print("\n" + "=" * 66)
    if cambiadas:
        primera = min(cambiadas)
        contiguo = cambiadas == list(range(primera, n_layers))
        print(f"  capas entrenadas : {primera}..{max(cambiadas)}  "
              f"({len(cambiadas)} de {n_layers})")
        if not contiguo:
            print("  AVISO: el conjunto de capas entrenadas NO es un bloque contiguo")
            print(f"         indices: {cambiadas}")
    else:
        primera = None
        print("  NINGUNA capa cambio respecto al base.")
        print("  Esto significa que el checkpoint es el modelo base: o el")
        print("  entrenamiento no aplico nada, o el guardado escribio pesos base.")
    if lm_head_movido is not None:
        print(f"  lm_head          : {'ENTRENADO' if lm_head_movido else 'congelado'}")

    if cambiadas:
        rels = [rel_por_capa[i] for i in cambiadas if rel_por_capa[i] > 0]
        if rels:
            peor_rel = max(rels)
            print(f"  cambio relativo maximo en capas entrenadas : {peor_rel:.2e}")
            if peor_rel < 1e-3:
                print()
                print("  ATENCION: el cambio relativo es MUY chico (<0.1%).")
                print("  Los pesos se movieron, pero probablemente no lo suficiente")
                print("  para cambiar el comportamiento. Esto apunta a un run")
                print("  SUBENTRENADO (pocos pasos de optimizador y/o LR bajo), no a")
                print("  una conclusion sobre donde vive el formato de generacion.")
                print("  Revisa cuantos pasos de optimizador corrio de verdad:")
                print("    steps = n_ejemplos / (bsz_per_gpu * n_gpus * grad_accum)")
    print("=" * 66)

    # verificacion contra lo esperado
    fallos = []
    if a.expect_first_trainable is not None:
        if primera != a.expect_first_trainable:
            fallos.append(
                f"esperaba que la primera capa entrenada fuera "
                f"{a.expect_first_trainable}, resulto {primera}"
            )
    if a.expect_lm_head is not None and lm_head_movido is not None:
        if bool(a.expect_lm_head) != lm_head_movido:
            fallos.append(
                f"esperaba lm_head {'entrenado' if a.expect_lm_head else 'congelado'}, "
                f"resulto {'entrenado' if lm_head_movido else 'congelado'}"
            )
    if fallos:
        print("\n  VERIFICACION FALLIDA:")
        for f in fallos:
            print("   - " + f)
        sys.exit(1)
    if a.expect_first_trainable is not None or a.expect_lm_head is not None:
        print("\n  VERIFICACION OK: coincide con lo esperado")


if __name__ == "__main__":
    main()
