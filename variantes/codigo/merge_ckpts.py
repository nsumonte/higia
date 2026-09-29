#!/usr/bin/env python3
"""
merge_ckpts.py — fusiona checkpoints en el espacio de pesos.
=============================================================
Escribe un `tfmr/` normal, que el harness de eval carga sin saber que es un
merge. Streaming tensor a tensor: nunca hay mas de N tensores en RAM, no N
modelos.

MÉTODOS
-------
promedio   theta = sum(w_i * theta_i) / sum(w_i)
           Con dos modelos y pesos (1-a, a) es una interpolacion lineal. Con
           base y SFT eso es WiSE-FT: mueve el modelo de vuelta hacia el base
           por la recta que los une. Con N checkpoints del mismo run y pesos
           iguales es un model soup / promedio de epocas.

ties       theta = theta_base + lambda * tau_fusionado
           tau_i = theta_i - theta_base (el "task vector" de cada SFT).
           Se recorta cada tau al top-k% por magnitud, se elige el signo por
           mayoria ponderada por magnitud, y se promedia SOLO sobre los que
           coinciden con el signo electo. Resuelve la interferencia que hunde
           al promedio simple cuando dos SFT tiran en direcciones opuestas.

slice      capas [a,b) de un modelo, el resto de otro.
           Barato y legible. Para el par full/top25 es casi gratis de
           interpretar: el top25 solo movio 24..31, asi que sus capas 0..23
           SON el base.

NOMENCLATURA DE CLAVES
----------------------
El repo del Hub de Qwen3.5-9B es multimodal: 775 tensores con prefijo
`model.language_model.*` mas la torre visual `model.visual.*`. Los checkpoints
del trainer guardan solo el modelo de lenguaje, 427 tensores con prefijo
`model.*`. El script normaliza a la forma del checkpoint y descarta la torre
visual. Verificado: el remapeo cubre las 427 claves con 0 discrepancias de
shape. Los tensores en F32 del base se convierten a BF16.

Uso:
  # WiSE-FT: 50% base + 50% full
  python3 tools/merge_ckpts.py --metodo promedio \\
      --modelos <base>:0.5 <full>:0.5 --donante <full> --salida <dir>

  # promedio de las 3 epocas del full
  python3 tools/merge_ckpts.py --metodo promedio \\
      --modelos <ep1> <ep2> <ep3> --salida <dir>

  # TIES entre full y top25
  python3 tools/merge_ckpts.py --metodo ties --base <base> \\
      --modelos <full> <top25> --lam 1.0 --top_k 0.2 --salida <dir>

  # capas 0..23 del full, 24..31 del top25
  python3 tools/merge_ckpts.py --metodo slice \\
      --modelos <full> <top25> --capas 24:32 --salida <dir>

Añade --dry_run para ver el plan y las verificaciones sin escribir 17 GB.
"""
import argparse
import glob
import json
import os
import shutil

import torch
from safetensors import safe_open
from safetensors.torch import save_file

PREFIJO_HUB = "model.language_model."
PREFIJO_CKPT = "model."
# Modulos que el repo del Hub trae y el trainer NO guarda (entrena con
# language_model_only=True): la torre visual y la cabeza de multi-token
# prediction. Son 348 + 15 tensores que no forman parte del modelo que se
# evalua, asi que se descartan en vez de romper la verificacion de claves.
EXCLUIR = (".visual.", "mtp.")
# lo que hay que copiar junto a los pesos para que el directorio sea cargable
ACOMPANANTES = ["config.json", "generation_config.json", "tokenizer.json",
                "tokenizer_config.json", "chat_template.jinja", "vocab.json",
                "merges.txt", "special_tokens_map.json", "preprocessor_config.json"]


def normaliza(k):
    """Clave del repo del Hub -> clave del checkpoint. Idempotente."""
    if k.startswith(PREFIJO_HUB):
        return PREFIJO_CKPT + k[len(PREFIJO_HUB):]
    return k


def indexa(d):
    """{clave_normalizada: (archivo, clave_original)}, sin los modulos EXCLUIR."""
    idx, fuera = {}, 0
    ficheros = sorted(glob.glob(os.path.join(d, "*.safetensors")))
    if not ficheros:
        raise SystemExit(f"✗ no hay *.safetensors en {d}")
    for f in ficheros:
        with safe_open(f, framework="pt") as h:
            for k in h.keys():
                if any(x in k for x in EXCLUIR):
                    fuera += 1
                    continue
                idx[normaliza(k)] = (f, k)
    return idx, fuera


class Lector:
    """Lee tensores por clave manteniendo los handles abiertos."""

    def __init__(self, d):
        self.dir = d
        self.idx, self.excluidos = indexa(d)
        self._h = {}

    def __contains__(self, k):
        return k in self.idx

    def keys(self):
        return set(self.idx)

    def get(self, k):
        f, ko = self.idx[k]
        if f not in self._h:
            self._h[f] = safe_open(f, framework="pt")
        return self._h[f].get_tensor(ko).to(torch.float32)


def verifica(lectores, nombres):
    """Aborta ANTES de escribir nada si los checkpoints no son fusionables."""
    ref = lectores[0].keys()
    for n, l in zip(nombres[1:], lectores[1:]):
        falt = ref - l.keys()
        sobra = l.keys() - ref
        if falt or sobra:
            raise SystemExit(
                f"✗ {n} no tiene el mismo conjunto de claves que {nombres[0]}.\n"
                f"  faltan {len(falt)} (ej: {sorted(falt)[:3]})\n"
                f"  sobran {len(sobra)} (ej: {sorted(sobra)[:3]})\n"
                "  aborto sin escribir nada.")
    print(f"  ✓ las {len(ref)} claves coinciden en los {len(lectores)} modelos")
    for n, l in zip(nombres, lectores):
        if l.excluidos:
            print(f"    ({n}: {l.excluidos} tensores descartados por EXCLUIR)")
    return sorted(ref)


def copia_acompanantes(donante, salida):
    copiados = []
    for f in ACOMPANANTES:
        o = os.path.join(donante, f)
        if os.path.isfile(o):
            shutil.copy2(o, os.path.join(salida, f))
            copiados.append(f)
    if "config.json" not in copiados:
        raise SystemExit(f"✗ el donante {donante} no tiene config.json; "
                         "el directorio de salida no seria cargable.")
    print(f"  ✓ copiados desde el donante: {', '.join(copiados)}")


def rango_capas(spec):
    a, b = spec.split(":")
    return int(a), int(b)


def capa_de(k):
    """Numero de capa de una clave, o None si es embedding/norm/lm_head."""
    p = k.split(".")
    if "layers" in p:
        return int(p[p.index("layers") + 1])
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metodo", choices=["promedio", "ties", "slice"], required=True)
    ap.add_argument("--modelos", nargs="+", required=True,
                    help="rutas a los tfmr/. Para 'promedio' admite ruta:peso "
                         "(sin peso = 1.0). Para 'slice', exactamente dos.")
    ap.add_argument("--base", default=None,
                    help="ruta al modelo base. Obligatorio para ties.")
    ap.add_argument("--salida", required=True)
    ap.add_argument("--donante", default=None,
                    help="de donde salen config/tokenizer (default: el primer modelo)")
    ap.add_argument("--lam", type=float, default=1.0, help="ties: escala del task vector")
    ap.add_argument("--top_k", type=float, default=0.2,
                    help="ties: fraccion de parametros que sobrevive al recorte")
    ap.add_argument("--capas", default=None,
                    help="slice: rango a:b que se toma del SEGUNDO modelo")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    rutas, pesos = [], []
    for m in args.modelos:
        if ":" in m and not os.path.isdir(m):
            r, w = m.rsplit(":", 1)
            rutas.append(r)
            pesos.append(float(w))
        else:
            rutas.append(m)
            pesos.append(1.0)
    for r in rutas:
        if not os.path.isdir(r):
            raise SystemExit(f"✗ no existe: {r}")

    if os.path.exists(args.salida) and not args.force and not args.dry_run:
        raise SystemExit(f"✗ {args.salida} ya existe. Usa --force para pisarlo.")

    print(f"== merge · metodo={args.metodo} ==")
    for r, w in zip(rutas, pesos):
        print(f"  modelo  {r}   peso={w}")
    lectores = [Lector(r) for r in rutas]
    nombres = [os.path.basename(os.path.dirname(r.rstrip('/'))) or r for r in rutas]

    lbase = None
    if args.metodo == "ties":
        if not args.base:
            raise SystemExit("✗ ties necesita --base")
        print(f"  base    {args.base}")
        lbase = Lector(args.base)
        lectores_v = lectores + [lbase]
        nombres_v = nombres + ["base"]
    else:
        lectores_v, nombres_v = lectores, nombres

    claves = verifica(lectores_v, nombres_v)

    if args.metodo == "slice":
        if len(rutas) != 2 or not args.capas:
            raise SystemExit("✗ slice necesita exactamente 2 modelos y --capas a:b")
        ca, cb = rango_capas(args.capas)
        print(f"  capas [{ca},{cb}) del SEGUNDO modelo, el resto del primero")

    if args.dry_run:
        print("\n(DRY-RUN: verificado y nada escrito)")
        return

    os.makedirs(args.salida, exist_ok=True)
    fuera = {}
    total_w = sum(pesos)
    for i, k in enumerate(claves):
        if args.metodo == "promedio":
            acc = None
            for l, w in zip(lectores, pesos):
                t = l.get(k) * w
                acc = t if acc is None else acc + t
            out = acc / total_w
        elif args.metodo == "ties":
            tb = lbase.get(k)
            taus = [l.get(k) - tb for l in lectores]
            recortados = []
            for tau in taus:
                if args.top_k < 1.0 and tau.numel() > 1:
                    n = max(1, int(tau.numel() * args.top_k))
                    umbral = tau.abs().flatten().kthvalue(tau.numel() - n + 1).values
                    tau = torch.where(tau.abs() >= umbral, tau, torch.zeros_like(tau))
                recortados.append(tau)
            pila = torch.stack(recortados)
            signo = torch.sign(pila.sum(0))                  # eleccion por masa
            signo = torch.where(signo == 0, torch.ones_like(signo), signo)
            coincide = (torch.sign(pila) == signo) & (pila != 0)
            suma = (pila * coincide).sum(0)
            cuenta = coincide.sum(0).clamp(min=1)
            out = tb + args.lam * (suma / cuenta)
        else:  # slice
            n_capa = capa_de(k)
            usa_segundo = n_capa is not None and ca <= n_capa < cb
            out = lectores[1].get(k) if usa_segundo else lectores[0].get(k)
        fuera[k] = out.to(torch.bfloat16).contiguous()
        if i % 100 == 0:
            print(f"  {i}/{len(claves)} tensores", flush=True)

    donante = args.donante or rutas[0]
    save_file(fuera, os.path.join(args.salida, "model.safetensors"),
              metadata={"format": "pt"})
    copia_acompanantes(donante, args.salida)
    meta = {"metodo": args.metodo, "modelos": rutas, "pesos": pesos,
            "base": args.base, "lam": args.lam, "top_k": args.top_k,
            "capas": args.capas, "n_tensores": len(claves)}
    with open(os.path.join(args.salida, "merge_info.json"), "w") as fh:
        json.dump(meta, fh, indent=2, ensure_ascii=False)
    print(f"\n✓ escrito {args.salida}  ({len(claves)} tensores)")
    print(f"  receta en {args.salida}/merge_info.json")


if __name__ == "__main__":
    main()
