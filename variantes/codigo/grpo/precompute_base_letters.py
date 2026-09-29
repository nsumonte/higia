#!/usr/bin/env python3
"""
precompute_base_letters.py — cache offline de la distribucion del BASE.
========================================================================
El ancla de calibracion de `rewards_grpo.py` necesita pi_base(letra | x) para
cada prompt del pool. Cargar el base DENTRO del loop de GRPO significaria dos
modelos de 9B en memoria durante 400 steps y una pasada extra por rollout: se
precomputa una sola vez, offline, y el loop lee un dict.

EL ANCLA APUNTA SIEMPRE AL BASE, NUNCA AL CHECKPOINT DE INICIO DEL RUN.
Ese es el punto entero: el base es el unico modelo del proyecto con la
calibracion intacta (NLL 0.693 frente a 1.7-3.2 de los SFT). Anclar al
checkpoint de inicio anclaria al daño que se intenta reparar.

MISMO PROTOCOLO DE ELICITACION QUE EL ARNES
-------------------------------------------
`build_letter_ids` y el sufijo `\\n\\nRespuesta: (` se importan de
`tools/eval_vllm.py`, no se reescriben. Cualquier divergencia en el conjunto de
ids de letra cambiaria la distribucion medida y el ancla dejaria de ser
comparable con los NLL/ECE del proyecto.

Diferencia con el arnes: aqui NO se genera razonamiento. Se mide la
distribucion del base sobre las letras a partir del prompt desnudo mas el
sufijo de elicitacion. Es una decision, y esta es la razon: el ancla tiene que
ser una propiedad del PROMPT, fija durante todo el entrenamiento. Si dependiera
de una traza generada, dependeria de qué traza salio ese dia y el ancla se
movería sola.

Salida JSONL, un registro por item, reanudable:
    {"id": ..., "logprobs": {"a": -0.31, "b": -2.4, ...}, "top": "a"}

Uso:
  python3 grpo/precompute_base_letters.py \\
      --pool /data/grpo/pool_v1.jsonl \\
      --salida /data/grpo/base_letras.jsonl \\
      --repo Qwen/Qwen3.5-9B

  # data-parallel, un modelo completo por GPU (patron del repo):
  for g in 0 1 2 3 4 5 6 7; do
    CUDA_VISIBLE_DEVICES=$g python3 grpo/precompute_base_letters.py \\
      --pool /data/grpo/pool_v1.jsonl --shard $g/8 \\
      --salida /data/grpo/base_letras.shard$g.jsonl --repo Qwen/Qwen3.5-9B &
  done; wait
  cat /data/grpo/base_letras.shard*.jsonl > /data/grpo/base_letras.jsonl
"""
import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
from eval_vllm import build_letter_ids          # COPIA UNICA, no reimplementada


def main():
    ap = argparse.ArgumentParser(
        description="Precomputa pi_base(letra|x) sobre el pool de GRPO.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Uso:")[-1])
    ap.add_argument("--pool", required=True, help="JSONL del pool (T1)")
    ap.add_argument("--salida", required=True, help="JSONL de cache, reanudable")
    ap.add_argument("--repo", default="Qwen/Qwen3.5-9B",
                    help="EL BASE, no el checkpoint de inicio (default: %(default)s)")
    ap.add_argument("--elicit_suffix", default="\n\nRespuesta: (",
                    help="identico al del arnes (default: %(default)r)")
    ap.add_argument("--shard", default="0/1", help="i/N, round-robin como el arnes")
    ap.add_argument("--gpu_util", type=float, default=0.85)
    ap.add_argument("--max_num_seqs", type=int, default=256)
    ap.add_argument("--n", type=int, default=0, help="limita a N items (debug)")
    args = ap.parse_args()

    # -------- validacion dura antes de cargar 17 GB de pesos ---------------
    if not os.path.exists(args.pool):
        raise SystemExit(f"✗ no existe el pool: {args.pool}")
    try:
        si, sn = (int(x) for x in args.shard.split("/"))
    except ValueError:
        raise SystemExit(f"✗ --shard mal formado: {args.shard} (se espera i/N)")
    if not 0 <= si < sn:
        raise SystemExit(f"✗ --shard invalido: {args.shard}")
    if not 0 < args.gpu_util <= 1:
        raise SystemExit(f"✗ --gpu_util fuera de (0,1]: {args.gpu_util}")
    if "top25" in args.repo or "v9" in args.repo or "control" in args.repo:
        print(f"⚠⚠ --repo={args.repo} parece un checkpoint SFT, no el base.\n"
              f"   El ancla tiene que apuntar al BASE (Qwen/Qwen3.5-9B): es el "
              f"unico\n   con la calibracion intacta. Anclar al SFT ancla al daño.\n"
              f"   Si es deliberado, ignora este aviso.", flush=True)

    # -------- pool: solo items CON opciones (el ancla es sobre letras) -----
    items = []
    for ln in open(args.pool, encoding="utf-8"):
        if not ln.strip():
            continue
        r = json.loads(ln)
        if r.get("options"):
            items.append(r)
    if args.n:
        items = items[:args.n]
    if sn > 1:
        items = [q for i, q in enumerate(items) if i % sn == si]
    if not items:
        raise SystemExit("✗ el pool no tiene ningun item con opciones")

    hechos = set()
    if os.path.exists(args.salida):
        for ln in open(args.salida, encoding="utf-8"):
            try:
                hechos.add(json.loads(ln)["id"])
            except Exception:
                pass
        print(f">>> reanudando: {len(hechos)} ya computados")
    pend = [r for r in items if r["id"] not in hechos]
    print(f">>> shard {args.shard}: {len(pend)} pendientes de {len(items)}")
    if not pend:
        print("  ✓ nada que hacer")
        return

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(args.repo, token=os.environ.get("HF_TOKEN"))
    LID = build_letter_ids(tok, args.elicit_suffix)
    IDS = sorted({i for v in LID.values() for i in v})
    print(f">>> letter ids: { {k: v for k, v in LID.items()} }", flush=True)

    largos = [len(tok(r["prompt"], add_special_tokens=False).input_ids) for r in pend]
    mml = max(largos) + len(tok(args.elicit_suffix).input_ids) + 16
    print(f">>> prompt max={max(largos)} -> max_model_len={mml}", flush=True)

    llm = LLM(model=args.repo, gpu_memory_utilization=args.gpu_util,
              max_model_len=mml, max_num_seqs=args.max_num_seqs,
              language_model_only=True, trust_remote_code=True)

    # Un solo token, distribucion restringida a las letras. Igual que la fase 2
    # del arnes: la renormalizacion sobre el conjunto permitido no cambia el
    # argmax ni la confianza normalizada sobre a-e.
    sp = SamplingParams(temperature=0.0, max_tokens=1, logprobs=len(IDS),
                        allowed_token_ids=IDS)
    seqs = [r["prompt"] + args.elicit_suffix for r in pend]
    outs = llm.generate(seqs, sp)

    os.makedirs(os.path.dirname(args.salida) or ".", exist_ok=True)
    fh = open(args.salida, "a", encoding="utf-8")
    n = 0
    for r, o in zip(pend, outs):
        lp = o.outputs[0].logprobs[0]
        letras = sorted(r["options"])
        sc = {l: sum(math.exp(lp[i].logprob) for i in LID[l] if i in lp)
              for l in letras if l in LID}
        tot = sum(sc.values())
        if tot <= 0:
            continue
        # se guarda LOG-probabilidad normalizada sobre las letras presentes
        logp = {l: round(math.log(max(sc[l] / tot, 1e-9)), 5) for l in sc}
        fh.write(json.dumps({"id": r["id"], "logprobs": logp,
                             "top": max(sc, key=sc.get),
                             "correct": r.get("correct")}, ensure_ascii=False) + "\n")
        fh.flush()
        n += 1
    os.fsync(fh.fileno())
    fh.close()
    print(f"  ✓ {n} distribuciones -> {args.salida}")

    # sanity: el base deberia acertar ~0.88 en MCQ. Si sale 0.2, el render del
    # prompt o los ids de letra estan mal y el ancla seria ruido.
    acc = [1.0 for r, o in zip(pend, outs) if False]     # placeholder legible
    hits = tot_h = 0
    for ln in open(args.salida, encoding="utf-8"):
        d = json.loads(ln)
        if d.get("correct") and len(str(d["correct"])) == 1:
            tot_h += 1
            hits += (d["top"] == d["correct"])
    if tot_h:
        print(f"  · accuracy del base por elicitacion sobre la cache: "
              f"{hits}/{tot_h} = {hits/tot_h:.4f}")
        print(f"    (referencia EUNACOM: 0.8804. Muy por debajo => revisa el "
              f"render del prompt o los ids de letra ANTES de entrenar)")


if __name__ == "__main__":
    main()
