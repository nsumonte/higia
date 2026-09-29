#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Control del experimento de idioma: puntuar la palabra COMPLETA, no su primer token.

`idioma_del_pensamiento.py` puntúa cada candidata por su **primer token**, porque
el J-lens lee una sola posición y da una distribución sobre el siguiente token,
no sobre secuencias. Eso introduce un sesgo real: el primer token carga
cantidades muy distintas de informacion segun el idioma.

    páncreas -> "p"      casi vacio, compatible con cientos de palabras
    pancreas -> " pan"   informativo a medias
    胰腺     -> "胰"      casi unico del pancreas

Si los primeros tokens chinos son intrinsecamente mas identificativos, el chino
tendria ventaja por vocabulario y no por "pensamiento". Este script mide con la
palabra completa para ver si el resultado sobrevive.

**Metodo.** Para el prompt `P` y la candidata `w = [t1..tk]` se corre UN forward
sobre `P + w` y se lee la lente en las k posiciones internas: la que predice `t1`
(ultimo token de P), la que predice `t2`, etc. La puntuacion es el logprob medio
por token — normalizado por longitud para que palabras largas no salgan
penalizadas al rankear.

Es teacher-forced, con la limitacion que eso implica: al puntuar `t2` el prefijo
`t1` ya esta en el contexto, asi que no es «lo que el modelo diria solo», sino
«cuanto apoya la lente esta continuacion concreta». Es la magnitud correcta para
comparar candidatas entre si.

    python shared/jlens/idioma_multitoken.py --slug qwen35-9b_BASE
"""

from __future__ import annotations

import argparse
import json
import os

import torch

from idioma_del_pensamiento import IDIOMAS, TRI


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--slug", default="qwen35-9b_BASE")
    ap.add_argument("--model_path", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--lens", default="")
    ap.add_argument("--sondas", default="/home/nvidia/higia/shared/jlens/sondas.json")
    ap.add_argument("--capas", default="0,4,8,12,16,20,22,24,26,28,29,30")
    ap.add_argument("--max_tokens_palabra", type=int, default=6)
    ap.add_argument("--out_dir", default="/data/jlens/idioma")
    args = ap.parse_args()

    torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "4")))
    import transformers

    import jlens

    with open(args.sondas) as fh:
        sondas = json.load(fh)["sondas"]
    usables = [s for s in sondas if s["respuesta"].lower() in TRI]

    tok = transformers.AutoTokenizer.from_pretrained(args.model_path)

    def toks(palabra: str, idioma: str) -> list[int]:
        pref = "" if idioma == "zh" else " "
        return tok(pref + palabra, add_special_tokens=False).input_ids

    # candidatas por idioma, con su secuencia completa de tokens
    cand: dict[str, list[list[int]]] = {k: [] for k in IDIOMAS}
    validos = []
    for s in usables:
        es = s["respuesta"]
        en, zh = TRI[es.lower()]
        seqs = [toks(es, "es"), toks(en, "en"), toks(zh, "zh")]
        if any(not q or len(q) > args.max_tokens_palabra for q in seqs):
            continue
        validos.append(s)
        for k, q in zip(IDIOMAS, seqs):
            cand[k].append(q)
    n = len(validos)
    print(f"[mt] {n} sondas · azar {1/n:.1%}")
    for k in IDIOMAS:
        largos = [len(q) for q in cand[k]]
        print(f"[mt] pool {k}: longitud media {sum(largos)/len(largos):.2f} tokens "
              f"(min {min(largos)}, max {max(largos)}) · "
              f"de un token: {sum(1 for l in largos if l==1)}/{n}")

    hf = transformers.AutoModelForCausalLM.from_pretrained(
        args.model_path, dtype=torch.bfloat16
    ).to("cuda:0")
    model = jlens.from_hf(hf, tok)
    lente = jlens.JacobianLens.load(
        args.lens or f"/data/jlens/lenses/{args.slug}/lens_es_med.pt")
    capas = [int(x) for x in args.capas.split(",") if int(x) in lente.source_layers]

    # acumuladores de rangos reciprocos, por capa e idioma; y para el control
    # con solo el primer token, para poder comparar los dos criterios
    rr = {k: {l: 0.0 for l in capas} for k in IDIOMAS}
    rr1 = {k: {l: 0.0 for l in capas} for k in IDIOMAS}
    rr_sal = {k: 0.0 for k in IDIOMAS}

    for i, s in enumerate(validos):
        n_prompt = model.encode(s["prompt"], max_length=512).shape[1]
        # puntuaciones[idioma][capa][j] = logprob medio de la candidata j
        pun = {k: {l: [] for l in capas} for k in IDIOMAS}
        pun1 = {k: {l: [] for l in capas} for k in IDIOMAS}
        pun_sal = {k: [] for k in IDIOMAS}
        for k in IDIOMAS:
            for q in cand[k]:
                kk = len(q)
                # posiciones que predicen t1..tk: las k anteriores a la ultima
                pos = list(range(-(kk + 1), -1))
                jl, ml, _ = lente.apply(model, s["prompt"] + tok.decode(q),
                                        layers=capas, positions=pos,
                                        max_seq_len=512 + args.max_tokens_palabra,
                                        use_jacobian=True)
                for l in capas:
                    lp = torch.log_softmax(jl[l].float(), dim=-1)      # [k, V]
                    pun[k][l].append(float(lp[torch.arange(kk), torch.tensor(q)].mean()))
                    pun1[k][l].append(float(lp[0, q[0]]))
                lps = torch.log_softmax(ml.float(), dim=-1)
                pun_sal[k].append(float(lps[torch.arange(kk), torch.tensor(q)].mean()))
        for k in IDIOMAS:
            t = torch.tensor(pun_sal[k]); rr_sal[k] += 1.0 / (int((t > t[i]).sum()) + 1)
            for l in capas:
                t = torch.tensor(pun[k][l]); rr[k][l] += 1.0 / (int((t > t[i]).sum()) + 1)
                t1 = torch.tensor(pun1[k][l]); rr1[k][l] += 1.0 / (int((t1 > t1[i]).sum()) + 1)
        if (i + 1) % 10 == 0:
            print(f"[mt]   {i+1}/{n}", flush=True)

    print(f"\n[mt] CONTROL · salida real (palabra completa): " +
          " · ".join(f"{k}={rr_sal[k]/n:.3f}" for k in IDIOMAS))
    print(f"\n[mt] MRR · izquierda: PALABRA COMPLETA · derecha: solo primer token")
    print(f"[mt] {'capa':>5} | {'es':>6} {'en':>6} {'zh':>6} {'lider':>6} | "
          f"{'es':>6} {'en':>6} {'zh':>6} {'lider':>6}")
    resumen = {"slug": args.slug, "n": n, "capas": capas,
               "salida_completa": {k: rr_sal[k] / n for k in IDIOMAS}, "por_capa": {}}
    for l in capas:
        v = {k: rr[k][l] / n for k in IDIOMAS}
        v1 = {k: rr1[k][l] / n for k in IDIOMAS}
        ld, ld1 = max(v, key=v.get), max(v1, key=v1.get)
        resumen["por_capa"][str(l)] = {"completa": v, "primer_token": v1,
                                       "lider_completa": ld, "lider_primer": ld1}
        marca = "" if ld == ld1 else "   <- discrepan"
        print(f"[mt] L{l:02d}  | {v['es']:6.3f} {v['en']:6.3f} {v['zh']:6.3f} {ld:>6} | "
              f"{v1['es']:6.3f} {v1['en']:6.3f} {v1['zh']:6.3f} {ld1:>6}{marca}")

    os.makedirs(args.out_dir, exist_ok=True)
    ruta = os.path.join(args.out_dir, f"multitoken_{args.slug}.json")
    with open(ruta, "w") as fh:
        json.dump(resumen, fh, indent=1, ensure_ascii=False)
    print(f"\n[mt] -> {ruta}")
    print("[mt] Si los lideres coinciden capa a capa, el atajo del primer token no")
    print("[mt] distorsionaba el resultado. Si discrepan, la fase 7 hay que releerla.")


if __name__ == "__main__":
    main()
