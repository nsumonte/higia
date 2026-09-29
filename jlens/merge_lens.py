#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Mergea las lentes por shard y valida la lente resultante.

`JacobianLens.merge()` hace la media ponderada por `n_prompts`; como el
estimador es una media de Jacobianos, mergear shards es exactamente equivalente
a haber fiteado en un solo proceso.

La validacion es cuantitativa, no solo un top-5 a ojo: para cada prompt sonda
con una respuesta conocida se reporta el **rango** del token de la respuesta
bajo el J-lens y bajo el logit lens, capa por capa. Si el J-lens sirve, ese
rango debe ser mucho menor y volverse pequeno en capas mas tempranas.

    python shared/jlens/merge_lens.py --in_dir /data/jlens/qwen35-9b_BASE/es_med \
        --out models/qwen35-9b_BASE/interp/jlens/lens_es_med.pt --validate
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import torch

#: Sondas: (prompt, respuesta esperada). Viven en `sondas.json` para poder
#: ampliarlas sin tocar codigo; `check_sondas.py` verifica que no colisionen en
#: el primer token y que el modelo sepa la respuesta. La respuesta se prueba con
#: y sin espacio inicial y en minusculas; se usa la mejor variante.
RUTA_SONDAS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sondas.json")


def cargar_sondas(ruta: str = RUTA_SONDAS) -> list[tuple[str, str]]:
    with open(ruta) as fh:
        return [(s["prompt"], s["respuesta"]) for s in json.load(fh)["sondas"]]


SONDAS = cargar_sondas()

def variantes_de_token(tok, palabra: str) -> list[tuple[str, int]]:
    """Ids del primer token de las grafias plausibles de `palabra`.

    Sin `.capitalize()`: las sondas terminan en "...es el" / "...se llama", asi
    que la continuacion natural va en minuscula o con la mayuscula que ya trae
    el nombre propio. Ademas `"hemoglobina".capitalize()` tokeniza como 'H'
    suelto, que colisiona con cualquier otra respuesta que empiece por H y
    ensucia la metrica discriminativa sin aportar señal.
    """
    vistos: dict[int, str] = {}
    for variante in (palabra, " " + palabra, palabra.lower(), " " + palabra.lower()):
        ids = tok(variante, add_special_tokens=False).input_ids
        if ids and ids[0] not in vistos:
            vistos[ids[0]] = variante
    return [(v, i) for i, v in vistos.items()]


def rango_de(logits: torch.Tensor, token_id: int) -> int:
    """Rango 1-indexado de `token_id` en `logits` (1 = argmax)."""
    return int((logits > logits[token_id]).sum().item()) + 1


def mejor_rango(logits: torch.Tensor, opciones: list[tuple[str, int]]) -> tuple[int, str]:
    rangos = [(rango_de(logits, tid), var) for var, tid in opciones]
    return min(rangos)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in_dir", required=True, help="dir con lens_shard*.pt")
    ap.add_argument("--out", required=True, help="ruta de la lente final (.pt)")
    ap.add_argument("--dtype", default="float16", choices=["float16", "float32"])
    ap.add_argument("--validate", action="store_true", help="carga el modelo y mide rangos")
    ap.add_argument("--model_path", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--report_layers", default="",
                    help="capas del informe; vacio = una cada 4 + las 3 ultimas")
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--verbose", action="store_true",
                    help="detalle por sonda; con 59 sondas son ~600 lineas")
    args = ap.parse_args()

    import jlens

    rutas = sorted(glob.glob(os.path.join(args.in_dir, "lens_shard*.pt")))
    if not rutas:
        raise SystemExit(f"no hay lens_shard*.pt en {args.in_dir}")
    print(f"[merge] {len(rutas)} shards:")
    lentes = []
    for r in rutas:
        lente = jlens.JacobianLens.load(r)
        print(f"          {os.path.basename(r)}  n_prompts={lente.n_prompts}")
        lentes.append(lente)
    final = jlens.JacobianLens.merge(lentes)
    print(f"[merge] {final!r}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    final.save(args.out, dtype=getattr(torch, args.dtype))
    print(f"[merge] -> {args.out} ({os.path.getsize(args.out) / 1e6:.0f} MB, {args.dtype})")

    # Diagnostico estructural: la diagonal de J_l debe tender a la identidad al
    # acercarse a la capa objetivo (transporte ~= identidad a una capa).
    import math

    diag_por_capa = {}
    print("\n[diag] capa  ||J||/sqrt(d)  diag_media  offdiag_media")
    for l in final.source_layers:
        J = final.jacobians[l].float()
        d = J.shape[0]
        diag = J.diagonal().mean().item()
        off = (J.sum() - J.diagonal().sum()).item() / (d * d - d)
        diag_por_capa[l] = diag
        print(f"[diag] L{l:02d}   {J.norm().item() / math.sqrt(d):11.3f}  {diag:10.4f}  {off:13.2e}")

    resumen = {
        "shards": len(rutas),
        "n_prompts": final.n_prompts,
        "source_layers": final.source_layers,
        "d_model": final.d_model,
        "out": args.out,
        "diag_media_por_capa": diag_por_capa,
    }

    if args.validate:
        import transformers

        tok = transformers.AutoTokenizer.from_pretrained(args.model_path)
        hf = transformers.AutoModelForCausalLM.from_pretrained(
            args.model_path, dtype=torch.bfloat16
        ).to("cuda:0")
        model = jlens.from_hf(hf, tok)

        if args.report_layers:
            capas = [int(x) for x in args.report_layers.split(",")]
        else:
            capas = sorted(
                {l for l in final.source_layers if l % 4 == 0}
                | set(final.source_layers[-3:])
            )
        capas = [l for l in capas if l in final.source_layers]
        print(f"\n[val] capas del informe: {capas}")

        # Ids candidatos de TODAS las sondas: hacen falta para la accuracy
        # discriminativa, que es la metrica honesta. El rango crudo esta
        # confundido por la frecuencia del token: 'ri' (riñón), 'pen'
        # (penicilina), 'ins' (insulina) y 'p' (páncreas) son subpalabras
        # frecuentisimas, asi que en capas tempranas el logit lens las rankea
        # alto solo por su prior unigrama, sin leer ningun contenido. Preguntar
        # "entre las N respuestas candidatas, ¿gana la correcta?" elimina ese
        # sesgo: una lente que solo tenga el prior de frecuencia acierta 1/N.
        candidatos = [variantes_de_token(tok, esp) for _, esp in SONDAS]

        # Tensor [n_sondas, max_variantes] con padding para puntuar de una sola
        # pasada: con 59 sondas x 31 capas x 2 lentes, hacerlo con .item() por
        # variante serian ~200k sincronizaciones GPU->CPU.
        _max_var = max(len(o) for o in candidatos)
        _ids = torch.zeros(len(candidatos), _max_var, dtype=torch.long)
        _mask = torch.zeros(len(candidatos), _max_var, dtype=torch.bool)
        for i, opts in enumerate(candidatos):
            for j, (_, tid) in enumerate(opts):
                _ids[i, j], _mask[i, j] = tid, True

        def puntajes(logits: torch.Tensor) -> torch.Tensor:
            """Puntaje de cada sonda = mejor logit entre sus variantes. -> [n_sondas]"""
            ids = _ids.to(logits.device)
            mask = _mask.to(logits.device)
            return logits[ids].masked_fill(~mask, float("-inf")).max(dim=1).values

        def rango_entre_candidatos(logits: torch.Tensor, idx: int) -> int:
            """Rango 1-indexado de la sonda `idx` entre las N candidatas."""
            s = puntajes(logits)
            return int((s > s[idx]).sum().item()) + 1

        disc = {l: {"jlens": 0, "logit": 0, "rr_jlens": 0.0, "rr_logit": 0.0} for l in capas}

        tabla = []
        for idx_sonda, (prompt, esperado) in enumerate(SONDAS):
            opciones = variantes_de_token(tok, esperado)
            jl, _, _ = final.apply(model, prompt, layers=capas, positions=[-1], use_jacobian=True)
            ll, ml, _ = final.apply(model, prompt, layers=capas, positions=[-1], use_jacobian=False)
            if args.verbose:
                print(f"\n[val] {prompt!r}  esperado={esperado!r}")
                print(f"[val]   capa   rango J-lens   rango logit    top-{args.topk} J-lens")
            fila = {"prompt": prompt, "esperado": esperado, "capas": {}}
            for l in capas:
                r_j, var_j = mejor_rango(jl[l][0].float(), opciones)
                r_l, _ = mejor_rango(ll[l][0].float(), opciones)
                if args.verbose:
                    top = " | ".join(
                        repr(tok.decode([i]).strip())
                        for i in jl[l][0].float().topk(args.topk).indices.tolist()
                    )
                    marca = "  <<<" if r_j < r_l else ""
                    print(f"[val]   L{l:02d}   {r_j:11d}   {r_l:11d}    {top}{marca}")
                fila["capas"][l] = {"rango_jlens": r_j, "rango_logit": r_l, "variante": var_j}
                # Discriminativa: rango de la sonda correcta entre las N candidatas.
                # accuracy = rango 1; MRR = 1/rango, mas granular (distingue
                # "casi acierta" de "no tiene ni idea").
                rc_j = rango_entre_candidatos(jl[l][0].float(), idx_sonda)
                rc_l = rango_entre_candidatos(ll[l][0].float(), idx_sonda)
                disc[l]["jlens"] += rc_j == 1
                disc[l]["logit"] += rc_l == 1
                disc[l]["rr_jlens"] += 1.0 / rc_j
                disc[l]["rr_logit"] += 1.0 / rc_l
            r_m, _ = mejor_rango(ml[0].float(), opciones)
            top_m = " | ".join(
                repr(tok.decode([i]).strip()) for i in ml[0].float().topk(args.topk).indices.tolist()
            )
            if args.verbose:
                print(f"[val]   modelo rango={r_m}  top-{args.topk}: {top_m}")
            fila["rango_modelo"] = r_m
            tabla.append(fila)

        # Resumen agregado: en cuantas (sonda, capa) gana cada lente.
        gana_j = sum(
            1 for f in tabla for c in f["capas"].values()
            if c["rango_jlens"] < c["rango_logit"]
        )
        gana_l = sum(
            1 for f in tabla for c in f["capas"].values()
            if c["rango_logit"] < c["rango_jlens"]
        )
        total = sum(len(f["capas"]) for f in tabla)
        print(f"\n[val] rango crudo: J-lens gana en {gana_j}/{total} pares (sonda, capa); "
              f"logit lens gana en {gana_l}/{total}")
        print("[val]   (agregado poco informativo: en capas tempranas ninguna lente lee "
              "contenido\n[val]    y el rango crudo mide frecuencia del token, no conocimiento)")

        n_s = len(SONDAS)
        azar = 1.0 / n_s
        print(f"\n[disc] discriminativa entre {n_s} respuestas candidatas "
              f"(azar: acc={azar:.1%}, MRR={sum(1/r for r in range(1, n_s+1))/n_s:.3f})")
        print("[disc] capa    acc J-lens   acc logit    MRR J-lens   MRR logit")
        for l in capas:
            aj, al = disc[l]["jlens"] / n_s, disc[l]["logit"] / n_s
            mj, ml_ = disc[l]["rr_jlens"] / n_s, disc[l]["rr_logit"] / n_s
            marca = "  <<<" if mj > ml_ else ""
            print(f"[disc] L{l:02d}     {aj:8.1%}   {al:9.1%}    {mj:9.3f}   {ml_:9.3f}{marca}")
        resumen["discriminativa"] = {
            "n_sondas": n_s,
            "azar": azar,
            "por_capa": {
                str(l): {
                    "acc_jlens": disc[l]["jlens"] / n_s,
                    "acc_logit": disc[l]["logit"] / n_s,
                    "mrr_jlens": disc[l]["rr_jlens"] / n_s,
                    "mrr_logit": disc[l]["rr_logit"] / n_s,
                }
                for l in capas
            },
        }
        resumen["validacion"] = {
            "sondas": tabla,
            "gana_jlens": gana_j,
            "gana_logit": gana_l,
            "total_pares": total,
        }

    ruta_resumen = os.path.splitext(args.out)[0] + "_resumen.json"
    with open(ruta_resumen, "w") as fh:
        json.dump(resumen, fh, indent=2, ensure_ascii=False)
    print(f"\n[merge] resumen -> {ruta_resumen}")


if __name__ == "__main__":
    main()
