#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Construye los corpus de fiteo del J-lens.

El estimador de `jlens` promedia el Jacobiano sobre **texto corrido**, no sobre
prompts con plantilla de chat (upstream usa WikiText-103; las primeras 16
posiciones se descartan justamente para no medir artefactos de plantilla /
attention sinks). Por eso aquí se generan pasajes de prosa, no turnos de chat.

Dos corpus:

  es-med   pasajes de prosa medica en espanol, tomados de `Respuesta` (y
           `Razonamiento_Complejo` si hace falta llegar al largo) de nuestro
           corpus v4, muestreados de forma estratificada por `Archivo_fuente`
           para que ninguna fuente domine el promedio.
  en-wiki  WikiText-103 (split de validacion). Es el corpus con el que se
           fitearon todas las lentes publicadas, asi que sirve de control de
           dependencia de idioma y hace nuestra lente comparable con ellas.

Solo se conservan pasajes que tokenizan a >= --min_tokens, de modo que la
truncacion a `max_seq_len` deje el maximo de posiciones validas
(`max_seq_len - skip_first - 1`).

    python shared/jlens/make_fit_corpus.py --n 100 --out_dir /data/jlens/corpus
"""

from __future__ import annotations

import argparse
import json
import os
import random

MODELO_TOKENIZER = "Qwen/Qwen3.5-9B"
CORPUS_V4 = "/home/nvidia/higia/shared/data/corpus_v4_119455.json"
WIKITEXT_REPO = "Salesforce/wikitext"
WIKITEXT_FILE = "wikitext-103-raw-v1/validation-00000-of-00001.parquet"


def construir_es_medico(n: int, min_tokens: int, max_seq_len: int, tok, seed: int) -> list[str]:
    """Pasajes de prosa medica en espanol, estratificados por fuente."""
    print(f"[es-med] leyendo {CORPUS_V4} ...", flush=True)
    with open(CORPUS_V4) as fh:
        registros = json.load(fh)
    print(f"[es-med] {len(registros)} registros")

    # Agrupar por fuente para muestrear en round-robin.
    por_fuente: dict[str, list[dict]] = {}
    for reg in registros:
        if not reg.get("Respuesta"):
            continue
        por_fuente.setdefault(reg.get("Archivo_fuente", "?"), []).append(reg)
    fuentes = sorted(por_fuente)
    print(f"[es-med] {len(fuentes)} fuentes distintas")
    rng = random.Random(seed)
    for f in fuentes:
        rng.shuffle(por_fuente[f])

    pasajes: list[str] = []
    conteo_fuente: dict[str, int] = {}
    cursores = dict.fromkeys(fuentes, 0)
    # Round-robin sobre fuentes hasta juntar n pasajes suficientemente largos.
    while len(pasajes) < n:
        avanzo = False
        for fuente in fuentes:
            if len(pasajes) >= n:
                break
            i = cursores[fuente]
            if i >= len(por_fuente[fuente]):
                continue
            cursores[fuente] = i + 1
            avanzo = True
            reg = por_fuente[fuente][i]
            # Prosa declarativa primero; el razonamiento se anexa solo si el
            # pasaje no llega al largo minimo.
            texto = reg["Respuesta"].strip()
            if len(tok(texto).input_ids) < min_tokens and reg.get("Razonamiento_Complejo"):
                texto = texto + "\n\n" + reg["Razonamiento_Complejo"].strip()
            if len(tok(texto).input_ids) < min_tokens:
                continue
            pasajes.append(texto)
            conteo_fuente[fuente] = conteo_fuente.get(fuente, 0) + 1
        if not avanzo:
            break

    print(f"[es-med] {len(pasajes)} pasajes; reparto por fuente:")
    for fuente, c in sorted(conteo_fuente.items(), key=lambda kv: -kv[1]):
        print(f"           {c:4d}  {os.path.basename(fuente)}")
    return pasajes


def construir_en_wikitext(n: int, min_tokens: int, tok, seed: int) -> list[str]:
    """Pasajes de WikiText-103 (validacion), agrupando lineas por articulo."""
    import pandas as pd
    from huggingface_hub import hf_hub_download

    print(f"[en-wiki] bajando {WIKITEXT_FILE} ...", flush=True)
    ruta = hf_hub_download(WIKITEXT_REPO, WIKITEXT_FILE, repo_type="dataset")
    df = pd.read_parquet(ruta)
    lineas = [t.strip() for t in df["text"].tolist()]

    # WikiText marca titulos como " = Titulo = "; agrupamos el cuerpo de cada
    # articulo en un solo pasaje de prosa.
    articulos: list[list[str]] = []
    actual: list[str] = []
    for linea in lineas:
        if not linea:
            continue
        es_titulo = linea.startswith("=") and linea.endswith("=")
        if es_titulo and not linea.startswith("= ="):  # titulo de articulo, no de seccion
            if actual:
                articulos.append(actual)
            actual = []
            continue
        if es_titulo:
            continue
        actual.append(linea)
    if actual:
        articulos.append(actual)
    print(f"[en-wiki] {len(articulos)} articulos")

    rng = random.Random(seed)
    rng.shuffle(articulos)

    # El split de validacion tiene ~60 articulos y solo se usan los primeros
    # `max_seq_len` tokens de cada pasaje, asi que troceamos cada articulo en
    # segmentos de `palabras_por_chunk` palabras y vamos tomando en round-robin
    # (un segmento por articulo y vuelta a empezar) para no sesgar el promedio
    # hacia un articulo largo.
    palabras_por_chunk = 200
    chunks_por_articulo: list[list[str]] = []
    for cuerpo in articulos:
        palabras = " ".join(cuerpo).split()
        trozos = [
            " ".join(palabras[i : i + palabras_por_chunk])
            for i in range(0, len(palabras), palabras_por_chunk)
        ]
        chunks_por_articulo.append(trozos)

    pasajes: list[str] = []
    ronda = 0
    while len(pasajes) < n:
        avanzo = False
        for trozos in chunks_por_articulo:
            if len(pasajes) >= n:
                break
            if ronda >= len(trozos):
                continue
            avanzo = True
            texto = trozos[ronda]
            if len(tok(texto).input_ids) < min_tokens:
                continue
            pasajes.append(texto)
        if not avanzo:
            break
        ronda += 1
    print(f"[en-wiki] {len(pasajes)} pasajes ({ronda} segmentos por articulo como maximo)")
    return pasajes


def _chunks_round_robin(documentos: list[str], n: int, min_tokens: int, tok,
                        palabras_por_chunk: int = 200) -> list[str]:
    """Trocea cada documento y toma en round-robin, para no sesgar hacia uno largo."""
    trozos_por_doc = []
    for doc in documentos:
        palabras = doc.split()
        trozos_por_doc.append([
            " ".join(palabras[i : i + palabras_por_chunk])
            for i in range(0, len(palabras), palabras_por_chunk)
        ])
    pasajes: list[str] = []
    ronda = 0
    while len(pasajes) < n:
        avanzo = False
        for trozos in trozos_por_doc:
            if len(pasajes) >= n:
                break
            if ronda >= len(trozos):
                continue
            avanzo = True
            if len(tok(trozos[ronda]).input_ids) >= min_tokens:
                pasajes.append(trozos[ronda])
        if not avanzo:
            break
        ronda += 1
    return pasajes


def construir_es_wiki(n: int, min_tokens: int, tok, seed: int) -> list[str]:
    """Wikipedia en espanol: prosa general en espanol.

    Completa el diseno 2x2 (idioma x dominio) junto con `en_wiki`: comparando
    es_wiki contra en_wiki se aisla el **idioma** a dominio fijo, y es_wiki
    contra es_med aisla el **dominio** a idioma fijo. El par es_med/en_wiki que
    se uso primero confunde las dos variables.
    """
    import pandas as pd
    from huggingface_hub import hf_hub_download

    fichero = "20231101.es/train-00000-of-00013.parquet"
    print(f"[es-wiki] bajando {fichero} ...", flush=True)
    ruta = hf_hub_download("wikimedia/wikipedia", fichero, repo_type="dataset")
    df = pd.read_parquet(ruta, columns=["text"])
    rng = random.Random(seed)
    idx = list(range(len(df)))
    rng.shuffle(idx)
    docs = [df["text"].iloc[i] for i in idx[: n * 3]]
    print(f"[es-wiki] {len(df)} articulos, uso {len(docs)}")
    pasajes = _chunks_round_robin(docs, n, min_tokens, tok)
    print(f"[es-wiki] {len(pasajes)} pasajes")
    return pasajes


def construir_en_med(n: int, min_tokens: int, tok, seed: int) -> list[str]:
    """PubMedQA: prosa medica en ingles (contextos de abstracts)."""
    import pandas as pd
    from huggingface_hub import hf_hub_download

    fichero = "pqa_artificial/train-00000-of-00001.parquet"
    print(f"[en-med] bajando {fichero} ...", flush=True)
    ruta = hf_hub_download("qiaojin/PubMedQA", fichero, repo_type="dataset")
    df = pd.read_parquet(ruta)
    col = "context" if "context" in df.columns else df.columns[-1]
    rng = random.Random(seed)
    idx = list(range(len(df)))
    rng.shuffle(idx)

    docs = []
    for i in idx[: n * 4]:
        v = df[col].iloc[i]
        # el contexto viene como dict con 'contexts' (lista de parrafos)
        if isinstance(v, dict) and "contexts" in v:
            texto = " ".join(list(v["contexts"]))
        elif hasattr(v, "get") and v.get("contexts") is not None:
            texto = " ".join(list(v["contexts"]))
        else:
            texto = str(v)
        if texto.strip():
            docs.append(texto.strip())
    print(f"[en-med] {len(df)} items, uso {len(docs)} contextos")
    pasajes = _chunks_round_robin(docs, n, min_tokens, tok)
    print(f"[en-med] {len(pasajes)} pasajes")
    return pasajes


def construir_chatml_mcq(n: int, min_tokens: int, tok, seed: int, ruta_prompts: str,
                         out_dir: str) -> list[str]:
    """Prompts MCQ ya renderizados en chatml (`<|im_start|>user...`).

    Las lentes de prosa (`es_med`, `en_wiki`) se fitean sobre texto corrido, que
    es lo que hace upstream, pero el harness de evaluacion usa plantilla de chat:
    otra distribucion. Esta lente mide si ese desajuste importa.

    El split es **disjunto**: se guardan los `question_id` usados para fitear,
    de modo que el analisis posterior pueda excluirlos y no leer con una lente
    linealizada sobre las mismas preguntas que esta midiendo.
    """
    with open(ruta_prompts) as fh:
        items = json.load(fh)
    print(f"[chatml] {len(items)} items en {os.path.basename(ruta_prompts)}")

    rng = random.Random(seed)
    idx = list(range(len(items)))
    rng.shuffle(idx)

    pasajes, usados = [], []
    for i in idx:
        if len(pasajes) >= n:
            break
        texto = items[i].get("prompt")
        if not texto or len(tok(texto).input_ids) < min_tokens:
            continue
        pasajes.append(texto)
        usados.append(items[i].get("question_id", f"idx{i}"))

    ruta_usados = os.path.join(out_dir, "chatml_mcq_ids_de_fiteo.json")
    with open(ruta_usados, "w") as fh:
        json.dump({"ruta_prompts": ruta_prompts, "seed": seed, "question_ids": usados}, fh,
                  indent=1, ensure_ascii=False)
    print(f"[chatml] {len(pasajes)} pasajes; ids de fiteo -> {ruta_usados}")
    print(f"[chatml] EXCLUIR esos {len(usados)} question_id del analisis posterior")
    return pasajes


def informe(nombre: str, pasajes: list[str], tok, max_seq_len: int, skip_first: int = 16) -> dict:
    largos = [len(tok(p).input_ids) for p in pasajes]
    validas = [min(l, max_seq_len) - skip_first - 1 for l in largos]
    est = {
        "n": len(pasajes),
        "tokens_min": min(largos),
        "tokens_mediana": sorted(largos)[len(largos) // 2],
        "tokens_max": max(largos),
        "pos_validas_min": min(validas),
        "pos_validas_medias": sum(validas) / len(validas),
    }
    print(f"[{nombre}] {est}")
    return est


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=100, help="pasajes por corpus")
    ap.add_argument("--min_tokens", type=int, default=128)
    ap.add_argument("--max_seq_len", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", default="/data/jlens/corpus")
    ap.add_argument("--which", default="both",
                    choices=["es", "en", "both", "chatml", "es_wiki", "en_med"])
    ap.add_argument("--prompts_mcq",
                    default="/home/nvidia/higia/models/qwen35-9b_BASE/eval/prompts.json",
                    help="JSON de prompts MCQ ya formateados (campo 'prompt')")
    ap.add_argument("--model_path", default=MODELO_TOKENIZER)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model_path)

    resumen = {}
    if args.which in ("es", "both"):
        pasajes = construir_es_medico(args.n, args.min_tokens, args.max_seq_len, tok, args.seed)
        resumen["es_med"] = informe("es-med", pasajes, tok, args.max_seq_len)
        ruta = os.path.join(args.out_dir, f"fit_es_medico_{len(pasajes)}.json")
        with open(ruta, "w") as fh:
            json.dump(pasajes, fh, ensure_ascii=False, indent=1)
        resumen["es_med"]["ruta"] = ruta
        print(f"[es-med] -> {ruta}")

    if args.which in ("en", "both"):
        pasajes = construir_en_wikitext(args.n, args.min_tokens, tok, args.seed)
        resumen["en_wiki"] = informe("en-wiki", pasajes, tok, args.max_seq_len)
        ruta = os.path.join(args.out_dir, f"fit_en_wikitext_{len(pasajes)}.json")
        with open(ruta, "w") as fh:
            json.dump(pasajes, fh, ensure_ascii=False, indent=1)
        resumen["en_wiki"]["ruta"] = ruta
        print(f"[en-wiki] -> {ruta}")

    for clave, constructor, nombre in (
        ("es_wiki", construir_es_wiki, "es-wiki"),
        ("en_med", construir_en_med, "en-med"),
    ):
        if args.which != clave:
            continue
        pasajes = constructor(args.n, args.min_tokens, tok, args.seed)
        resumen[clave] = informe(nombre, pasajes, tok, args.max_seq_len)
        ruta = os.path.join(args.out_dir, f"fit_{clave}_{len(pasajes)}.json")
        with open(ruta, "w") as fh:
            json.dump(pasajes, fh, ensure_ascii=False, indent=1)
        resumen[clave]["ruta"] = ruta
        print(f"[{nombre}] -> {ruta}")

    if args.which == "chatml":
        pasajes = construir_chatml_mcq(
            args.n, args.min_tokens, tok, args.seed, args.prompts_mcq, args.out_dir
        )
        resumen["chatml_mcq"] = informe("chatml", pasajes, tok, args.max_seq_len)
        ruta = os.path.join(args.out_dir, f"fit_chatml_mcq_{len(pasajes)}.json")
        with open(ruta, "w") as fh:
            json.dump(pasajes, fh, ensure_ascii=False, indent=1)
        resumen["chatml_mcq"]["ruta"] = ruta
        print(f"[chatml] -> {ruta}")

    with open(os.path.join(args.out_dir, "corpus_resumen.json"), "w") as fh:
        json.dump(resumen, fh, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
