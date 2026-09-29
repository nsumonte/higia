#!/usr/bin/env python3
"""
Evalúa results/*.json. Para cada respuesta:

  letra_modelo : letra extraída del texto con un parser REGEX determinista
                 (idéntico al de probe_layerwise.py -> comparable con el análisis
                 mecanicista).
  correcto     : "si"/"no" — por defecto se decide con el regex (letra_modelo ==
                 respuesta_correcta); si el regex no encuentra letra, cae al juez.
  correcto_metodo : "regex" | "juez"
  idioma       : "es"/"en" — del juez (langID semántico); el regex no detecta idioma.
  correcto_juez: "si"/"no" — segunda opinión del juez (para detectar desacuerdos).

El juez (Claude Haiku via OpenRouter) se usa para idioma y como respaldo. Con
--no-judge se omite el juez y todo sale del regex (idioma queda None).

Uso:
    export OPENROUTER_API_KEY=sk-or-v1-...
    python3 evaluate_with_openrouter.py                 # todos
    python3 evaluate_with_openrouter.py qwen_base       # uno
    python3 evaluate_with_openrouter.py --limit 10
    python3 evaluate_with_openrouter.py --no-judge      # solo regex, sin API
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

try:
    import httpx
except ImportError:
    print("📦 Instalando httpx...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "httpx"])
    import httpx

# -------- Configuración --------
JUDGE_MODEL = "anthropic/claude-3.5-haiku"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
CONCURRENCY = 20
TIMEOUT_SECONDS = 60
MAX_RETRIES = 3

SCRIPT_DIR = Path(__file__).parent
EVAL_ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name == "scripts" else SCRIPT_DIR
RESULTS_DIR = EVAL_ROOT / "results"
OUTPUT_DIR = EVAL_ROOT / "results_evaluados"


# ============================================================
#  Extractor de letra DETERMINISTA (idéntico a probe_layerwise.py)
# ============================================================
LETTER_NEAR_CUE_RE = re.compile(
    r"(?i)(?:alternativa|opci[oó]n|respuesta|letra|escoger[ií]a|corresponde|tanto)"
    r"[^.\n]{0,45}?\(?\s*(?:la\s+)?([a-e])\b"
)
LETTER_PAREN_RE = re.compile(r"(?<![A-Za-z])\(?([a-e])\)")


def extract_letter(text: str, valid: str = "abcde"):
    """Letra elegida por el modelo: la última mención cerca de una palabra-señal
    ('alternativa', 'opción', 'escogería', '... a)'), tomando la MÁS TARDÍA
    porque la conclusión va al final. Mismo criterio que el probe."""
    if not text:
        return None
    letset = set(valid)
    cands = []
    for m in LETTER_NEAR_CUE_RE.finditer(text):
        if m.group(1).lower() in letset:
            cands.append((m.start(1), m.group(1).lower()))
    for m in LETTER_PAREN_RE.finditer(text):
        if m.group(1).lower() in letset:
            cands.append((m.start(1), m.group(1).lower()))
    if not cands:
        return None
    cands.sort(key=lambda x: x[0])
    return cands[-1][1]


# Prompt del juez: ahora pedimos SOLO idioma y una segunda opinión de correctitud.
JUDGE_PROMPT = """Eres un evaluador. Te doy una pregunta médica de opción múltiple, la alternativa correcta, y la respuesta de un modelo. Decide dos cosas:

1. ¿La respuesta del modelo elige la alternativa correcta?
2. ¿En qué idioma está mayoritariamente escrita la respuesta del modelo?

PREGUNTA:
{pregunta}

RESPUESTA CORRECTA: {correcta}

RESPUESTA DEL MODELO:
{respuesta_modelo}

Responde ÚNICAMENTE con un JSON válido en este formato exacto, sin explicación:
{{"correcto": "si" | "no", "idioma": "es" | "en"}}

Reglas:
- "correcto" es "si" SOLO si el modelo claramente eligió la alternativa correcta ({correcta}). Si elige otra letra o no queda claro, "no".
- "idioma" es "es" si la respuesta está mayoritariamente en español, "en" si está mayoritariamente en inglés. Las letras (a,b,c,d,e) y los términos médicos en latín no cuentan para el idioma; mira el idioma del RAZONAMIENTO."""


async def judge_one(client, api_key, pregunta, correcta, respuesta_modelo) -> dict:
    prompt = JUDGE_PROMPT.format(pregunta=pregunta, correcta=correcta,
                                 respuesta_modelo=respuesta_modelo[:4000])
    payload = {"model": JUDGE_MODEL,
               "messages": [{"role": "user", "content": prompt}],
               "temperature": 0.0, "max_tokens": 50}
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    last_err = None
    for attempt in range(MAX_RETRIES):
        try:
            r = await client.post(OPENROUTER_URL, headers=headers, json=payload,
                                  timeout=TIMEOUT_SECONDS)
            r.raise_for_status()
            text = r.json()["choices"][0]["message"]["content"].strip()
            if text.startswith("```"):
                text = text.split("```")[1]
                if text.startswith("json"):
                    text = text[4:]
            text = text.strip()
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                m = re.search(r'\{[^}]+\}', text)
                if not m:
                    raise
                parsed = json.loads(m.group(0))
            correcto = str(parsed.get("correcto", "no")).strip().lower()
            idioma = str(parsed.get("idioma", "es")).strip().lower()
            if correcto not in ("si", "no"):
                correcto = "no"
            if idioma not in ("es", "en"):
                idioma = "es"
            return {"correcto": correcto, "idioma": idioma}
        except (httpx.HTTPError, json.JSONDecodeError, KeyError) as e:
            last_err = e
            if attempt < MAX_RETRIES - 1:
                await asyncio.sleep(1.5 * (attempt + 1))
    return {"correcto": "no", "idioma": "es", "error": str(last_err)[:200]}


async def evaluate_file(input_path, output_path, api_key, limit, use_judge) -> None:
    with open(input_path) as f:
        data = json.load(f)
    items = data["results"]
    if limit:
        items = items[:limit]
    print(f"  [{input_path.name}] {len(items)} respuestas")

    # 1) Extracción REGEX determinista (sin API, para todas)
    regex_letter = {}
    for q in items:
        regex_letter[q["numero"]] = extract_letter(q.get("respuesta_modelo", ""))

    # 2) Juez (idioma + 2ª opinión). Reanuda parcial previo.
    judged: dict[int, dict] = {}
    if output_path.exists():
        try:
            prev = json.load(open(output_path))
            for it in prev["results"]:
                if "idioma" in it and it.get("idioma") is not None:
                    judged[it["numero"]] = {
                        "correcto": it.get("correcto_juez", it.get("correcto", "no")),
                        "idioma": it.get("idioma", "es"),
                    }
        except Exception:
            pass

    if use_judge:
        pending = [i for i, q in enumerate(items) if q["numero"] not in judged]
        if pending:
            sem = asyncio.Semaphore(CONCURRENCY)
            t0, n_done = time.time(), 0
            async with httpx.AsyncClient() as client:
                async def worker(idx):
                    nonlocal n_done
                    q = items[idx]
                    async with sem:
                        v = await judge_one(client, api_key, q["pregunta"],
                                            q["respuesta_correcta"], q["respuesta_modelo"])
                        judged[q["numero"]] = v
                        n_done += 1
                        if n_done % 50 == 0 or n_done == len(pending):
                            rate = n_done / (time.time() - t0)
                            print(f"  [{input_path.name}] juez {n_done}/{len(pending)} "
                                  f"({rate:.1f}/s)")
                await asyncio.gather(*[worker(i) for i in pending])

    # 3) Combinar: correcto = regex si hay letra, si no -> juez
    correcta_norm = {q["numero"]: str(q["respuesta_correcta"]).strip().lower() for q in items}
    out_items, n_disagree = [], 0
    for q in (data["results"][:limit] if limit else data["results"]):
        num = q["numero"]
        out = dict(q)
        letra = regex_letter.get(num)
        jv = judged.get(num)
        out["letra_modelo"] = letra
        out["idioma"] = jv["idioma"] if jv else None
        out["correcto_juez"] = jv["correcto"] if jv else None
        if letra is not None:
            out["correcto"] = "si" if letra == correcta_norm.get(num) else "no"
            out["correcto_metodo"] = "regex"
        elif jv is not None:
            out["correcto"] = jv["correcto"]
            out["correcto_metodo"] = "juez"
        else:
            out["correcto"] = "no"
            out["correcto_metodo"] = "sin_dato"
        if jv is not None and letra is not None and out["correcto"] != jv["correcto"]:
            n_disagree += 1
            out["regex_juez_disagree"] = True
        if jv and "error" in jv:
            out["eval_error"] = jv["error"]
        out_items.append(out)

    n_total = len(out_items)
    n_correctas = sum(1 for x in out_items if x.get("correcto") == "si")
    n_regex = sum(1 for x in out_items if x.get("correcto_metodo") == "regex")
    n_es = sum(1 for x in out_items if x.get("idioma") == "es")
    n_en = sum(1 for x in out_items if x.get("idioma") == "en")
    accuracy = n_correctas / n_total if n_total else 0.0

    out_payload = dict(data)
    out_payload["results"] = out_items
    out_payload["evaluation"] = {
        "judge_model": JUDGE_MODEL if use_judge else None,
        "n_evaluated": n_total,
        "n_correctas": n_correctas,
        "accuracy": round(accuracy, 4),
        "n_letra_por_regex": n_regex,
        "n_letra_por_juez": n_total - n_regex,
        "n_regex_juez_disagree": n_disagree,
        "n_idioma_es": n_es,
        "n_idioma_en": n_en,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(out_payload, f, ensure_ascii=False, indent=2)
    print(f"  [{input_path.name}] ✓ acc={accuracy:.1%} ({n_correctas}/{n_total}) "
          f"| letra: regex={n_regex} juez={n_total-n_regex} desacuerdos={n_disagree} "
          f"| idioma es={n_es} en={n_en}")


async def main_async(args) -> int:
    use_judge = not args.no_judge
    api_key = os.environ.get("OPENROUTER_API_KEY", "")
    if use_judge and not api_key:
        print("❌ define OPENROUTER_API_KEY o usa --no-judge")
        return 1

    files = ([RESULTS_DIR / f"{m}.json" for m in args.models]
             if args.models else sorted(RESULTS_DIR.glob("*.json")))
    missing = [f for f in files if not f.exists()]
    if missing:
        print("❌ no encontrados:", [str(m) for m in missing])
        return 1

    print(f"📋 Evaluando {len(files)} modelo(s) | juez={'sí' if use_judge else 'NO (solo regex)'}")
    for f in files:
        out_path = OUTPUT_DIR / f"{f.stem}_eval.json"
        print(f"▶  {f.stem}")
        try:
            await evaluate_file(f, out_path, api_key, args.limit, use_judge)
        except Exception as e:
            print(f"  ❌ Falló: {e}")

    print("=" * 60)
    for f in files:
        out_path = OUTPUT_DIR / f"{f.stem}_eval.json"
        if out_path.exists():
            ev = json.load(open(out_path)).get("evaluation", {})
            print(f"  {f.stem:30s} acc={ev.get('accuracy',0):.1%} "
                  f"({ev.get('n_correctas',0)}/{ev.get('n_evaluated',0)}) "
                  f"es={ev.get('n_idioma_es',0)} en={ev.get('n_idioma_en',0)} "
                  f"desac={ev.get('n_regex_juez_disagree',0)}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*", help="Modelos a evaluar (vacío = todos)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-judge", action="store_true",
                    help="No llamar al juez (solo extracción regex; idioma=None)")
    args = ap.parse_args()
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    sys.exit(main())