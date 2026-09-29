#!/usr/bin/env python3
"""
cot_teacher.py — CoT con un teacher de OpenRouter para lo que el base no saca.
==============================================================================
De los 2600 MCQ de v6, el base resolvio 2278 (87.6%). Los 322 restantes no
salieron en 4 intentos: el rejection sampling on-policy los pierde POR
DEFINICION, porque no se puede muestrear una traza correcta de un modelo que no
llega a la respuesta.

Es la limitacion conocida de STaR/RFT: el metodo solo cosecha lo que el alumno
ya sabe. Destilar ese residuo de un teacher mas fuerte es el arreglo estandar.

LO QUE SE PIERDE AL HACERLO
La propiedad de *replay on-distribution* — que el CoT lo escriba el propio base —
era parte de por que v5 funciono. Estas trazas NO la tienen: vienen de otro
modelo, con otra forma de razonar. Por eso se marcan aparte en
`Archivo_fuente` (`mcq_v6_teacher`), para poder ablacionarlas despues sin
tener que adivinar cuales eran.

NO SE LE REVELA LA RESPUESTA
Igual que con el base: el teacher resuelve a ciegas y solo se conservan las
trazas que llegan a la letra correcta. Revelarsela produciria una
racionalizacion a posteriori — fluida, convincente y con el razonamiento al
reves. Un item que el teacher tampoco saca es sospechoso de estar mal
planteado, y se reporta en vez de forzarlo.

Uso:
  export OPENROUTER_API_KEY=sk-or-v1-...
  python3 tools/cot_teacher.py --mcq data/mcq_v6_limpio.json \\
      --ya_hechos gen/cot_v6.jsonl --salida gen/cot_v6_teacher.jsonl
"""
import argparse
import asyncio
import collections
import json
import os
import re

RE_FINAL = re.compile(r'respuesta\s*:\s*\(?\s*([a-e])\s*\)?', re.I)

SYSTEM = ("Eres un medico experto que razona en español, paso a paso, sobre "
          "preguntas clinicas de alternativas. No conoces la respuesta de "
          "antemano: la deduces.")

PROMPT = """{enunciado}

Razona en español, paso a paso: analiza el caso, evalúa cada alternativa y explica por qué descartas las incorrectas.

Devuelve SOLO un JSON:
{{"razonamiento": "tu razonamiento completo", "respuesta": "conclusión breve\\n\\nRespuesta: <letra>"}}"""


def enunciado(item):
    ls = [item["stem"].strip(), "", "Alternativas:"]
    for l in "abcde":
        if l in item["options"]:
            ls.append(f"{l}) {item['options'][l]}")
    return "\n".join(ls)


def letra(t):
    m = list(RE_FINAL.finditer(t or ""))
    return m[-1].group(1).lower() if m else None


async def pedir(ses, sem, modelo, key, prompt, reintentos=3):
    import aiohttp
    url = "https://openrouter.ai/api/v1/chat/completions"
    body = {"model": modelo,
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": prompt}],
            "temperature": 0.6,
            "response_format": {"type": "json_object"}}
    async with sem:
        for i in range(reintentos):
            try:
                async with ses.post(url, json=body,
                                    headers={"Authorization": f"Bearer {key}"},
                                    timeout=aiohttp.ClientTimeout(total=240)) as r:
                    if r.status != 200:
                        await asyncio.sleep(2 * (i + 1))
                        continue
                    d = await r.json()
                    return d["choices"][0]["message"]["content"]
            except Exception:
                await asyncio.sleep(2 * (i + 1))
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mcq", required=True)
    ap.add_argument("--ya_hechos", default=None,
                    help="jsonl de los que ya tienen CoT; se excluyen por id")
    ap.add_argument("--salida", required=True)
    ap.add_argument("--modelo", default="deepseek/deepseek-chat-v3.1")
    ap.add_argument("--intentos", type=int, default=2)
    ap.add_argument("--concurrencia", type=int, default=12)
    ap.add_argument("--fuente", default="mcq_v6_teacher")
    args = ap.parse_args()

    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise SystemExit("✗ falta OPENROUTER_API_KEY")

    items = json.load(open(args.mcq))
    hechos = set()
    if args.ya_hechos and os.path.isfile(args.ya_hechos):
        hechos = {json.loads(l)["id"] for l in open(args.ya_hechos) if l.strip()}
    faltan = [q for q in items if q["id"] not in hechos]
    print(f">>> {len(items)} items · {len(hechos)} ya resueltos por el base · "
          f"{len(faltan)} para el teacher ({args.modelo})")
    if not faltan:
        print("  nada que hacer")
        return

    async def corre():
        import aiohttp
        sem = asyncio.Semaphore(args.concurrencia)
        out = {}
        async with aiohttp.ClientSession() as ses:
            async def uno(q):
                for _ in range(args.intentos):
                    txt = await pedir(ses, sem, args.modelo, key,
                                      PROMPT.format(enunciado=enunciado(q)))
                    if not txt:
                        continue
                    try:
                        d = json.loads(txt)
                    except Exception:
                        m = re.search(r'\{.*\}', txt, re.S)
                        if not m:
                            continue
                        try:
                            d = json.loads(m.group(0))
                        except Exception:
                            continue
                    cot, resp = d.get("razonamiento"), d.get("respuesta")
                    if not cot or not resp:
                        continue
                    if letra(resp) != q["correct"]:
                        continue           # el teacher tampoco acerto
                    return q["id"], (cot.strip(), resp.strip())
                return q["id"], None
            hechas = 0
            for fut in asyncio.as_completed([uno(q) for q in faltan]):
                i, r = await fut
                out[i] = r
                hechas += 1
                if hechas % 50 == 0:
                    print(f"    {hechas}/{len(faltan)}", flush=True)
        return out

    res = asyncio.run(corre())
    idx = {q["id"]: q for q in items}
    n_ok = 0
    with open(args.salida, "w") as fh:
        for i, r in res.items():
            if not r:
                continue
            q = idx[i]
            cot, resp = r
            fh.write(json.dumps({
                "id": i, "fuente": q["fuente"],
                "Pregunta": enunciado(q),
                "Razonamiento_Complejo": cot,
                "Respuesta": resp,
                "correct": q["correct"],
                "Archivo_fuente": args.fuente,
                "meta": {**(q.get("meta") or {}), "teacher": args.modelo},
            }, ensure_ascii=False) + "\n")
            n_ok += 1
    fallo = len(res) - n_ok
    print(f"\n>>> el teacher resolvio {n_ok}/{len(faltan)} ({n_ok/len(faltan):.1%})")
    print(f"    {fallo} sin resolver ni por el base ni por el teacher — "
          "sospechosos de estar mal planteados")
    print(f"✓ {args.salida}")


if __name__ == "__main__":
    main()
