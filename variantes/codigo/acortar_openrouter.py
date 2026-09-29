#!/usr/bin/env python3
"""
acortar_openrouter.py — acorta SOLO los ejemplos que no caben en el limite.
===========================================================================
El trainer trunca por `max_seq_len`, y truncar un ejemplo de razonamiento le
corta la cola: el modelo aprende a razonar sin concluir. Medido sobre los
12 044 MCQ generados para v5, con la plantilla real de Qwen3.5:

    ejemplo completo:  p50=1801  p90=3082  p99=5462  max=6376
    por encima de 4096: 464 (3.9%), con un exceso medio de 863 tokens

O sea que el problema afecta a una minoria, y recortar los 12 044 por una regla
general (como hacia `recortar_respuestas.py`) sacrifica contenido bueno en el
96% que ya cabia. Aqui solo se tocan los que se pasan.

QUE SE LE PIDE AL MODELO
Comprimir razonamiento y respuesta hasta un presupuesto de palabras, con dos
invariantes que se VERIFICAN al volver, no se asumen:

  1. la respuesta final tiene que seguir terminando en `Respuesta: (letra)`
     con la MISMA letra — es lo que alinea el target con el `--elicit_suffix`
     del arnes de evaluacion;
  2. el resultado tiene que caber de verdad bajo el limite, medido con el
     tokenizer real y la plantilla real.

Si un item falla cualquiera de las dos, se reintenta con un presupuesto mas
agresivo; si sigue fallando, se deja el ORIGINAL y se reporta. Nunca se escribe
un ejemplo roto por haber querido acortarlo.

El reparto entre razonamiento y respuesta lo decide el modelo: lo que importa
es el total.

La API key se lee de OPENROUTER_API_KEY. No se escribe en disco.

Uso:
  export OPENROUTER_API_KEY=sk-or-v1-...
  python3 tools/acortar_openrouter.py --cot gen/cot_mcq.jsonl \\
      --salida gen/cot_mcq_4096.jsonl --limite 4096
"""
import argparse
import asyncio
import collections
import json
import os
import re
import sys

RE_LINEA = re.compile(r'respuesta\s*:\s*\(?\s*([a-e])\s*\)?', re.I)

SYSTEM = ("Eres un editor medico. Comprimes razonamiento clinico sin perder los "
          "pasos que justifican la respuesta ni los descartes de las "
          "alternativas incorrectas. No inventas contenido nuevo.")

PROMPT = """Comprime el siguiente razonamiento y su respuesta final.

PRESUPUESTO: entre el razonamiento y la respuesta no puedes superar {palabras} palabras EN TOTAL (ahora suman {actual}). Reparte como quieras entre los dos.

REGLAS
- Conserva los pasos que llevan a la alternativa correcta y por que se descartan las otras. Elimina repeticiones, preambulos y reformulaciones.
- La respuesta final DEBE terminar exactamente con la linea: Respuesta: {letra}
- No cambies la alternativa elegida.
- Escribe en español.

PREGUNTA:
{pregunta}

RAZONAMIENTO ACTUAL:
{razonamiento}

RESPUESTA ACTUAL:
{respuesta}

Devuelve SOLO un JSON: {{"razonamiento": "...", "respuesta": "..."}}"""


def letra(t):
    m = list(RE_LINEA.finditer(t or ""))
    return m[-1].group(1).lower() if m else None


async def pedir(sesion, sem, modelo, key, payload_prompt, reintentos=3):
    import aiohttp
    url = "https://openrouter.ai/api/v1/chat/completions"
    body = {"model": modelo,
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": payload_prompt}],
            "temperature": 0.2,
            "response_format": {"type": "json_object"}}
    async with sem:
        for i in range(reintentos):
            try:
                async with sesion.post(
                        url, json=body,
                        headers={"Authorization": f"Bearer {key}"},
                        timeout=aiohttp.ClientTimeout(total=180)) as r:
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
    ap.add_argument("--cot", required=True)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--limite", type=int, default=4096)
    ap.add_argument("--modelo", default="google/gemini-2.5-flash-lite")
    ap.add_argument("--concurrencia", type=int, default=16)
    ap.add_argument("--margen", type=int, default=64,
                    help="tokens de holgura bajo el limite")
    ap.add_argument("--model_path", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    key = os.environ.get("OPENROUTER_API_KEY")
    if not key and not args.dry_run:
        raise SystemExit("✗ falta OPENROUTER_API_KEY en el entorno")

    from transformers import AutoTokenizer
    from jinja2 import Template
    tok = AutoTokenizer.from_pretrained(args.model_path,
                                        token=os.environ.get("HF_TOKEN"))
    tmpl = Template(tok.chat_template)

    def total_tok(preg, cot, resp):
        a = f"<think>\n{cot}\n</think>\n\n{resp}"
        full = tmpl.render(messages=[{"role": "user", "content": preg},
                                     {"role": "assistant", "content": a}],
                           bos_token=tok.bos_token, eos_token=tok.eos_token,
                           add_generation_prompt=False)
        return len(tok(full, add_special_tokens=False).input_ids)

    R = [json.loads(l) for l in open(args.cot) if l.strip()]
    T = [total_tok(r["Pregunta"], r["Razonamiento_Complejo"], r["Respuesta"])
         for r in R]
    idx = [i for i, t in enumerate(T) if t > args.limite]
    print(f">>> {len(R)} items · {len(idx)} superan {args.limite} "
          f"({len(idx)/len(R):.1%})")
    if not idx:
        print("  nada que acortar")
        return
    if args.dry_run:
        ex = sorted(T[i] for i in idx)
        print(f"  de esos: p50={ex[len(ex)//2]} max={ex[-1]}")
        print("(DRY-RUN)")
        return

    async def corre():
        import aiohttp
        sem = asyncio.Semaphore(args.concurrencia)
        res = {}
        async with aiohttp.ClientSession() as ses:
            async def uno(i, agresivo=0):
                r = R[i]
                pal_actual = len(r["Razonamiento_Complejo"].split()) + \
                    len(r["Respuesta"].split())
                # exceso en tokens -> presupuesto en palabras, con un factor
                # extra en cada reintento
                sobra = T[i] - (args.limite - args.margen)
                objetivo = max(120, int((pal_actual - sobra * 0.75)
                                        * (0.8 ** agresivo)))
                p = PROMPT.format(palabras=objetivo, actual=pal_actual,
                                  letra=r["correct"], pregunta=r["Pregunta"],
                                  razonamiento=r["Razonamiento_Complejo"],
                                  respuesta=r["Respuesta"])
                txt = await pedir(ses, sem, args.modelo, key, p)
                if not txt:
                    return None
                try:
                    d = json.loads(txt)
                except Exception:
                    m = re.search(r'\{.*\}', txt, re.S)
                    if not m:
                        return None
                    try:
                        d = json.loads(m.group(0))
                    except Exception:
                        return None
                cot, resp = d.get("razonamiento"), d.get("respuesta")
                if not cot or not resp:
                    return None
                if letra(resp) != r["correct"]:
                    return None
                if total_tok(r["Pregunta"], cot, resp) > args.limite:
                    return None
                return cot, resp

            async def con_reintentos(i):
                for a in range(3):
                    out = await uno(i, a)
                    if out:
                        return i, out, a
                return i, None, 3

            tareas = [con_reintentos(i) for i in idx]
            hechas = 0
            for fut in asyncio.as_completed(tareas):
                i, out, a = await fut
                res[i] = (out, a)
                hechas += 1
                if hechas % 50 == 0:
                    print(f"    {hechas}/{len(idx)}", flush=True)
        return res

    res = asyncio.run(corre())

    est = collections.Counter()
    fuera = []
    for i, r in enumerate(R):
        r = dict(r)
        if i in res and res[i][0]:
            cot, resp = res[i][0]
            r["Razonamiento_Complejo"], r["Respuesta"] = cot, resp
            r["acortado"] = True
            est[f"acortado_intento_{res[i][1]+1}"] += 1
        else:
            if i in res:
                est["fallo_se_deja_original"] += 1
            r["acortado"] = False
        fuera.append(r)

    T2 = [total_tok(r["Pregunta"], r["Razonamiento_Complejo"], r["Respuesta"])
          for r in fuera]
    quedan = sum(1 for t in T2 if t > args.limite)
    print(f"\n>>> resultado")
    for k, v in est.most_common():
        print(f"    {k:26s} {v:5d}")
    print(f"\n  siguen por encima de {args.limite}: {quedan} "
          f"(antes {len(idx)})")
    malos = [r for r in fuera if letra(r["Respuesta"]) != r["correct"]]
    if malos:
        raise SystemExit(f"✗ {len(malos)} perdieron la letra correcta. No escribo.")
    print(f"  ✓ los {len(fuera)} conservan `Respuesta: (letra)` con su letra")

    with open(args.salida, "w") as fh:
        for r in fuera:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\n✓ {args.salida}")
    if quedan:
        print(f"  ⚠ {quedan} siguen sin caber; el ensamblador debe excluirlos "
              "o el trainer los truncara.")


if __name__ == "__main__":
    main()
