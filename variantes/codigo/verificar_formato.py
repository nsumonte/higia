#!/usr/bin/env python3
"""
verificar_formato.py — comprueba el enmascarado y el formato ANTES de entrenar.
==============================================================================
Instancia el `Train_dataset` real del trainer parcial y verifica, sobre
registros reales del corpus, que:

  1. la frontera de labels calza EXACTO con el prompt de evaluación
     (`add_generation_prompt=True`), token a token;
  2. la región supervisada empieza donde debe y termina en `<|im_end|>`,
     o sea que el EOS está supervisado y el modelo aprende a parar;
  3. en formato native no queda ningún `## Thinking` / `## Final Response`
     residual, y el canal `</think>` aparece exactamente una vez;
  4. cuántos tokens se supervisan de verdad, y cuántos se truncan.

Uso:
  python3 tools/verificar_formato.py --formato native  --n 400
  python3 tools/verificar_formato.py --formato markdown --n 400   # comparación
"""
import argparse
import importlib.util
import json
import os
import sys
import types

TRAINER = os.path.expanduser("~/higia/shared/train/SFT_stage1_partial.py")


def cargar_dataset_class(ruta):
    """Importa Train_dataset sin ejecutar el main del trainer."""
    spec = importlib.util.spec_from_file_location("trainer_mod", ruta)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["trainer_mod"] = mod
    spec.loader.exec_module(mod)
    return mod.Train_dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trainer", default=TRAINER)
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--data_path", required=True)
    ap.add_argument("--formato", choices=["markdown", "native"], default="native")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--max_seq_len", type=int, default=2048)
    args = ap.parse_args()

    from jinja2 import Template
    from transformers import AutoTokenizer

    Train_dataset = cargar_dataset_class(args.trainer)
    tok = AutoTokenizer.from_pretrained(args.model_path,
                                       token=os.environ.get("HF_TOKEN"))

    cfg = types.SimpleNamespace(
        data_path=args.data_path, max_seq_len=args.max_seq_len, max_samples=args.n,
        prompt_style="auto", response_format=args.formato,
        system_prompt="Eres un asistente médico experto. "
                      "Responde de forma precisa y razonada.",
    )
    ds = Train_dataset(cfg, tok)

    tmpl = Template(tok.chat_template)
    kw = dict(bos_token=tok.bos_token, eos_token=tok.eos_token,
              system_message=cfg.system_prompt)

    n = min(args.n, len(ds.data))
    print(f"\n=== verificando {n} ejemplos · formato={args.formato} ===")

    malos_frontera = malos_eos = malos_marcadores = malos_think = 0
    truncados = 0
    sup, tot, con_cot = [], [], 0
    primer_sup = set()
    eos_id = tok.encode("<|im_end|>", add_special_tokens=False)[0]

    for i in range(n):
        da = ds.data[i]
        out = ds.get_prompt(da)
        ii, ll = out["input_ids"], out["labels"]
        if da.get("Razonamiento_Complejo"):
            con_cot += 1

        # 1. la frontera de labels == el prompt de evaluación, token a token
        q = tmpl.render(messages=[{"role": "user", "content": da["Pregunta"]}],
                        add_generation_prompt=True, **kw)
        qi = tok.encode(q, add_special_tokens=False)
        nq = sum(1 for x in ll if x == -100)
        if not (nq == len(qi) and ii[:nq] == qi):
            malos_frontera += 1
            if malos_frontera == 1:
                print(f"  ✗ ej {i}: frontera nq={nq} vs len(query)={len(qi)}, "
                      f"prefijo igual={ii[:nq] == qi}")

        # 2. el EOS está supervisado
        if not (ll[-1] == eos_id or (len(ll) > 1 and eos_id in ll[-2:])):
            malos_eos += 1

        # 3. formato de la región supervisada
        txt = tok.decode(ii[nq:])
        primer_sup.add(tok.decode(ii[nq:nq + 3]))
        if args.formato == "native":
            if "## Thinking" in txt or "## Final Response" in txt:
                malos_marcadores += 1
            if txt.count("</think>") != 1:
                malos_think += 1

        if len(ii) >= args.max_seq_len:
            truncados += 1
        tot.append(len(ii))
        sup.append(len(ii) - nq)

    tot.sort(); sup.sort()
    pct = lambda v, p: v[min(int(p * len(v)), len(v) - 1)]

    print(f"\n  con Razonamiento_Complejo : {con_cot}/{n} ({con_cot/n:.1%})")
    print(f"\n  1. frontera de labels == prompt de eval : "
          f"{'✓ OK en los ' + str(n) if not malos_frontera else '✗ ' + str(malos_frontera) + ' FALLAN'}")
    print(f"  2. EOS supervisado                     : "
          f"{'✓ OK en los ' + str(n) if not malos_eos else '✗ ' + str(malos_eos) + ' FALLAN'}")
    if args.formato == "native":
        print(f"  3. sin marcadores markdown residuales  : "
              f"{'✓ OK' if not malos_marcadores else '✗ ' + str(malos_marcadores) + ' con ## Thinking/## Final Response'}")
        print(f"     </think> exactamente una vez        : "
              f"{'✓ OK' if not malos_think else '✗ ' + str(malos_think) + ' FALLAN'}")
    print(f"\n  inicio de la region supervisada ({len(primer_sup)} variante(s)):")
    for s in sorted(primer_sup)[:6]:
        print(f"      {s!r}")

    print(f"\n  4. tokens  (max_seq_len={args.max_seq_len})")
    print(f"     secuencia   p50={pct(tot,.5):5d}  p90={pct(tot,.9):5d}  "
          f"p99={pct(tot,.99):5d}  max={tot[-1]:5d}")
    print(f"     SUPERVISADOS p50={pct(sup,.5):5d}  p90={pct(sup,.9):5d}  "
          f"p99={pct(sup,.99):5d}  max={sup[-1]:5d}")
    print(f"     truncados por max_seq_len : {truncados}/{n} ({truncados/n:.2%})")
    print(f"     media supervisada         : {sum(sup)/n:.1f} tokens/ejemplo")

    fallos = malos_frontera + malos_eos + malos_marcadores + malos_think
    print()
    if fallos:
        raise SystemExit(f"✗ {fallos} verificaciones fallaron — NO lanzar el entrenamiento")
    print("✓ todo en orden, se puede entrenar")

    # muestra completa de un ejemplo, para leerlo con ojos
    da = ds.data[0]
    out = ds.get_prompt(da)
    nq = sum(1 for x in out["labels"] if x == -100)
    print("\n--- ejemplo 0, region supervisada (primeros 300 chars) ---")
    print(repr(tok.decode(out["input_ids"][nq:])[:300]))
    print("--- ...y los ultimos 160 ---")
    print(repr(tok.decode(out["input_ids"][nq:])[-160:]))


if __name__ == "__main__":
    main()
