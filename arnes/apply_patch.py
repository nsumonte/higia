#!/usr/bin/env python3
"""
apply_patch.py — parchea logit_lens_v2.py para:
  (1) capturar seq_logprobs por token (capa final) -> avg-logprob y G-NLL del paper.
  (2) añadir --light : en las pasadas de muestreo (semillas) se salta el logit lens
      pesado y guarda un pkl mínimo (gen_tokens_str, gen_ids, sections, seq_logprobs).
      Solo necesario para Semantic Entropy -> 10× más rápido en las semillas.

Es idempotente: si ya está parcheado, no hace nada. Crea un .bak la primera vez.

Uso:
  python apply_patch.py logit_lens_v2.py
"""
import shutil
import sys
from pathlib import Path

MARK = "# [PATCH:uq]"

# ---- Edit A: bloque de generación + seq_logprobs --------------------------------
A_OLD = '''        with torch.no_grad():
            if args.temperature and args.temperature > 0.0:
                gen_out = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=True,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    top_k=0,                       # desactiva top-k de GENERACIÓN
                    pad_token_id=tokenizer.eos_token_id,
                )
            else:
                gen_out = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )

        full_ids = gen_out
        gen_ids = full_ids[0, prompt_len:].cpu().numpy().tolist()
        gen_len = len(gen_ids)'''

A_NEW = '''        with torch.no_grad():  ''' + MARK + '''
            _gen_common = dict(
                max_new_tokens=args.max_new_tokens,
                pad_token_id=tokenizer.eos_token_id,
                return_dict_in_generate=True,
                output_scores=True,
            )
            if args.temperature and args.temperature > 0.0:
                gen_out = model.generate(
                    **inputs, do_sample=True,
                    temperature=args.temperature, top_p=args.top_p, top_k=0,
                    **_gen_common,
                )
            else:
                gen_out = model.generate(**inputs, do_sample=False, **_gen_common)

        full_ids = gen_out.sequences
        gen_ids = full_ids[0, prompt_len:].cpu().numpy().tolist()
        gen_len = len(gen_ids)

        # logprob por token en la capa final -> avg-logprob y G-NLL
        seq_logprobs = None
        if getattr(gen_out, "scores", None) is not None and gen_len > 0:
            _lp = []
            for _step, _tid in enumerate(gen_ids[:len(gen_out.scores)]):
                _logp = torch.log_softmax(gen_out.scores[_step][0].float(), dim=-1)
                _lp.append(float(_logp[_tid]))
            seq_logprobs = np.asarray(_lp, dtype=np.float32)'''

# ---- Edit B: short-circuit --light antes del logit lens pesado ------------------
B_ANCHOR = '''        result = compute_logit_lens_per_position(
            model=model,'''

B_NEW = '''        if getattr(args, "light", False):  ''' + MARK + '''
            sections, section_meta = detect_sections(gen_ids, tokenizer)
            per_question = {
                "qid": qid, "prompt": prompt,
                "correct_letter": q.get("correct_letter", ""),
                "gen_tokens_str": gen_tokens_str, "gen_ids": gen_ids,
                "sections": sections, "section_meta": section_meta,
                "seq_logprobs": seq_logprobs,
                "temperature": args.temperature, "top_p": args.top_p, "seed": args.seed,
                "version": "v3.2_light",
            }
            with gzip.open(out_dir / f"{qid}_gen.pkl.gz", "wb") as f:
                pickle.dump(per_question, f, protocol=4)
            continue

''' + B_ANCHOR

# ---- Edit C: añadir seq_logprobs al pkl completo (pasada greedy) ----------------
C_OLD = '''            "temperature": args.temperature,
            "top_p": args.top_p,
            "seed": args.seed,
        }'''
C_NEW = '''            "seq_logprobs": seq_logprobs,  ''' + MARK + '''
            "temperature": args.temperature,
            "top_p": args.top_p,
            "seed": args.seed,
        }'''

# ---- Edit D: argparse --light ---------------------------------------------------
D_ANCHOR = '    parser.add_argument("--skip_langid", action="store_true")'
D_NEW = (D_ANCHOR +
         '\n    parser.add_argument("--light", action="store_true",  ' + MARK +
         '\n                        help="Solo generación + parse (sin logit lens). Para semillas/SE.")')


def main():
    if len(sys.argv) != 2:
        sys.exit("uso: python apply_patch.py logit_lens_v2.py")
    path = Path(sys.argv[1])
    src = path.read_text(encoding="utf-8")

    if MARK in src:
        print("Ya parcheado (encontrado marcador). Nada que hacer.")
        return

    for name, old in [("A", A_OLD), ("B", B_ANCHOR), ("C", C_OLD), ("D", D_ANCHOR)]:
        if old not in src:
            sys.exit(f"ERROR: no encontré el ancla del edit {name}. "
                     f"¿El archivo difiere de la versión esperada? Abortando sin tocar nada.")

    shutil.copy2(path, path.with_suffix(path.suffix + ".bak"))
    src = src.replace(A_OLD, A_NEW)
    src = src.replace(C_OLD, C_NEW)        # antes que B (B reintroduce 'seed': sin el triple patrón)
    src = src.replace(B_ANCHOR, B_NEW)
    src = src.replace(D_ANCHOR, D_NEW)
    path.write_text(src, encoding="utf-8")
    print(f"OK: parcheado {path}  (backup en {path.name}.bak)")
    print("  + seq_logprobs en pkl greedy   + flag --light para semillas")


if __name__ == "__main__":
    main()
