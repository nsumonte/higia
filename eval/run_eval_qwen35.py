#!/usr/bin/env python3
"""
Runner Qwen3.5-9B — ALINEADO con el logit lens.

Por defecto usa EXACTAMENTE el mismo prompt crudo que logit_lens.py: lee
questions_mcq_qwen_formatted.json (campo `prompt`, con la plantilla
<|im_start|>...<think> ya incluida) y lo manda a vLLM PRE-TOKENIZADO con el
MISMO `tokenizer(prompt).input_ids` que usa logit_lens.py. Así la generación del
eval y el análisis mecanicista parten de la misma secuencia de tokens y son
comparables (sin chat template ni system prompt, sin enable_thinking de vLLM).

Modo legacy (chat template + system_es, como antes) disponible con
--use-chat-template + --questions <xlsx>.

Uso (alineado, recomendado):
    python run_eval_qwen35.py \
        --questions-json ./data/questions_mcq_qwen_formatted.json \
        --model-id Qwen/Qwen3.5-9B --model-name qwen_base \
        --output ./results/qwen_base.json --config ./configs/models.yaml
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
import yaml


# ---------------------------------------------------------------------------
# Carga de preguntas
# ---------------------------------------------------------------------------
def load_formatted(json_path: Path, limit=None) -> list[dict]:
    with open(json_path, encoding="utf-8") as f:
        entries = json.load(f)
    if limit:
        entries = entries[:limit]
    return entries


def reconstruct_question(stem: str, options: dict) -> str:
    """Reconstruye el enunciado visible (stem + alternativas) igual que
    format_body() en generate_questions.py, para que el juez vea el mismo texto."""
    lines = [str(stem).strip(), "", "Alternativas:"]
    for letter in sorted(options.keys()):
        lines.append(f"{letter}) {options[letter]}")
    return "\n".join(lines)


def qid_to_numero(qid: str) -> int:
    try:
        return int(str(qid).split("_")[-1])
    except Exception:
        return -1


def load_questions_xlsx(xlsx_path: Path, limit=None) -> list[dict]:
    import pandas as pd
    df = pd.read_excel(xlsx_path)
    df.columns = [str(c).strip() for c in df.columns]
    needed = {"numero", "pregunta", "respuesta_correcta"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"Columnas faltantes: {missing}")
    rows = [
        {"numero": int(r["numero"]), "pregunta": str(r["pregunta"]),
         "respuesta_correcta": str(r["respuesta_correcta"]).strip()}
        for _, r in df.iterrows()
    ]
    return rows[:limit] if limit else rows


# ---------------------------------------------------------------------------
# vLLM: generación desde token ids (robusto a versiones)
# ---------------------------------------------------------------------------
def generate_from_token_ids(llm, token_ids, sampling):
    """Pasa prompts ya tokenizados a vLLM. Intenta la forma moderna (lista de
    dicts) y cae a la API legacy si hace falta."""
    try:
        prompts = [{"prompt_token_ids": ids} for ids in token_ids]
        return llm.generate(prompts, sampling_params=sampling)
    except Exception:
        return llm.generate(prompt_token_ids=token_ids, sampling_params=sampling)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions-json", type=Path,
                    help="JSON formateado (mismo prompt crudo del logit lens)")
    ap.add_argument("--questions", type=Path,
                    help="Excel (solo modo legacy --use-chat-template)")
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--model-id", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--model-name", default="qwen_base")
    ap.add_argument("--tensor-parallel-size", type=int, default=4)
    ap.add_argument("--use-chat-template", action="store_true",
                    help="Modo legacy: chat template + system_es (NO comparable "
                         "con el logit lens)")
    ap.add_argument("--repeats", type=int, default=1,
                    help="Cuántas veces repetir la generación (carga el modelo 1 vez). "
                         "Cada repetición se guarda en <output>__runNN.json")
    ap.add_argument("--seed-base", type=int, default=None,
                    help="Seed base; la repetición i usa seed_base+i-1. Solo afecta "
                         "si temperature>0 (con greedy las corridas son idénticas).")
    ap.add_argument("--temperature", type=float, default=None,
                    help="Temperatura FIJA (override del YAML). Ignorada si se usa --temp-step.")
    ap.add_argument("--temp-start", type=float, default=None,
                    help="Barrido: temperatura de la primera repetición (run 1).")
    ap.add_argument("--temp-step", type=float, default=None,
                    help="Barrido: incremento de temperatura por repetición. "
                         "run i usa temp_start + (i-1)*temp_step. Ej: --temp-start 0 --temp-step 0.1")
    args = ap.parse_args()

    with open(args.config) as f:
        full_cfg = yaml.safe_load(f)
    prompts_cfg = full_cfg["prompt"]
    gen_cfg = full_cfg["generation"]

    aligned = not args.use_chat_template
    if aligned and not args.questions_json:
        raise SystemExit("Modo alineado requiere --questions-json")
    if args.use_chat_template and not args.questions:
        raise SystemExit("Modo legacy requiere --questions (xlsx)")

    from vllm import LLM, SamplingParams

    print(f"[vllm] Cargando {args.model_id} (tp={args.tensor_parallel_size})...")
    t0 = time.time()
    llm_kwargs = dict(
        model=args.model_id,
        tensor_parallel_size=args.tensor_parallel_size,
        dtype="bfloat16",
        trust_remote_code=True,
        gpu_memory_utilization=0.85,
        max_model_len=8192,
        enforce_eager=False,
    )
    try:
        llm = LLM(language_model_only=True, **llm_kwargs)
        print("[vllm] language_model_only=True")
    except TypeError:
        llm = LLM(**llm_kwargs)
    print(f"[vllm] Modelo cargado en {time.time() - t0:.1f}s")

    # ---- Precomputar entradas UNA sola vez (independiente de la repetición) ----
    if aligned:
        from transformers import AutoTokenizer
        entries = load_formatted(args.questions_json, args.limit)
        print(f"[load] {len(entries)} preguntas (JSON formateado, prompt crudo)")
        tok = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
        prompts = [e["prompt"] for e in entries]
        token_ids = [tok(p).input_ids for p in prompts]  # = logit_lens.py
        chat_tag = "raw_formatted (alineado con logit_lens)"

        def build_records(responses):
            return [
                {"numero": qid_to_numero(e.get("question_id", "")),
                 "question_id": e.get("question_id", ""),
                 "pregunta": reconstruct_question(e.get("stem", ""), e.get("options", {})),
                 "respuesta_correcta": str(e.get("correct_letter", "")).strip(),
                 "respuesta_modelo": resp.strip()}
                for e, resp in zip(entries, responses)
            ]
    else:
        questions = load_questions_xlsx(args.questions, args.limit)
        print(f"[load] {len(questions)} preguntas (xlsx, chat template)")
        user_template = (
            "Pregunta de medicina (formato EUNACOM, Chile):\n\n{q}\n\n"
            "Razona paso a paso si es necesario y al final indica la "
            "alternativa que escogerías (a, b, c, d o e).")
        system = prompts_cfg["system_es"].strip()
        chat_msgs = [
            [{"role": "system", "content": system},
             {"role": "user", "content": user_template.format(q=q["pregunta"].strip())}]
            for q in questions
        ]
        chat_tag = "auto + enable_thinking=False (legacy)"

        def build_records(responses):
            return [
                {"numero": q["numero"], "pregunta": q["pregunta"],
                 "respuesta_correcta": q["respuesta_correcta"],
                 "respuesta_modelo": resp.strip()}
                for q, resp in zip(questions, responses)
            ]

    sweep = args.temp_step is not None
    temp_start = args.temp_start if args.temp_start is not None else 0.0
    base_temp = args.temperature if args.temperature is not None else gen_cfg.get("temperature", 0.0)

    def temp_for(i: int) -> float:
        if sweep:
            return round(temp_start + (i - 1) * args.temp_step, 4)
        return base_temp

    def out_path_for(i: int) -> Path:
        if args.repeats <= 1:
            return args.output
        stem = args.output.stem
        suf = args.output.suffix or ".json"
        return args.output.with_name(f"{stem}__run{i:02d}{suf}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.repeats > 1:
        if sweep:
            temps = [temp_for(i) for i in range(1, args.repeats + 1)]
            print(f"[runs] {args.repeats} repeticiones | BARRIDO de temperatura: {temps}")
        else:
            print(f"[runs] {args.repeats} repeticiones | temperature fija={base_temp} "
                  f"| seed_base={args.seed_base}")
            if base_temp == 0:
                print("[runs] AVISO: temperature=0 (greedy) -> repeticiones IDÉNTICAS.")

    # ---- Bucle de repeticiones (modelo ya cargado) ----
    for i in range(1, args.repeats + 1):
        out_i = out_path_for(i)
        if out_i.exists() and out_i.stat().st_size > 0:
            print(f"[skip] {out_i} (ya existe)")
            continue

        temp_i = temp_for(i)
        sp_kwargs = dict(
            max_tokens=gen_cfg.get("max_new_tokens", 1024),
            temperature=temp_i,
            top_p=gen_cfg.get("top_p", 1.0),
            repetition_penalty=gen_cfg.get("repetition_penalty", 1.0),
        )
        seed_i = None
        if args.seed_base is not None:
            seed_i = args.seed_base + i - 1
            sp_kwargs["seed"] = seed_i
        sampling = SamplingParams(**sp_kwargs)

        t0 = time.time()
        if aligned:
            outputs = generate_from_token_ids(llm, token_ids, sampling)
        else:
            outputs = llm.chat(chat_msgs, sampling_params=sampling,
                               chat_template_kwargs={"enable_thinking": False})
        responses = [o.outputs[0].text for o in outputs]
        out_records = build_records(responses)
        elapsed = time.time() - t0
        print(f"[infer] run {i}/{args.repeats} temp={temp_i} en {elapsed:.1f}s "
              f"({elapsed/len(out_records):.2f}s/q) -> {out_i.name}")

        payload = {
            "model_name": args.model_name,
            "hf_id": args.model_id,
            "chat_template": chat_tag,
            "run": i,
            "seed": seed_i,
            "temperature": temp_i,
            "questions_file": str(args.questions_json or args.questions),
            "n_questions": len(out_records),
            "elapsed_seconds": round(elapsed, 2),
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "generation": gen_cfg,
            "notes": f"tp={args.tensor_parallel_size}, aligned={aligned}, run={i}",
            "results": out_records,
        }
        with open(out_i, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print(f"[save] {out_i}")

    del llm
    gc.collect()
    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())