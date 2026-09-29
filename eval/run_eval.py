#!/usr/bin/env python3
"""
EUNACOM Eval - corre un LLM sobre las preguntas y guarda las respuestas crudas.

Dos propósitos:
  - Modelos PROPIOS (tus llama_v*/qwen_v*/base): usa --chat-template formatted
    + --questions-json <questions_mcq_*_formatted.json>. Manda el prompt crudo
    del logit lens, PRE-TOKENIZADO con el mismo tokenizer -> comparable token a
    token con el análisis mecanicista.
  - Modelos EXTERNOS (Huatuo, BioMistral, OpenBio, etc.): usa sus plantillas
    propias (auto/huatuo/openbio/mistral/raw) con --questions <xlsx>, porque
    para ellos el prompt crudo no aplica.

Uso (propio, alineado):
    CUDA_VISIBLE_DEVICES=0 python run_eval.py \
        --model-name llama_v1 --hf-id nsumonte/higia-llama3.1-8b-medical-es \
        --chat-template formatted \
        --questions-json ./data/questions_mcq_llama_formatted.json \
        --output-dir ./results --tensor-parallel-size 1

Uso (externo):
    python run_eval.py --model-name huatuo_o1_7b \
        --hf-id FreedomIntelligence/HuatuoGPT-o1-7B --chat-template huatuo \
        --questions ./preguntas_eunacom.xlsx --output-dir ./results \
        --tensor-parallel-size 4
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


# ----------------------------------------------------------------------------
# Prompts para modelos EXTERNOS (chat templates)
# ----------------------------------------------------------------------------
def load_prompts_config(config_path: Path) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)["prompt"]


def build_messages(question: str, chat_template: str, prompts: dict):
    user_msg = (
        "Pregunta de medicina (formato EUNACOM, Chile):\n\n"
        f"{question.strip()}\n\n"
        "Razona paso a paso si es necesario y al final indica la "
        "alternativa que escogerías (a, b, c, d o e)."
    )
    if chat_template == "raw":
        return ("Below is a multiple-choice medical question in Spanish.\n\n"
                f"Question: {question.strip()}\n\nAnswer:")
    if chat_template == "huatuo":
        system = prompts["system_huatuo"]
    elif chat_template == "openbio":
        return _render_llama3_chat(prompts["system_openbio"].strip(), user_msg)
    elif chat_template == "mistral":
        return [{"role": "user",
                 "content": f"{prompts['system_es'].strip()}\n\n{user_msg}"}]
    else:  # auto
        system = prompts["system_es"]
    return [{"role": "system", "content": system.strip()},
            {"role": "user", "content": user_msg}]


def _render_llama3_chat(system: str, user: str) -> str:
    return ("<|begin_of_text|>"
            f"<|start_header_id|>system<|end_header_id|>\n\n{system}<|eot_id|>"
            f"<|start_header_id|>user<|end_header_id|>\n\n{user}<|eot_id|>"
            "<|start_header_id|>assistant<|end_header_id|>\n\n")


# ----------------------------------------------------------------------------
# Carga de datos
# ----------------------------------------------------------------------------
def load_questions_xlsx(xlsx_path: Path) -> list[dict]:
    import pandas as pd
    df = pd.read_excel(xlsx_path)
    df.columns = [str(c).strip() for c in df.columns]
    needed = {"numero", "pregunta", "respuesta_correcta"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"Columnas faltantes: {missing}. Encontradas: {list(df.columns)}")
    return [
        {"numero": int(r["numero"]), "pregunta": str(r["pregunta"]),
         "respuesta_correcta": str(r["respuesta_correcta"]).strip()}
        for _, r in df.iterrows()
    ]


def load_formatted(json_path: Path) -> list[dict]:
    with open(json_path, encoding="utf-8") as f:
        return json.load(f)


def reconstruct_question(stem: str, options: dict) -> str:
    lines = [str(stem).strip(), "", "Alternativas:"]
    for letter in sorted(options.keys()):
        lines.append(f"{letter}) {options[letter]}")
    return "\n".join(lines)


def qid_to_numero(qid: str) -> int:
    try:
        return int(str(qid).split("_")[-1])
    except Exception:
        return -1


def generate_from_token_ids(llm, token_ids, sampling):
    try:
        return llm.generate([{"prompt_token_ids": ids} for ids in token_ids],
                            sampling_params=sampling)
    except Exception:
        return llm.generate(prompt_token_ids=token_ids, sampling_params=sampling)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--hf-id", required=True)
    ap.add_argument("--chat-template", default="auto",
                    choices=["formatted", "auto", "huatuo", "openbio", "raw", "mistral"])
    ap.add_argument("--questions", type=Path, help="xlsx (modelos externos)")
    ap.add_argument("--questions-json", type=Path,
                    help="JSON formateado (modo formatted, alineado con logit_lens)")
    ap.add_argument("--output-dir", required=True, type=Path)
    ap.add_argument("--tensor-parallel-size", type=int, default=1)
    ap.add_argument("--config", type=Path,
                    default=Path(__file__).parent.parent / "configs" / "models.yaml")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--repeats", type=int, default=1,
                    help="Repeticiones de la generación (carga el modelo 1 vez). "
                         "Cada una se guarda en <output-dir>/<model-name>__runNN.json")
    ap.add_argument("--seed-base", type=int, default=None,
                    help="Seed base; run i usa seed_base+i-1 (solo afecta si temp>0).")
    ap.add_argument("--temperature", type=float, default=None,
                    help="Temperatura FIJA (override YAML). Ignorada si se usa --temp-step.")
    ap.add_argument("--temp-start", type=float, default=None,
                    help="Barrido: temperatura del run 1.")
    ap.add_argument("--temp-step", type=float, default=None,
                    help="Barrido: incremento por run. run i = temp_start + (i-1)*temp_step.")
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with open(args.config) as f:
        full_cfg = yaml.safe_load(f)
    gen_cfg = full_cfg["generation"]
    prompts_cfg = full_cfg["prompt"]

    from vllm import LLM, SamplingParams

    print(f"[vllm] Cargando {args.hf_id} (tp={args.tensor_parallel_size})...")
    t0 = time.time()
    llm = LLM(model=args.hf_id, tensor_parallel_size=args.tensor_parallel_size,
              dtype="bfloat16", trust_remote_code=True,
              gpu_memory_utilization=0.90, max_model_len=8192, enforce_eager=False)
    print(f"[vllm] Modelo cargado en {time.time() - t0:.1f}s")

    # ---- Precomputar entradas UNA vez ----
    if args.chat_template == "formatted":
        if not args.questions_json:
            raise SystemExit("--chat-template formatted requiere --questions-json")
        from transformers import AutoTokenizer
        entries = load_formatted(args.questions_json)
        if args.limit:
            entries = entries[:args.limit]
        print(f"[load] {len(entries)} preguntas (JSON formateado, prompt crudo)")
        tok = AutoTokenizer.from_pretrained(args.hf_id, trust_remote_code=True)
        token_ids = [tok(e["prompt"]).input_ids for e in entries]  # = logit_lens.py

        def gen_responses(sampling):
            outs = generate_from_token_ids(llm, token_ids, sampling)
            return [o.outputs[0].text for o in outs]

        def build_records(responses):
            return [
                {"numero": qid_to_numero(e.get("question_id", "")),
                 "question_id": e.get("question_id", ""),
                 "pregunta": reconstruct_question(e.get("stem", ""), e.get("options", {})),
                 "respuesta_correcta": str(e.get("correct_letter", "")).strip(),
                 "respuesta_modelo": resp.strip()}
                for e, resp in zip(entries, responses)
            ]
        n_q = len(entries)
    else:
        if not args.questions:
            raise SystemExit(f"--chat-template {args.chat_template} requiere --questions (xlsx)")
        questions = load_questions_xlsx(args.questions)
        if args.limit:
            questions = questions[:args.limit]
        print(f"[load] {len(questions)} preguntas (xlsx, template={args.chat_template})")
        prompts_to_send = [build_messages(q["pregunta"], args.chat_template, prompts_cfg)
                           for q in questions]

        def gen_responses(sampling):
            if args.chat_template in ("raw", "openbio"):
                outs = llm.generate(prompts_to_send, sampling_params=sampling)
            else:
                outs = llm.chat(prompts_to_send, sampling_params=sampling)
            return [o.outputs[0].text for o in outs]

        def build_records(responses):
            return [
                {"numero": q["numero"], "pregunta": q["pregunta"],
                 "respuesta_correcta": q["respuesta_correcta"],
                 "respuesta_modelo": resp.strip()}
                for q, resp in zip(questions, responses)
            ]
        n_q = len(questions)

    # ---- Temperatura por run (barrido o fija) ----
    sweep = args.temp_step is not None
    temp_start = args.temp_start if args.temp_start is not None else 0.0
    base_temp = args.temperature if args.temperature is not None else gen_cfg.get("temperature", 0.0)

    def temp_for(i):
        return round(temp_start + (i - 1) * args.temp_step, 4) if sweep else base_temp

    def out_path_for(i):
        if args.repeats <= 1:
            return args.output_dir / f"{args.model_name}.json"
        return args.output_dir / f"{args.model_name}__run{i:02d}.json"

    if args.repeats > 1 and sweep:
        print(f"[runs] {args.repeats} reps | BARRIDO temp: {[temp_for(i) for i in range(1, args.repeats+1)]}")

    # ---- Bucle de repeticiones (modelo ya cargado) ----
    for i in range(1, args.repeats + 1):
        out_i = out_path_for(i)
        if out_i.exists() and out_i.stat().st_size > 0:
            print(f"[skip] {out_i.name} (ya existe)")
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
        responses = gen_responses(sampling)
        out_records = build_records(responses)
        elapsed = time.time() - t0
        print(f"[infer] run {i}/{args.repeats} temp={temp_i} en {elapsed:.1f}s "
              f"({elapsed/n_q:.2f}s/q) -> {out_i.name}")

        out_payload = {
            "model_name": args.model_name,
            "hf_id": args.hf_id,
            "chat_template": args.chat_template,
            "run": i,
            "seed": seed_i,
            "temperature": temp_i,
            "questions_file": str(args.questions_json or args.questions),
            "n_questions": len(out_records),
            "elapsed_seconds": round(elapsed, 2),
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "generation": gen_cfg,
            "results": out_records,
        }
        with open(out_i, "w", encoding="utf-8") as f:
            json.dump(out_payload, f, ensure_ascii=False, indent=2)
        print(f"[save] {out_i}")

    del llm
    gc.collect()
    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())