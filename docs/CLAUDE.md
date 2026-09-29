# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this workspace is

`/home/nvidia` is not a git repo — it is the working home of an 8×A100 training box holding five
sibling project directories for **Higia**, a Spanish-language medical LLM (SFT of Qwen3.5-9B /
Llama-3.1-8B / Salamandra-7B / Qwen-MoE, plus evaluation and mechanistic-interpretability work
aimed at a paper).

The root `readme.md` is stale NVIDIA LaunchPad boilerplate (it describes 2× L40S). The actual box:

| | |
|---|---|
| GPUs | 8× A100-SXM4-80GB |
| `/` | 193 GB, already ~45% full — **fills up, do not put weights or caches here** |
| `/data` | 19 TB — HF cache, checkpoints, NLL scores |
| `HF_HOME` | `/data/hf_cache` |
| checkpoints | `/data/higia_train/ckpts/<EXPERIMENT_NAME>/checkpoint-<epoch>-<global_step>/` |

Docs, comments and log messages are written in Spanish; keep that when editing.

## Non-negotiable environment rules

These are repeated across every project README because each has already caused an incident:

- **Everything heavy goes to `/data`.** Check `df -h /` before launching. A 9B checkpoint is ~18 GB.
- **Always `source .venv/bin/activate`.** Outside a venv there is only bare `python3` with no torch.
  Each project has its own venv (see table below); `higia_top20` deliberately reuses
  `~/higia_qwen_v3/.venv`.
- **`transformers` must be installed from source** for the Qwen3.5 projects — the stable release
  raises `KeyError: qwen3_5`. `setup_env.sh` does this; don't "fix" it by pinning a release.
- **Launch long runs with `nohup`, not tmux**, so the SSH session can be closed:
  `nohup bash scripts/run_qwen_sft.sh > train_runA.log 2>&1 &`
- **One process per GPU.** Check `ps aux | grep SFT_stage1 | grep -v grep` before relaunching.
- **Secrets by env var only**: `HF_TOKEN`, `WANDB_API_KEY`. Note that the legacy
  `higia/train_a100.sh` and `higia/scripts/train_qwen3.5.sh` still contain a hardcoded HF token in
  plaintext — it is flagged for rotation in the READMEs; never copy that pattern forward.

## Project map

Data flows left to right: a dataset is filtered → SFT'd → the checkpoint is pushed to the HF Hub
under `nsumonte/...` → downstream evaluation and interpretability read the **HF repo**, not the
local checkpoint.

| dir | role | venv | torch / transformers |
|---|---|---|---|
| `higia_qwen_v3/` | **canonical trainer** — full SFT of Qwen3.5-9B, plus MoE and Salamandra arms; NLL-based data filtering | own | 2.6.0+cu124 / 5.14.0.dev0 |
| `higia_top20/` | ablation: SFT of only the top 20–25% of decoder layers; generates its trainer by patching the canonical one | reuses `higia_qwen_v3` | — |
| `higia-uq/` | generation + elicitation + uncertainty quantification, logit lens, layerwise probing; also the everyday accuracy harness (`tools/eval_parallel.sh`) | own | 2.6.0+cu124 / 5.13.0.dev0 |
| `eunacom_eval/` | vLLM comparison of Higia checkpoints against open-source medical models on the Chilean EUNACOM exam; LLM-judge scoring | own | 2.11.0+cu130 / 5.8.0.dev0 |
| `higia/` | **legacy** first-generation project (`SFT_stage1_v3.py`, 578 lines, LR 2e-5 constant, no `prompt_style`). Superseded by `higia_qwen_v3/train/SFT_stage1_v3.py` (745 lines). Read for history; don't extend. |

## Training

### Run the canonical SFT

```bash
cd ~/higia_qwen_v3 && source .venv/bin/activate
export HF_TOKEN=hf_xxx WANDB_API_KEY=xxx
nohup bash scripts/run_qwen_sft.sh > train_runA.log 2>&1 &
sleep 10 && head -20 train_runA.log
tail -f train_runA.log          # Ctrl-C stops the tail, not the run
```

Every launcher is env-var driven (`${VAR:-default}`), so override rather than edit:

```bash
DATA_PATH=$HOME/higia_qwen_v3/data/merged_medical_datasets_v4.json \
EXPERIMENT_NAME=higia_qwen3.5_9b_v4_1ep EPOCHS=1 LR=1e-5 \
  bash scripts/run_qwen_sft.sh
```

Other arms: `scripts/run_moe_sft.sh` (Qwen1.5-MoE-A2.7B, `PROMPT_STYLE=chatml`, `ZERO_STAGE=2`,
bsz 8 × accum 60) and `scripts/run_salamandra_sft.sh` (BSC-LT/salamandra-7b).

Resume after a crash by adding `--resume_from <ckpt_dir>` to the `accelerate launch` call.

### Partial (top-k layers) SFT

The patched trainer is **generated, never hand-edited** — regenerate it if the canonical trainer
changes, or `prompt_style` / `[FIX EOS]` / the MoE branch / the manual-save branch get silently lost:

```bash
cd ~/higia_top20 && source ~/higia_qwen_v3/.venv/bin/activate
python tools/apply_partial_patch.py \
  --src $HOME/higia_qwen_v3/train/SFT_stage1_v3.py \
  --dst train/SFT_stage1_partial.py     # idempotent; verifies 4 anchors, compiles, aborts on loss

python tools/inspect_layers.py --model_path Qwen/Qwen3.5-9B --train_top_frac 0.2
python tools/layer_map.py     --model_path Qwen/Qwen3.5-9B

export DATA_PATH=$HOME/higia_qwen_v3/data/merged_medical_datasets_v4.json
SMOKE=1 bash scripts/run_qwen_top20.sh                    # ~960 samples, forces a checkpoint save
nohup bash scripts/run_qwen_top20.sh > train_logs/top20_$(date +%F_%H%M).log 2>&1 &
```

Verify the result before spending hours on eval:

```bash
python tools/verify_ckpt.py --ckpt <ckpt>/tfmr            # does it stop? does it respect format?
python tools/compare_to_base.py --base Qwen/Qwen3.5-9B --ckpt <ckpt>/tfmr
#   frozen layers must diff == 0 exactly; the table's boundary must match what freeze_bottom printed
```

`run_qwen_top20.sh` deliberately **ignores an inherited `PROJECT_DIR`** (it derives the root from
`BASH_SOURCE`) because coming from `higia_qwen_v3` used to make it load the wrong trainer. Use
`HIGIA_TOP20_DIR` to relocate.

### Data filtering (NLL / "MaybeKnown" analogue)

```bash
cd ~/higia_qwen_v3 && nohup bash run_nll.sh > run_nll.log 2>&1 &   # 8 shards, one per GPU
python filter_by_nll.py --data_path data/<corpus>.json --nll_dir /data/nll_scores \
  --metric nll_final_only --drop_top_frac 0.1 --report_only
```

`score_nll_qwen.py` re-implements the trainer's exact jinja render and label masking, so a change
to `Train_dataset.get_prompt` / `get_response` must be mirrored there or the scores stop matching
the SFT loss.

## Evaluation

### Accuracy on the MCQ set (the fast inner loop)

```bash
cd ~/higia-uq && source .venv/bin/activate && export HF_TOKEN=hf_xxx
bash tools/eval_parallel.sh <name> <hf_repo> data/questions_mcq_qwen_v3_formatted.json 8
```

One full model per GPU, each on its own `--shard i/8`; shards merge into `eval_out/<name>.jsonl`
and it prints accuracy (elicit), accuracy (text), elicit/text agreement and the unfinished count.

**The prompt file must match how the model was trained.** That is why `data/` holds one variant per
training configuration (`questions_mcq_{llama,qwen,qwen_v3,qwen_nothink,salamandra_v3,moe_v4,qwen_v3_esEN}_formatted.json`).
Regenerate with `tools/make_eval_prompts.py --in <mcq> --out <formatted> --style qwen --model <repo>`
(`LANG_INSTRUCTION="Responde en español."` optionally appends a language instruction). Models that
share Qwen3.5's tokenizer and template — including the `top20` arms — can reuse the existing file.

### UQ + logit lens + probing

```bash
cd ~/higia-uq && source .venv/bin/activate && export HF_TOKEN=hf_xxx
N_QUESTIONS=8 SEEDS=2 ONLY=qwen_v1 HF_DATASET_REPO=<user>/higia-uq-pkls bash run_all.sh   # smoke
nohup env HF_DATASET_REPO=<user>/higia-uq-pkls bash run_all.sh > run.log 2>&1 &           # full
bash scripts/run_probe.sh                                        # probes + figures, 1 model/GPU
python scripts/compute_uq.py --model_dir results_gen/qwen_v1 --out uq_out/qwen_v1.csv
```

Knobs: `SEEDS=10` (paper), `MAX_NEW=1024`, `ONLY=<model>`, `DO_UPLOAD=0`, `DO_PURGE=0`,
`N_GPUS`. Note `run_all.sh` **uploads to the HF dataset repo and then deletes the local results and
the model cache** unless you pass `DO_PURGE=0` — the 19 TB disk still can't hold every pkl.

### EUNACOM competition

```bash
cd ~/eunacom_eval
bash scripts/setup_brev.sh                                       # once
bash scripts/smoke_test.sh ~/eunacom_eval/preguntas_eunacom.xlsx # 3 questions, 1 GPU, <2 min
bash scripts/run_all_sequential.sh <xlsx>                        # 1 model on 8 GPUs at a time
bash scripts/run_all_parallel.sh   <xlsx>                        # 8 models, 1 GPU each
bash scripts/run_higia.sh          <xlsx> [--keep-cache]         # our own 4 variants
export OPENROUTER_API_KEY=sk-or-v1-... && python3 scripts/evaluate_with_openrouter.py [--no-judge]
```

Both orchestrators **skip models whose `results/<name>.json` already exists** — delete the JSON to
re-run one. Enable/disable models in `configs/models.yaml` with `enabled:`.

## Architecture notes

### The trainer is a hand-rolled loop, not `transformers.Trainer`

`higia_qwen_v3/train/SFT_stage1_v3.py` drives `accelerate` + DeepSpeed ZeRO-3 directly. Things that
are easy to break:

- **Bloom-taxonomy curriculum.** `BLOOM_ORDER` (RECORDAR → CREAR) buckets examples by
  `taxonomia_bloom`; `curriculum_order()` shuffles within buckets and is **re-run per epoch** with a
  different seed via `build_epoch_dataloader(epoch)`, so runs don't always end on long-CoT CREAR
  examples. W&B logs `curriculum/bloom_level` and `bloom_name`.
- **`--prompt_style {auto,chatml,llama3,salamandra}`** selects the chat template. `auto` **raises**
  if the tokenizer has none — deliberate, to avoid a silent fallback; `salamandra` asserts
  `<|im_start|>`/`<|im_end|>` are single tokens. The template is rendered with jinja directly (not
  `apply_chat_template`) so `<think>` is never re-injected.
- **Label masking and truncation.** Prompt tokens get `-100`; when a sample exceeds `max_seq_len`
  the **answer tail** is kept and the question is preserved (the legacy trainer truncated from the
  left and cut the question).
- **`[FIX EOS]`** patches `generation_config.eos_token_id` in every saved checkpoint so evaluation
  doesn't loop. For a checkpoint that predates this, run
  `python tools/fix_qwen_generation_config.py <ckpt>/tfmr`.
- **MoE detection**: `output_router_logits=True` is set only when the config exposes `num_experts`.
- **Saving under ZeRO-3** goes through a manual `safetensors.save_file` branch, because
  `save_pretrained` blew up on the MoE (`revert_weight_conversion`). Output layout is
  `checkpoint-<epoch>-<global_step>/{tfmr/,training_state.pt}`, rotated to `--max_ckpts`.
  ZeRO-2 uses the untested `save_pretrained` path — validate a smoke checkpoint first.
- **`global_step` counts micro-batches, not optimizer steps** — they differ by `GRAD_ACCUM`.

### Launchers generate their accelerate config at runtime

`configs/_accelerate_runtime.yaml` and `configs/_accelerate_moe.yaml` are **generated** by the
launchers and overwritten on every run; editing them has no effect. The DeepSpeed block is inlined
rather than referenced via `deepspeed_config_file` because that combination raises
`ValueError: When using deepspeed_config_file, the following ... will be ignored`. It is generated
per-run so `GRAD_ACCUM` / `GRAD_CLIP` / `ZERO_STAGE` / `num_processes` can never drift out of sync
with the CLI flags. `accelerate_zero3.yaml` and `ds_zero3.json` are checked-in references only.

### Training-data contract

A dataset is a single JSON **list** of objects:

```
Pregunta               required   the prompt (user turn)
Respuesta              required   the answer; rows missing either key are dropped
Razonamiento_Complejo  optional   if present, the target becomes
                                  "## Thinking\n\n{cot}\n\n## Final Response\n\n{answer}"
taxonomia_bloom        optional   RECORDAR|COMPRENDER|APLICAR|ANALIZAR|EVALUAR|CREAR
Archivo_fuente         optional   provenance
```

Corpus lineage matters and is not obvious from filenames: **v1 (176K) beat v2 (758K)** — more data
was worse. v4 (`merged_medical_datasets_v4.json`, in both `higia_qwen_v3/data/` and `higia-uq/data/`)
is the filtered corpus current experiments train on. `~/merged_medical_datasets_v3.json` (322 MB) sits
loose in the home directory.

### Evaluation decides the answer by elicitation, not regex

Across `higia-uq` and `eunacom_eval`, the model's chosen letter comes from a forward-only
**elicitation** pass (append `--elicit_suffix "\n\nRespuesta: ("` and read the letter logits), which
is immune to hedging prose like "descarto a, b…". A text/regex parser runs alongside purely as an
audit signal (`pred_text`, `elic_vs_text` / `agree_text`). Unparseable answers are excluded rather
than counted as errors, and `finished` records whether the model emitted EOS. `run_all.sh` keeps a
canonical **greedy** pass (deterministic → logit lens + probing) separate from **K seeded passes,
each with its own option shuffle** (semantic entropy + position-bias-free accuracy); semantic
entropy is computed on the canonical option after undoing the shuffle via `perm`, and logprobs are
restricted to `final_response`, excluding `## Thinking`.

In `eunacom_eval` there are two inference scripts: `run_eval.py` (Llama and external models) and
`run_eval_qwen35.py` (Qwen3.5 — needs `language_model_only=True`, `enable_thinking=False`, vLLM
≥0.11 / nightly). `tensor_parallel_size` must divide the head count: Qwen2.5-7B has 28 heads, so
`tp=8` fails and `models.yaml` pins `tp=4`.

## Conventions worth matching

- **Bash launchers are guard-heavy.** A `fail()` helper aborts *before* taking the 8 GPUs: trainer
  exists, patch anchors present (`--train_top_frac`, `use_reentrant`, `if p.requires_grad`,
  `prompt_style`), `DATA_PATH` set and existing, GPU count == 8, `/data` has ≥60 GB. Keep adding
  checks there rather than discovering failures 20 minutes in.
- **Two sharding idioms**, both `CUDA_VISIBLE_DEVICES=$g` + one process per GPU: `--shard i/N`
  (`eval_accuracy.py`, `score_nll_qwen.py`) and explicit `--start_idx/--end_idx --shard_id`
  (`logit_lens_v2.py`); collect PIDs into an array and `wait` on them.
- **Patchers are idempotent, anchor-verified, and compile their output** before writing
  (`higia_top20/tools/apply_partial_patch.py`, `higia-uq/tools/apply_patch.py`). Generated trainers
  are artifacts — regenerate, don't edit.
- `WANDB_MODE=offline` for the interpretability/ablation pipeline, `online` for the main SFT run;
  project `higia-qwen`, W&B dir under each project's `train_logs/`.
- Logs stay in the project dir (small); weights and caches go to `/data`.
