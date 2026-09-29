# Higia — SFT Qwen3.5-9B (Fase 1)

SFT del modelo médico en español sobre **Qwen3.5-9B**, con las mejoras de **Fase 1**
y monitoreo por **Weights & Biases**. Alineado con el entorno Brev `brev-3o99re0ja`
(8× A100-80GB) y con tu `train_a100.sh` real.

## Estructura

```
higia_qwen_v3/
├── README.md
├── requirements.txt               # deps (torch cu124 y transformers van aparte)
├── setup_env.sh                   # entorno (1 vez): venv, torch cu124, transformers fuente, HF_HOME=/data
├── configs/
│   ├── accelerate_zero3.yaml      # accelerate: 8 GPUs + DeepSpeed
│   └── ds_zero3.json              # ZeRO-3, bf16, gradient_clipping=1.0
├── train/SFT_stage1_v3.py         # script parcheado (Fase 1)
├── scripts/run_qwen_sft.sh        # lanzador (accelerate + W&B) alineado a Brev
├── tools/fix_qwen_generation_config.py  # arregla el eos anti-bucle para eval
├── data/                          # tu .json de entrenamiento
└── (ckpts van a /data/higia_train/ckpts ; train_logs/ aquí)
```

## Orden de ejecución en Brev

```bash
# 1) carpeta NUEVA en el directorio principal
mkdir -p ~/higia_qwen_v3 && cd ~/higia_qwen_v3      # descomprime aquí el zip
export PROJECT_DIR=$HOME/higia_qwen_v3

# 2) entorno (una vez)
bash setup_env.sh
source .venv/bin/activate
echo $HF_HOME            # debe ser /data/hf_cache

# 3) credenciales (ROTA las que quedaron expuestas en el .sh viejo)
export HF_TOKEN=hf_xxxxx
export WANDB_API_KEY=xxxxx
export WANDB_PROJECT=higia-qwen

# 4) datos: coloca el dataset en data/ (el base Qwen baja solo a /data/hf_cache)

# 5) lanzar SIEMPRE con nohup (no tmux), se puede cerrar el SSH
nohup bash scripts/run_qwen_sft.sh > train_runA.log 2>&1 &
sleep 10 && head -20 train_runA.log
ps aux | grep SFT_stage1_v3 | grep -v grep | wc -l    # 1 = vivo
tail -f train_runA.log                                # Ctrl-C corta el tail, no el proceso
```

## Diferencias vs tu train_a100.sh real (lo que cambió y por qué)

| Tema | Tu .sh real | Ahora | Motivo |
|------|-------------|-------|--------|
| **LR** | 2e-5 constante, warmup 0 | **1e-5 + warmup 3% + cosine** | base fuerte: 2e-5 constante acelera over-memorization |
| **num_training_steps** | (no importaba: LR constante) | **corregido** (no dividir por world_size) | si no, el cosine caía a ~0 tras ~1/8 del run |
| **Truncado** | por la izquierda (cortaba la pregunta) | **por la derecha** | preservar el enunciado |
| **Curriculum** | mismo orden las 3 épocas | **rebarajado por época** | no terminar siempre en CREAR (CoT largo) |
| **Gradient clipping** | 1.0 (ya lo tenías vía DeepSpeed) | **1.0 (igual)** | sin cambio; corrijo mi afirmación previa |
| **Batch** | bsz 4 / accum 120 / seq 4096 = 3840 | **igual (4/120/4096)** | 16/30 daba OOM a 4096 |
| **transformers** | `pip install transformers` (estable) | **desde fuente** | estable da `KeyError qwen3_5` |
| **HF_HOME / ckpts** | en `~/higia` (disco `/`, 193G) | **`/data` (19T)** | `/` se llena (ya pasó al 94%) |
| **Tokens** | HF y W&B en texto plano | **por variable de entorno** | seguridad — ROTA los expuestos |

Monitoreo W&B idéntico: `train/loss`, `train/accuracy`, `train/lr`, `train/grad_norm`,
longitudes de secuencia, memoria y nivel de Bloom del curriculum.

## Avisos del entorno Brev (no repetir sustos)

- **No llenar `/`** (193G). Todo lo pesado (cache HF, checkpoints) a **`/data`** (19T).
  `df -h /` antes de lanzar; ckpts van a `/data/higia_train/ckpts`.
- **Siempre `source .venv/bin/activate`** (fuera del venv solo hay `python3`).
- **nohup, no tmux.**
- **Un solo proceso por GPU** — `ps aux | grep SFT_stage1_v3` antes de relanzar.
- **eval:** corre `tools/fix_qwen_generation_config.py <ckpt>/tfmr` para que
  `eos_token_id` incluya `<|im_end|>` (248046) y no reaparezca el bucle de qwen_v1.

## Nota sobre datos (RUN A vs RUN B)

Tu dataset en disco es `merged_medical_datasets_v2.json` (v2, 758K), que rindió PEOR
que v1 (176K). Para el RUN A, si tienes el corpus v1, apúntale con `DATA_PATH`; si solo
tienes v2, úsalo como baseline. El **RUN B** usará `data/higia_v3_filtered.json`
(Fase 2: filtrado MaybeKnown + recorte + mix 20/80 CoT + replay), aún pendiente.
