# Higia · UQ + Logit Lens + Probing

Una sola generación por modelo alimenta los tres análisis; una fase de elicitación
decide la letra elegida (no un regex). La pasada **greedy** es canónica (determinista,
para logit lens + probing); cada **semilla** usa su propia baraja de opciones (Semantic
Entropy + accuracy sin sesgo de posición, como el paper).

## Estructura

```
higia-uq/
├── README.md
├── requirements.txt
├── setup.sh                 # venv + deps + login HF + parche
├── run_all.sh               # orquestador: genera + elicita + sube a HF + borra
├── scripts/
│   ├── logit_lens.py             # módulo base (lo importa el probe)
│   ├── logit_lens_v2.py          # generador (YA parcheado: seq_logprobs + --light)
│   ├── probe_layerwise.py        # sondas (logit lens)
│   ├── make_shuffled_variants.py # una baraja por semilla (canónica)
│   ├── extract_predictions.py    # elicitación de la letra (forward-only)
│   ├── compute_uq.py             # UQ/calibración (alineado al paper)
│   └── run_probe.sh              # corre las sondas (lee greedy + predictions_greedy.json)
├── tools/
│   └── apply_patch.py            # reaplica el parche si hace falta (idempotente)
└── data/
    ├── questions_mcq_llama_formatted.json   (tú)
    ├── questions_mcq_qwen_formatted.json    (tú)
    ├── targets_trilingual.json              (tú)
    └── variants/                            (se genera solo)
```

## Pasos (8× A100, correr desde la raíz)

```bash
export HF_TOKEN=hf_xxxxxxxx
bash setup.sh                       # CUDA distinto: TORCH_CUDA=cu118 bash setup.sh
source .venv/bin/activate
huggingface-cli repo create higia-uq-pkls --repo-type dataset

# prueba de humo
N_QUESTIONS=8 SEEDS=2 ONLY=qwen_v1 HF_DATASET_REPO=tu_usuario/higia-uq-pkls bash run_all.sh

# completo (dejar trabajando)
tmux new -s higia ; source .venv/bin/activate
HF_DATASET_REPO=tu_usuario/higia-uq-pkls bash run_all.sh | tee run.log

# análisis
bash scripts/run_probe.sh                                   # sondas + figuras
python scripts/compute_uq.py --model_dir results_gen/qwen_v1 --out uq_out/qwen_v1.csv
```

## Flujo por modelo (run_all.sh)
A) greedy canónico → `_gen.pkl.gz` completo (logit lens + langID + `seq_logprobs`).
B) K semillas con baraja propia (`--light`, rápido) → Semantic Entropy.
C) elicitación forward-only (1 carga por GPU) → `elicited_shard*.jsonl` + `predictions_greedy.json`.
D) sube `results_gen/<MODELO>` a HF y borra local + caché.

## Perillas
`SEEDS=10` (paper) · `MAX_NEW=1024` (sube a 2048 si Qwen trunca) · `ONLY=<model>` ·
`DO_UPLOAD=0` / `DO_PURGE=0` · `compute_uq.py --group_by specialty` si agregas ese campo.

## Robustez
- Letra elegida = elicitación del modelo (inmune a prosa/hedging/"descarto a, b…"); `agree_text` audita vs parser de texto.
- No parseables se excluyen (no cuentan como error).
- Semantic Entropy sobre la **opción canónica** (deshace la baraja con `perm`).
- Logprobs restringidos a `final_response` (excluye `## Thinking`).
- Métricas como el repo del paper (AUROC `roc_auc_score(1-acc, unc)`; conf `1-normalize(unc)`).
