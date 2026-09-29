# Higia — árbol reorganizado

Reorganizado el 2026-08-04. Registro completo en `MIGRATION_LOG.md`; el razonamiento de las
asignaciones corpus↔modelo en `CORPUS_MAP.md`; el inventario previo en `INVENTORY.md`.

```
higia/
├── models/<slug>/        13 modelos: README.md + ckpt/data (symlinks) + train/ eval/ uq/ interp/
├── shared/train/         trainers, lanzadores canónicos y configs
├── shared/tools/         21 tools reutilizables
├── shared/uq/            pipeline higia-uq (código)
├── shared/data/          corpus canónicos + prompts de eval
├── docs/                 READMEs originales de cada proyecto
└── _unsorted/            lo inclasificable, con nota (ver su README.md)
```

## Convenciones

- **`ckpt` y `data` son symlinks.** Los pesos nunca se movieron: viven en
  `/data/higia_train/ckpts/<exp>/checkpoint-<época>-<paso>/tfmr`. Los symlinks a `/data` son
  absolutos; los internos al árbol son relativos, así que `~/higia/` se puede mover completo.
- **`train/wandb` es un symlink** a los directorios W&B, que se dejaron en su lugar original
  (`~/higia_qwen_v3/train_logs/`, `~/higia_top20/train_logs/`, `~/higia_legacy_src/logs/`).
- **Los `.sh` y configs en `models/*/train/` son copias de evidencia**, no ejecutables desde
  ahí: congelan los hiperparámetros del run. Para re-correr algo, usa `shared/train/`.
- Las **2 carpetas BASE** (`qwen35-9b_BASE`, `llama31-8b_BASE`) y `qwen15-moe_BASE` no tienen
  `train/`, `ckpt` ni `data`: esos modelos no se entrenaron.

## Trampas de nomenclatura ya resueltas (no las re-deduzcas)

1. **El nombre del archivo de corpus va corrido un número** respecto de la etiqueta:
   `merged_medical_datasets_v2.json` = corpus **v1** (176.483) ·
   `…_v3.json` = corpus **v2** (658.922) · `…_v4.json` = corpus **v4** (119.455) ✓.
   En `shared/data/` los nombres ya llevan el conteo real.
2. **No existe corpus v3.** El sufijo `-v3` en repos HF es la versión de la *configuración*.
3. **Los dos repos Qwen de abril estaban intercambiados** respecto de la documentación previa:
   `-medical-es` = corpus grande, `-dataset-v2` = corpus chico. Ver `CORPUS_MAP.md` §5 C1.
4. **Los tags UQ no siguen la etiqueta de corpus**: los artefactos con tag `qwen_v1` están en
   `models/qwen35-9b_v2_corpus-grande/` y los de `qwen_v2` en `…_v1_corpus-chico/`. Es
   consecuencia de (3); cada README lo advierte.
5. **`top25` / `nohead` son variantes de congelamiento, no de datos.** Los cinco runs sobre v4
   comparten el mismo corpus de 119.455.

## Proyectos originales

`~/higia_qwen_v3`, `~/higia-uq`, `~/higia_top20` y `~/higia_legacy_src` (antes `~/higia`)
quedaron como cascarones: conservan sus `.venv/` y sus `wandb/`, sin archivos sueltos.
**`~/eunacom_eval/` no se tocó** y sigue siendo la fuente de los resultados EUNACOM.
