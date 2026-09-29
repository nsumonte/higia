# Higia — SFT parcial (solo el top 20% de capas)

Experimento: entrenar Qwen3.5-9B congelando el 80% inferior del decoder.

**Hipótesis.** El SFT completo sobre el v4 cambió accuracy (0.8714 → ~0.80) por
formato de generación confiable (terminación casi perfecta). El cumplimiento de
formato y la terminación son comportamiento de capas finales y de la
distribución de salida; el conocimiento médico y la geometría de razonamiento
viven más abajo. Si eso es cierto, entrenar solo el bloque superior debería
**conservar la terminación sin pagar los 7 puntos**.

Esta carpeta no toca `~/higia_qwen_v3`. Reutiliza su venv y genera su propio
trainer parcheado.

---

## Estructura

```
higia_top20/
├── tools/apply_partial_patch.py   inyecta el congelamiento en TU trainer real
├── tools/inspect_layers.py        qué capas toma 0.2 (solo lee el config)
├── tools/layer_map.py             mapa de capas híbridas y cortes candidatos
├── tools/verify_ckpt.py           ¿el checkpoint para solo y respeta formato?
├── scripts/run_qwen_top20.sh      lanzador + guards pre-flight + modo smoke
├── train/                         aquí aparece SFT_stage1_partial.py (generado)
└── configs/                       config de accelerate generada en runtime
```

El trainer parcheado **no viene incluido a propósito**: se genera desde tu
`~/higia_qwen_v3/train/SFT_stage1_v3.py` para no perder `prompt_style`,
`[FIX EOS]`, `max_grad_norm`, la detección MoE (`output_router_logits`) ni la
rama de guardado manual con safetensors para ZeRO-3.

---

## Orden de ejecución

### 1. Generar el trainer parcheado

```bash
cd ~/higia_top20
source ~/higia_qwen_v3/.venv/bin/activate

python tools/apply_partial_patch.py \
  --src  $HOME/higia_qwen_v3/train/SFT_stage1_v3.py \
  --dst  train/SFT_stage1_partial.py
```

El patcher verifica los 4 anclajes antes de escribir, compila el resultado y
aborta si el parche perdiera algo del original. Es idempotente.

### 2. Ver qué capas se van a entrenar

```bash
python tools/inspect_layers.py --model_path Qwen/Qwen3.5-9B --train_top_frac 0.2
python tools/layer_map.py     --model_path Qwen/Qwen3.5-9B
```

`inspect_layers` da el resumen; `layer_map` imprime el mapa capa por capa y
evalúa cortes candidatos. Ver la sección siguiente: en Qwen3.5 el corte del 20%
redondo **no** es la mejor opción.

Mira **`tie_word_embeddings`**: si sale `True`, el `lm_head` se omite
automáticamente (descongelarlo arrastraría los embeddings de entrada y el grafo
llegaría a la capa 0, anulando el ahorro y tocando justo la parte más sensible
al forgetting). En Qwen3.5-9B sale `False`, así que el head sí se entrena.

---

## La arquitectura de Qwen3.5-9B cambia el diseño

Tres cosas que salieron del config y que hay que tener en cuenta:

**Es multimodal.** `Qwen3_5ForConditionalGeneration`, con `vision_config` e
`image_token_id`. El decoder de texto son 32 capas en `text_config`, accesibles
como `model.language_model.layers` — no `model.layers`. La torre de visión queda
congelada, que es lo correcto para SFT de texto, pero infla el denominador
cuando se reporta "% de parámetros entrenables": conviene reportar sobre los
parámetros de texto.

**Es híbrida**: 24 capas de atención lineal + 8 de atención full. Esto importa
para la interpretación. El corte del 20% da 6 capas (26–31), que cae en medio
del bloque repetido de 4. Con `0.25` son 8 capas (24–31), un borde alineado con
el período y dos bloques completos: mucho más fácil de defender en el paper,
porque entonces entrenas *dos unidades arquitectónicas completas* en vez de una
fracción arbitraria. Cuesta 0.38 B de parámetros más.

Además, la literatura mecanicista que motiva el diseño (congelar atención reduce
el forgetting ~64%, la disrupción se concentra en capas bajas) está medida sobre
**atención softmax estándar**. En un modelo donde 24 de 32 capas son atención
lineal, ese resultado no transfiere de forma automática. Vale declararlo como
supuesto, no como respaldo.

**El `lm_head` domina el presupuesto.** Con vocab 248.320 × hidden 4096 son
**1,02 B parámetros**: el 47% de todo lo entrenable con `frac=0.2`. Eso convierte
el experimento en dos intervenciones a la vez —reajustar la distribución de
salida y reajustar las capas superiores— que es justo la confusión que el
experimento quería deshacer.

Por eso vale un arm con `TRAIN_LM_HEAD=0`:

```bash
TRAIN_LM_HEAD=0 EXPERIMENT_NAME=higia_qwen3.5_9b_v4_top25_nohead_1ep \
  TRAIN_TOP_FRAC=0.25 bash scripts/run_qwen_top20.sh
```

Es además la comparación que habla directamente de tu hallazgo del pivote
lingüístico (tokens EN 14,6% → 7,4% tras el SFT): si ese re-anclaje es un efecto
de la distribución de salida, debería desaparecer con el head congelado.

### 3. Smoke (obligatorio antes del run largo)

```bash
export DATA_PATH=$HOME/higia_qwen_v3/data/<tu_v4_filtrado>.json
SMOKE=1 bash scripts/run_qwen_top20.sh
```

El smoke corre ~960 muestras y **fuerza un guardado de checkpoint**, para
validar la ruta de save antes de quemar horas. Verifica en la salida:

- el bloque `[TOP-K PARTIAL SFT]` con `params entrenables ≈ 20%`
- `optimizer: N tensores entrenables`
- que el checkpoint se escriba sin excepción

Luego confirma que el modelo para solo:

```bash
python tools/verify_ckpt.py \
  --ckpt /data/higia_train/ckpts/higia_qwen3.5_9b_v4_top20_1ep_smoke/checkpoint-0-20/tfmr
```

### 4. Run completo

```bash
export DATA_PATH=$HOME/higia_qwen_v3/data/<tu_v4_filtrado>.json
nohup bash scripts/run_qwen_top20.sh > train_logs/top20_$(date +%F_%H%M).log 2>&1 &
tail -f train_logs/top20_*.log
```

---

## Defaults y por qué

| Variable | Default | Razón |
|---|---|---|
| `TRAIN_TOP_FRAC` | `0.2` | top 20% = 6 capas. **Considera `0.25`** (8 capas, borde alineado) |
| `TRAIN_LM_HEAD` | `1` | son 1,02 B params; vale un arm con `0` |
| `LR` | `3e-5` | ver la nota del confound abajo |
| `EPOCHS` | `1` | comparable al arm v4 de 1 época |
| `BSZ_PER_GPU` / `GRAD_ACCUM` | `4` / `120` | batch efectivo 3840, igual al v4 |
| `MAX_SEQ_LEN` | `2048` | **ajústalo al valor que usó tu run v4** |
| `ZERO_STAGE` | `3` | es la rama de guardado que ya tienes probada |
| `WANDB_MODE` | `offline` | como el resto del pipeline |

### El confound del learning rate

Con solo ~20% de parámetros entrenables, `LR=1e-5` mueve el modelo muy poco:
existe el riesgo de un resultado nulo trivial donde no degradas accuracy
*porque no aprendiste nada* — incluyendo no aprender la terminación, que es
justo lo que quieres conservar. Por eso el default es `3e-5`.

El costo es que ya no es una ablación estrictamente controlada contra el run v4
de 1 época: cambian dos cosas (capas congeladas **y** LR). Dos opciones según lo
que quieras defender en el paper:

- **Ablación estricta**: `LR=1e-5 bash scripts/run_qwen_top20.sh`, todo idéntico
  al v4 salvo el congelamiento.
- **Mejor variante parcial** (default `3e-5`), reportando el LR como parte del
  método y no como variable controlada.

Lo ideal son ambos arms. Si solo hay presupuesto para uno, corre `3e-5`: la
métrica de terminación desambigua el resultado nulo.

### ZeRO-2 como opción de velocidad

Con el 80% congelado los estados de Adam caen ~5×, así que ya no necesitas
particionar parámetros y te ahorras el all-gather en cada forward:

```bash
ZERO_STAGE=2 bash scripts/run_qwen_top20.sh
```

Cuidado: con stage 2 el guardado pasa por `model.save_pretrained(...)`, que es
la misma ruta que reventó con el MoE (`revert_weight_conversion`). Para Qwen
denso debería estar bien, pero **no está probada en este pipeline** — si la usas,
valida el checkpoint del smoke con `verify_ckpt.py` antes del run largo.

---

## Evaluación posterior

A diferencia del MoE, este modelo comparte tokenizer y plantilla con Qwen3.5,
así que **puedes reutilizar `questions_mcq_qwen_v3_formatted.json`** tal cual. No
hay que regenerar los prompts.

```bash
cd ~/higia-uq
bash eval_parallel.sh   # apuntando al ckpt de top20
```

Tabla a llenar:

| Modelo | acc (elicit) | finished | elic_vs_text | Semantic Entropy AUROC | verdict flip (err) |
|---|---|---|---|---|---|
| Qwen3.5-9B base | 0.8714 | mayoría sin terminar | | | |
| v4 full SFT 1ep | ~0.80 | ~perfecto | | | |
| **v4 top20 1ep** | ? | ? | ? | ? | ? |

Las dos celdas que deciden el experimento son **acc** y **finished**. Si sube la
accuracy y la terminación se mantiene, la hipótesis del trade-off queda separada
en sus dos componentes y es el resultado más limpio del paper.

Vale además correr el logit lens: si el verdict flip sigue separando errores
igual de bien entrenando solo el bloque superior, es evidencia extra de que la
cristalización del veredicto es tardía.

### Caveats honestos

- MedLAMA sugiere que las capas finales **sí** cargan conocimiento médico
  (quitar las últimas 3 capas degrada notablemente), así que no es imposible
  degradar accuracy también por arriba.
- El *overthinking* del CoT probablemente no se arregle: se genera en el proceso
  de razonamiento completo, no en la lectura final.
- La literatura mecanicista atribuye el forgetting sobre todo a reorganización de
  atención en capas **bajas** (congelar atención reduce forgetting ~64%), lo que
  apoya el diseño; pero esos resultados son de fine-tuning secuencial multitarea,
  no de SFT de dominio en un solo paso.

---

## Notas de infraestructura

- Los checkpoints van a `/data` (19 TB). `/` tiene 193 GB y se llena.
- `HF_HOME=/data/hf_cache`.
- El lanzador reutiliza el venv de `higia_qwen_v3` (transformers desde fuente; el
  estable falla con `KeyError qwen3_5`).
- `global_step` cuenta micro-batches, no pasos de optimizador (difieren por
  `GRAD_ACCUM`).
- Pendiente sin relación con esto: rotar el `HF_TOKEN` y el `WANDB_API_KEY` que
  quedaron en texto plano en el `train_a100.sh` original.
