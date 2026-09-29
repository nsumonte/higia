# Formato del prompt de razonamiento y run de 3 épocas del top25

Continuación de `BITACORA.md`. Aquí queda documentado el cambio del formato de
razonamiento de markdown al canal nativo `<think>` de Qwen, dos bugs que se
encontraron por el camino, y el run de 3 épocas del top25.

---

## 1. El problema

El top25 de 1 época no paraba de generar: repetía `## Final Response` /
`## Thinking` hasta agotar `max_new`. En `BITACORA.md` se resolvió por el lado
de la evaluación (criterio de parada + parser que devuelve `None` cuando no hay
bloque final). Eso arregla la **medición**, no el modelo.

La causa está en el formato con que se entrenó. El target era:

```
<|im_start|>assistant
<think>

</think>

## Thinking

{razonamiento}

## Final Response

{respuesta}<|im_end|>
```

Es decir: el canal de razonamiento **nativo** de Qwen queda **vacío**, se cierra
de inmediato, y el razonamiento se reinventa como secciones markdown dentro del
content. Son dos estructuras de razonamiento superpuestas, y la de markdown no
tiene ningún prior en el modelo base.

En SFT parcial (8 de 32 capas entrenables) el modelo no tiene capacidad para
sobrescribir el comportamiento preentrenado del canal, y se le escapa. En el
full SFT, con las 32 capas, sí puede: `finished=1.000`.

## 2. Los dos formatos

| | markdown (histórico) | native (nuevo) |
|---|---|---|
| target | `<think>\n\n</think>\n\n## Thinking\n\n{cot}\n\n## Final Response\n\n{resp}` | `<think>\n{cot}\n</think>\n\n{resp}` |
| canal nativo | vacío | lleva el razonamiento |
| frontera razonamiento→respuesta | la cadena `## Final Response`, carácter a carácter | `</think>`, **token único 248069** |
| prompt de eval | `assistant\n<think>\n\n</think>\n\n## Thinking\n\n` | `assistant\n<think>\n` |
| `enable_thinking` en el render | `False` (para cerrar el canal vacío) | default (canal abierto) |

`</think>` no es token especial (`special=False`), así que sobrevive a
`skip_special_tokens=True` y el parser lo ve.

**El razonamiento no se quitó.** Sigue supervisado completo: 64.4% de los
registros traen `Razonamiento_Complejo`, con una media de 539 tokens de
razonamiento contra 112 de respuesta final — el **83%** de lo que el modelo
aprende a emitir es razonamiento. Lo único que cambió es el envoltorio.

## 3. Bug encontrado: la frontera de labels estaba corrida un token

`get_prompt` enmascaraba así:

```python
labels = [-100] * len(query_ids) + input_ids[len(query_ids):]
```

Eso supone que `encode(full_input)` empieza con `encode(query)`. **No es cierto.**
`query` termina en `<think>\n` y `full_input` sigue con `\n</think>`, y el BPE
fusiona los dos saltos en un único token `\n\n`. Medido en el tokenizer de
Qwen3.5-9B: los prefijos divergen en la posición **10 de 11**.

Consecuencia: la frontera caía *dentro* del bloque `</think>`, y el prompt de
evaluación no coincidía con el prefijo que el modelo había visto.

El arreglo corta por **string** en vez de por tokens, y concatena los ids:

```python
if not full_input.startswith(query):      # sí se cumple en ambos formatos
    raise ValueError(...)                 # y se verifica, no se asume
query_ids = tok.encode(query)
resp_ids  = tok.encode(full_input[len(query):])
input_ids = query_ids + resp_ids
labels    = [-100] * len(query_ids) + resp_ids
```

Ahora el prefijo supervisado es **exactamente** la secuencia de tokens que la
evaluación le entrega al modelo, por construcción. Aplica a los dos formatos.

## 4. Bug encontrado: `GRAD_ACCUM=120` daba 30 pasos del optimizer

Con `bsz/gpu=4 × 8 GPUs × accum=120` el batch efectivo era **3840**, o sea
`118451/3840 ≈ 30` pasos del optimizer por época. El run de 1 época del top25
entrenó con **30 pasos del optimizer en total**. Buena parte de su mal
comportamiento puede ser simplemente que está subentrenado, no solo mal
formateado.

Este run usa `GRAD_ACCUM=30` → batch 960, **123 pasos por época, 369 en total**.
Además las curvas de `learning_rate` y `grad_norm` pasan de 92 puntos a 369.

## 5. Cómo se aplicó

Todo por parches idempotentes, con anclajes verificados, que compilan antes de
escribir y dejan respaldo fechado — la convención de la casa.

```bash
# 1. trainer canónico: agrega --response_format y arregla la frontera de labels
python3 tools/patch_formato_nativo.py            # dry-run
python3 tools/patch_formato_nativo.py --aplicar
#    respaldo: SFT_stage1_v3.py.bak_formato_2026-08-26

# 2. el trainer parcial es un ARTEFACTO: se regenera, no se edita
python3 ~/higia/shared/tools/apply_partial_patch.py --force \
    --src ~/higia/shared/train/SFT_stage1_v3.py \
    --dst ~/higia/shared/train/SFT_stage1_partial.py
#    866 -> 1106 líneas, conserva prompt_style / FIX EOS / MoE / grad_clip

# 3. verificación ANTES de quemar GPUs
python3 tools/verificar_formato.py --formato native --n 400 \
    --model_path Qwen/Qwen3.5-9B \
    --data_path ~/higia/shared/data/corpus_v4_limpio.json
```

`--response_format` tiene default **`markdown`**, así que ninguna corrida
existente cambia de comportamiento. El nativo se pide explícitamente.

### Lo que verifica `verificar_formato.py`

Instancia el `Train_dataset` real y comprueba sobre registros reales:

1. la frontera de labels calza **token a token** con el prompt de evaluación;
2. el EOS está supervisado (el modelo aprende a parar);
3. en native no queda ningún `## Thinking` / `## Final Response` residual, y
   `</think>` aparece exactamente una vez;
4. cuántos tokens se supervisan y cuántos se truncan.

Resultado con 400 ejemplos, formato native: **4/4 OK**, 0 truncados.

## 6. Tokens

```
secuencia completa   p50=738  p90=958  p99=1193  max=1474
SUPERVISADOS         p50=640  p90=838  p99=1101  max=1168
truncados por max_seq_len=2048 : 0/400 (0.00%)
media supervisada    656.7 tokens/ejemplo
```

**Subir `max_seq_len` no aporta nada**: el ejemplo más largo son 1474 tokens de
2048 disponibles, así que no se trunca nunca. El único modo real de aumentar los
tokens que ve el modelo es más épocas.

Cifras **medidas** al terminar el run (`train/tokens_seen` de rank 0 × 8 ranks):

| | por época | 3 épocas |
|---|---|---|
| muestras vistas | 118 432 | 355 296 |
| tokens supervisados | 57.5 M | **172.4 M** |
| media por ejemplo | 485 tokens | |

(El corpus tiene 118 451 registros; con `drop_last` quedan 19 fuera por época,
pero el curriculum se rebaraja cada época y no son siempre los mismos.)

La estimación previa de 233 M era alta: salía de 656.7 tok/ejemplo medidos sobre
los primeros 400 registros, que resultaron ser 100% CoT. En el corpus completo
solo el 64.4% trae `Razonamiento_Complejo`, de ahí la media real de 485.

Ojo con `train/tokens_seen` en W&B: cada rank cuenta **su propio shard** y solo
el proceso principal loguea, así que la curva muestra 1/8 del total. Multiplicar
por `num_processes`.

## 7. El run

```bash
cd ~/higia/shared
export HF_TOKEN=... WANDB_API_KEY=... HF_HOME=/data/hf_cache
RESPONSE_FORMAT=native TRAIN_TOP_FRAC=0.25 EPOCHS=3 GRAD_ACCUM=30 LR=3e-5 \
MAX_SEQ_LEN=2048 SAVE_EVERY=1850 MAX_CKPTS=8 WANDB_MODE=online \
EXPERIMENT_NAME=higia_qwen3.5_9b_v4_top25_3ep_native \
DATA_PATH=$HOME/higia/shared/data/corpus_v4_limpio.json \
  nohup bash train/run_qwen_top20.sh > train_logs/top25_3ep_native_$(date +%F_%H%M).log 2>&1 &
```

| | |
|---|---|
| capas entrenables | 24..31 (8 de 32 = 25%) + norm final + lm_head |
| batch efectivo | 960 (4 × 8 × 30) |
| pasos del optimizer | 123/época, **369** total |
| LR | 3e-5, warmup 0.03 — igual que el run de 1 época, para no meter otro confound |
| corpus | `corpus_v4_limpio.json`, 118 451 registros |
| duración estimada | ~4.4 h/época, ~13 h total |
| W&B | `higia_qwen3.5_9b_v4_top25_3ep_native`, online |

`MAX_CKPTS=8` con `SAVE_EVERY=1850` es deliberado: la rotación de checkpoints va
por **`ctime` e ignora `is_intermediate`**, así que un checkpoint de fin de época
puede ser borrado por un intermedio. Con 6 guardados totales (3 intermedios + 3
de fin de época) y tope 8, no se borra ninguno.

### Métricas en W&B

Las cuatro pedidas, más contexto:

| métrica | qué es |
|---|---|
| `train/loss`, `train/nll` | la loss de HF con labels ya **es** la NLL media por token; mismo número, el nombre correcto |
| `train/ppl` | `exp(loss)`. `get_metric(reset=True)` corre por micro-batch, así que la loss es instantánea y la exponencial es la perplejidad de verdad |
| `train/lr` | el paper muestra que LR altos aceleran la over-memorization |
| `train/grad_norm` | **capturada en el paso del optimizer**, no en el de logging |
| `train/grad_norm_clipped` | 1 si el clip se activó |
| `train/tokens_seen` | tokens supervisados acumulados (`label != -100`) |
| `train/loss_epoch`, `train/ppl_epoch` | media por época, donde se ve el salto de memorización sin el ruido paso a paso |

`grad_norm` estaba **mal medida** antes (`tools/patch_metricas_wandb.py`): el
bloque de logging corre después del `optimizer.zero_grad()`, así que en los pasos
de logging que coinciden con un paso del optimizer registraba **0**, y en el
resto medía gradientes *parcialmente* acumulados en vez del batch efectivo. Ahora
se captura en el paso del optimizer, antes del clip, que es la única que
significa algo. Entre pasos del optimizer el valor se mantiene constante — es
correcto: no está definida en otro momento.

## 8. Lado de evaluación

El formato native no tiene `## Final Response`, así que el parser y el corte de
bucle necesitaban saber el formato. Se añadió `--response_format` a:

- `tools/render_prompts.py` — construye los prompts y **verifica byte a byte**
  que coincidan con el prefijo del entrenamiento, reconstruido con la lógica del
  propio trainer. Aborta si no calzan.
- `tools/generar_harness.py` → `tools/eval_accuracy_variantes.py` — las marcas
  (`## Final Response`/`## Thinking` vs `</think>`/`<think>`) se eligen en
  runtime.
- `tools/eval_variantes.sh` — env var `RESPONSE_FORMAT`, con guard.

El harness compartido `~/higia/shared/tools/eval_accuracy.py` sigue **intacto**
(md5 `f0cc5031d1d8c7a130ee5373c7970bfd`, sin cambios), como se pidió.

```bash
# cuando el run termine
export HF_TOKEN=...
python3 tools/render_prompts.py --formato native \
    --model /data/higia_train/ckpts/higia_qwen3.5_9b_v4_top25_3ep_native/<ckpt>/tfmr
python3 tools/submuestra.py --n 200
RESPONSE_FORMAT=native SUBSET=sub200 bash tools/eval_variantes.sh \
    top25_3ep <ckpt>/tfmr
```

## 9. Lo que queda pendiente

- Evaluar los 3 checkpoints (uno por época) en las 6 condiciones. Comparar
  `finished` contra el top25 de 1 época en markdown: es la prueba de si el
  formato nativo arregla el bucle.
- La comparabilidad con los runs anteriores del top25 **se rompió** a propósito,
  por dos cambios simultáneos (formato y `GRAD_ACCUM`). Si hace falta la ablación
  estricta contra el v4 full, hay que reentrenar el full con `RESPONSE_FORMAT=native`
  y `GRAD_ACCUM=30`.
- `MAX_SAMPLES` / `SMOKE_SAMPLES` **no tiene efecto**: el trainer recibe
  `data_list=train_ordered` ya construido y la truncación de `__init__` se
  ignora. El smoke corrió sobre el corpus completo (se cortó a mano). No afecta
  a este run, pero hay que arreglarlo antes de confiar en otro smoke.
- Los pendientes de `BITACORA.md` siguen abiertos: corridas completas de las 6
  condiciones sobre 1229/1228, la contradicción 944/986, y los ítems duplicados.
