# Resumen de los experimentos 1–5 y de la tanda P0 (6–14 de octubre de 2026)

Este documento resume las entradas §GRPO-10 a §GRPO-19 de `BITACORA.md`: los
experimentos 1–5 (§GRPO-10 a 14), la tanda P0 (§GRPO-15 a 18) y la nueva
medición de A.6 con el arnés corregido (§GRPO-19). Los detalles, los hashes
completos y las salvedades están allí. Las salidas quedaron en las DGX Spark:
`~/higia_runs/exp<N>/` para los experimentos, `~/higia_runs/t<N>/` para la tanda
P0 y `~/higia_runs/a6tb/` para la nueva medición.

**Entorno común.** Todo se corrió en dos DGX Spark: spark-60c3 (octopus) y
spark-cfea (pegasus). Son GPUs GB10 con vLLM 0.31.0 y torch 2.13+cu130. Hasta
§GRPO-18 el arnés es el del repo en `cdd58ed`, sin modificar. §GRPO-19 usa
`b9b19f7`, que solo cambia `presupuesto_forzado()`.

Los checkpoints se identifican por el **sha256 de los pesos**. El de
`config.json` no sirve para eso: es idéntico en toda la familia Qwen
(`d0883072…`).

La deriva greedy entre A100 y GB10 medida en NER es ≤ 0.010 de F1. En MCQ es
del mismo tamaño que el ruido entre dos corridas en el mismo GB10 (~1 punto en
n=200; §GRPO-17).

| # | Pregunta | Entrada | Respuesta en una línea |
|---|---|---|---|
| 1 | ¿Cuánto aporta el RL sobre su init en extracción abierta? | §GRPO-10 | En Qwen mucho (+0.10 a +0.24 F1), en buena parte porque le enseña a **cerrar** el razonamiento. En Llama, casi nada. |
| 2 | ¿Cómo rinden los SFT propios en extracción abierta? | §GRPO-11 | Los SFT le ganan al base porque terminan. **El colapso de v7 era un artefacto**, y §GRPO-18/19 muestran que venía de un bug del arnés: sin presupuesto, v7 es el mejor en NER. |
| 3 | ¿El SFT compra accuracy en los benchmarks traducidos? | §GRPO-12 | No: base ≈ control (p ≥ 0.30). Lo que sí cambia es la calibración, y para peor: la NLL se multiplica ×3. |
| 4 | ¿Cuánto cuesta forzar el idioma del razonamiento? | §GRPO-13 | En Qwen, pensar en español cuesta ~2 puntos, también con el prefill con que se entrenó. Pensar en inglés no cuesta nada. |
| 5 | ¿Qué cambia el entrenamiento en el logit lens trilingüe? | §GRPO-14 | En Qwen, nada. En Llama, el SFT (no el GRPO) baja el inglés de las capas profundas. Las cifras publicadas de «logit lens» miden otra cosa. |

**Tanda P0 y nueva medición (13–14 oct):**

| tarea | Pregunta | Entrada | Respuesta en una línea |
|---|---|---|---|
| T2 | ¿Qué queda del «JSON válido» sin contar el eco de la instrucción? | §GRPO-15 | La columna estaba inflada en 5 de 15 modelos. El F1 externo no cambia; el de d03 baja ~0.02. |
| T4 | ¿El espejo HF de `control` es el checkpoint del cluster? | §GRPO-16 | Lado HF verificado (`6a7edbd8…`); el lado del cluster está sin medir por falta de acceso. |
| T3 | ¿Cuánto deriva la MCQ entre A100 y GB10? | §GRPO-17 | −1.0 punto en n=200, lo mismo que dos corridas en el mismo GB10. |
| T1 | ¿El presupuesto forzado daña a los modelos que razonan corto? | §GRPO-18 | No. El daño era un bug de `presupuesto_forzado()`: descartaba la respuesta de quien cerraba solo. |
| A.6 | ¿Cómo quedan las filas con presupuesto de A.6 con el arnés corregido? | §GRPO-19 | v7 sube de 0.156 a 0.369 en DisTEMIST. Bien implementado, el presupuesto no le baja el F1 a nadie. |

---

## Experimento 1 — Los inits del GRPO en generación abierta (§GRPO-10)

**Qué se midió.** Se midieron los checkpoints de partida del RL, `control` (init
de `qwen_grpo`) y `llama_v2` (init de `llama_grpo`), con el arnés de A.6-bis.
El protocolo es el mismo de los GRPO: greedy, `native`, sin `--think_budget`.
Se usaron 250 documentos por tarea de NER y 1500 frases de NUBes.

| modelo | DisTEMIST | SympTEMIST | DrugTEMIST | NUBes | JSON válido |
|---|---:|---:|---:|---:|---:|
| `control` (init) | 0.0114 | 0.0679 | 0.1299 | 0.4384 | 0.886 |
| `qwen_grpo` | 0.1065 | 0.2080 | 0.3666 | 0.6035 | 0.970 |
| Δ RL | **+0.095** | **+0.140** | **+0.237** | **+0.165** | +0.083 |
| `llama_v2` (init) | 0.0304 | 0.0674 | 0.0642 | 0.1126 | 0.281 |
| `llama_grpo` | 0.0595 | 0.0810 | 0.0708 | 0.0950 | 0.354 |
| Δ RL | +0.029 | +0.014 | +0.007 | −0.018 | +0.074 |

**Lectura.**
- **Qwen:** el RL mejora mucho, pero gran parte del Δ viene de que aprende a
  cerrar el canal de razonamiento. El init agota los 8192 tokens en 247 de 250
  documentos.
- **Llama:** solo el Δ de DisTEMIST supera la deriva de hardware.
- **Defecto de formato de `llama_grpo`:** ya estaba en `llama_v2`, que degenera
  en bucles de repetición.
- **«JSON válido» en Qwen:** no mide formato. El parser rescata el JSON de
  ejemplo que el modelo copia de la instrucción.

## Experimento 2 — Los SFT propios en generación abierta (§GRPO-11)

**Qué se midió.** Se midieron `base`, `d03`, `eu_v7` y `v9` con el mismo arnés
del experimento 1.

| modelo | DisTEMIST | SympTEMIST | DrugTEMIST | NUBes | terminación |
|---|---:|---:|---:|---:|---:|
| `eu_v7` | **0.3602** | **0.3195** | **0.5471** | 0.4664 | 0.968 |
| `v9` | 0.2937 | 0.2978 | 0.5345 | 0.4941 | 0.902 |
| `d03` | 0.2435 | 0.2920 | 0.4971 | **0.5530** | 0.864 |
| `base` | 0.0021 | 0.0729 | 0.1258 | 0.4207 | 0.420 |

**Lectura.**
- **El colapso de v7 viene de `--think_budget 2048`.** Con presupuesto, v7
  reproduce el 0.153 de A.6. Sin presupuesto cierra el razonamiento en 235 de
  250 casos y sale el mejor de los cuatro en NER. *Corregido por §GRPO-18/19:*
  el colapso no viene del presupuesto en sí, sino de un bug en cómo el arnés
  lo implementaba. Con el arnés corregido, v7 saca 0.369 también con
  presupuesto.
- **El SFT supera al RL en los tres NER** (0.36 contra 0.11 en DisTEMIST).
  `qwen_grpo` solo gana en NUBes.
- **Consistencia con la tanda vieja:** todas las celdas repetibles calzan con A.6
  a ±0.010.

## Experimento 3 — El base en los benchmarks traducidos (§GRPO-12)

**Qué se midió.** `Qwen/Qwen3.5-9B@c202236` con el protocolo de A.4: una pasada
greedy y `max_new 4096`. Así se llenan las celdas que faltaban en la fila ‡.

| | medqa_es | medbullets_es | medxpertqa_es |
|---|---:|---:|---:|
| `base` | 0.8713 | 0.7478 | 0.4354 |
| `control` | 0.8809 | 0.7261 | 0.4278 |
| `qwen_grpo` | 0.8607 | 0.7652 | 0.4333 |
| McNemar base/control | p=0.30 | p=0.41 | p=0.62 |
| NLL base / control / GRPO | 0.67 / 1.94 / 2.60 | 1.44 / 5.16 / 4.34 | 3.08 / 9.97 / 10.58 |

**Lectura.**
- **El SFT no mueve la accuracy fuera de EUNACOM.** Sumado a peru22 (base 0.8392
  > control 0.8299), la ganancia de +5.5 en EUNACOM no se transfiere a ninguno de
  los cuatro conjuntos externos.
- **La calibración sí empeora:** la NLL se multiplica entre ×2.9 y ×3.6.
- **El GRPO aporta terminación, no accuracy.**

**Salvedades.**
- El base se midió en GB10 y los otros dos en A100.
- `medbullets_es` tiene 7 preguntas duplicadas.

## Experimento 4 — Prefill del canal de razonamiento (§GRPO-13)

**Qué se midió.** EUNACOM original (n=1229), apareado, con tres condiciones:

- **A:** libre.
- **B:** prefill «Analicemos este caso paso a paso.».
- **C:** prefill «Let's analyze this case step by step.».

**Chequeo de manipulación.** En B, el razonamiento sale en español en el 99.6 %
(`qwen_grpo`), el 91.8 % (`control`) y el 100 % (`llama_grpo`): la manipulación
es válida. **En `llama_grpo`, C no manipula nada:** vuelve al español en el
primer token en el 100 % de los casos.

| modelo | A libre | B prefill es | C prefill en | Δ B−A (p) | Δ C−B (p) |
|---|---:|---:|---:|---:|---:|
| `qwen_grpo` | 0.8828 | 0.8633 | 0.8812 | −0.020 (0.020) | +0.018 (0.021) |
| `control` | 0.8853 | 0.8617 | 0.8796 | −0.024 (0.002) | +0.018 (0.023) |
| `llama_grpo` | 0.5631 | 0.5858 | 0.5679 | +0.023 (0.15) | −0.018 (0.24) |

**Lectura.**
- **En Qwen, pensar en español cuesta ~2 puntos.** El costo es el mismo en el
  GRPO, que se entrenó con ese prefill, y en el control. Por eso no se explica
  como un artefacto de prefill fuera de distribución.
- **Pensar en inglés y responder en español no cuesta nada:** A = C, p ≥ 0.44.
- **El costo no viene solo de los cortes:** con el prefill en español Qwen
  termina más y piensa ~400 tokens menos, pero su accuracy sobre las terminadas
  también baja.
- **En Llama**, el prefill no mueve la accuracy de forma significativa.

## Experimento 5 — Logit lens trilingüe en seis checkpoints (§GRPO-14)

**Qué se midió.** Base → `control` → `qwen_grpo` y Llama-3.1-8B-Instruct →
`llama_v2` → `llama_grpo` en EUNACOM. Generación greedy en vLLM con `max_new
1024` y logit lens con `logit_lens_v2` / `probe_layerwise.py` sin modificar.
**Se recomputaron los 6 con el mismo pipeline** (`uq/exp5/exp5_config.yaml`).
Hubo que hacerlo así porque `targets_trilingual.json` no está en ningún repo (se
reconstruyó desde los pkl) y porque los pkl de julio son de otro protocolo.

**Masa del lens sobre tokens médicos (×100, es / en):**

| checkpoint | acc | capas 0.75–1 | salida |
|---|---:|---:|---:|
| `base` | 0.860 | 7.9 / 43.3 | 24.4 / 68.6 |
| `control` | 0.868 | 8.9 / 50.0 | 26.1 / 79.3 |
| `qwen_grpo` | 0.867 | 9.2 / 49.9 | 27.0 / 78.6 |
| `llama31_instruct` | 0.526 | 29.8 / 27.2 | 77.8 / 19.0 |
| `llama_v2` | 0.543 | 36.3 / 13.3 | 73.8 / 16.1 |
| `llama_grpo` | 0.570 | 36.4 / 13.4 | 74.5 / 16.5 |

**Lectura.**
1. **En Qwen ni el SFT ni el GRPO mueven el perfil interno.** `control` y
   `qwen_grpo` coinciden a ±0.4 en todas las capas. El inglés domina desde la
   capa 0.7 y el español aparece recién en la salida.
2. **En Llama, el cambio lo hace el SFT.** `llama_v2` baja el pico en inglés de
   las capas profundas (27.2 → 13.3) y `llama_grpo` es indistinguible de él.
3. **Las cifras publicadas miden otra cosa.**
   - El «74,1 % en / 92,0 % es en capas intermedias» es el idioma del texto
     generado, contado por diccionario. En este recómputo da 72.1 % en / 86.0 %
     es. Por logit lens da 83.0 % / 72.4 % en la banda profunda.
   - El «12 % / 43 % de cambio de veredicto» se reproduce (12.9 / 43.0 %), pero
     es la tasa de error: la métrica solo existe cuando la respuesta es
     incorrecta.
   - Con la definición corregida, el cambio de veredicto va de 2.6 a 17.7 %.

**Salvedades.**
- **Truncamiento:** con 1024 tokens, el 97–98 % de las generaciones de Qwen
  quedan cortadas, igual que en la tanda publicada.
- **Llama frente a lo publicado:** el recómputo da más inglés en capas profundas
  (13.4 contra 8.0). La hipótesis, no verificada, son los targets reconstruidos.
  Solo son comparables los contrastes dentro de la familia.
- **Chino:** el conjunto «otro» (zh) está contaminado (遭受 aparece 6946 veces) y
  no se interpreta.

---

## T2 — JSON válido corregido con `parse_json_v2` (§GRPO-15)

**Qué se hizo.** El criterio de la sorpresa 3 del exp. 2 se congeló en
`variantes/codigo/parse_json_v2.py` (v2.0, con 6 tests). Con él se reclasificaron
las salidas NER ya generadas de los 15 modelos de la tabla unificada, sin generar
nada nuevo. Solo cuenta el objeto `{"menciones": …}` que el modelo emite como
respuesta, después de cerrar su canal de razonamiento si lo tiene. El eco de la
plantilla de la instrucción no cuenta.

| modelo | JSON v1 (Dis / Symp / Drug) | JSON v2 | F1 v1 → v2 |
|---|---|---|---|
| `base` | 1.000 / 0.980 / 1.000 | 0.012 / 0.148 / 0.280 | sin cambio |
| `control` | 1.000 / 0.964 / 0.996 | 0.012 / 0.184 / 0.224 | sin cambio |
| `qwen_grpo` | 0.988 / 0.956 / 1.000 | 0.176 / 0.584 / 0.656 | sin cambio |
| `d03` | 0.464 / 0.852 / 0.876 | 0.408 / 0.796 / 0.816 | Dis 0.2435 → 0.2210, Drug 0.4971 → 0.4774 |
| `openbio8` | 0.908 / 0.964 / 0.988 | 0.496 / 0.676 / 0.396 | sin cambio |

**Lectura.**
- **Ningún F1 externo cambia.**
- En `base`, `control` y `qwen_grpo`, el «JSON válido» v1 medía el eco de la
  plantilla, no el formato de la respuesta.
- `openbio8` no «se abstiene»: copia la plantilla en el 41 / 29 / 59 % de los
  documentos.

**Salvedad.** Las salidas archivadas guardan solo los últimos 800 caracteres. Por
eso v2 se aplica como filtro sobre v1.

## T4 — Espejo HF de `control` (§GRPO-16)

- **Lado HF:** el sha256 de los pesos del espejo es `6a7edbd8…`. Coincide con
  el LFS oid y con las copias locales de los dos nodos.
- **Lado del cluster:** no se pudo medir, porque las Spark no tienen acceso a
  `/data`. **No se anota «espejo verificado».**
- **Evidencia indirecta:** las corridas A100 y GB10 coinciden en accuracy,
  terminación y largo de razonamiento.
- El comando para correr en el cluster está en `t4/t4_espejo_control.md`.

## T3 — Deriva A100/GB10 en MCQ (§GRPO-17)

**Qué se corrió.** `control` con el protocolo de A.4 sobre 200 preguntas de
EUNACOM elegidas al azar.

| comparación | n | Δ acc | flips |
|---|---:|---:|---:|
| A100 → GB10 | 200 | −0.010 | 8 |
| GB10 → GB10 (dos corridas) | 200 | −0.015 | 6 |
| A100 → GB10 (exp. 4) | 1229 | +0.005 | 52 |

**Lectura.**
- La deriva por hardware no se distingue del ruido entre corridas.
- Los flips no se concentran en márgenes bajos: vienen de que el razonamiento
  diverge.
- Las diferencias de A.4 menores que ~1 punto hay que reportarlas con esa banda
  de ruido.

## T1 — Ablación de régimen: el bug de `presupuesto_forzado()` (§GRPO-18)

**Qué se midió.** DisTEMIST sin presupuesto y con `--think_budget 2048`, en
cinco modelos con largos de razonamiento distintos.

**El bug.** La fase 1 del arnés se detiene en `</think>`. Eso produce dos fallas:
- Un documento que cierra el razonamiento solo dentro del presupuesto se guarda
  sin respuesta.
- A un modelo sin canal que termina por EOS se le agrega un `</think>` espurio
  después de su respuesta, y el parser la descarta.

La columna «con\*» se midió con un envoltorio que corrige la fase 1 sin tocar el
arnés.

| modelo | F1 sin | F1 con (arnés viejo) | F1 con* (corregido) |
|---|---:|---:|---:|
| `medgemma27` | 0.3858 | 0.2965 | 0.3846 |
| `med42_8` | 0.3318 | **0.0684** | 0.3322 |
| `huatuo8` | 0.2615 | 0.2526 | 0.2743 |
| `eu_v7` | 0.3602 | **0.1526** | 0.3710 |
| `qwen_grpo` | 0.1065 | 0.4943 | 0.4936 |

**Lectura.** Con el arnés viejo, el presupuesto hunde a 4 de 5 modelos. Con la
fase 1 corregida, ninguno pierde y `qwen_grpo`, que nunca cierra solo, conserva
su +0.39.

## A.6 con presupuesto, nueva medición con el arnés corregido (§GRPO-19)

**Qué se corrió.** `presupuesto_forzado()` quedó corregido en
`eval_ner_clinico.py` @`b9b19f7`. Se volvieron a medir `base`, `control`, `d03`,
`eu_v7` y `v9` en los tres NER, con 250 documentos y el protocolo de
`cola_ner_budget.sh`.
- Las 15 celdas terminaron con exit 0 y tienen 250 líneas.
- Los pesos coinciden con los de los exp. 1 y 2, y con el espejo de T4.
- Los logs no tienen errores.

**DisTEMIST (F1 exacto).**

| modelo | sin presupuesto | con presupuesto, arnés viejo (A.6) | con presupuesto, corregido | JSON_v2 (/250) | cierran solos / forzados |
|---|---:|---:|---:|---:|---:|
| `base` | 0.0021 | 0.492 | 0.4937 | 247 | 0 / 250 |
| `control` | 0.0114 | 0.493 | 0.4957 | 249 | 0 / 250 |
| `d03` | 0.2435 | 0.435 | 0.4409 | 248 | 16 / 234 |
| `v9` | 0.2937 | 0.346 | **0.3975** | 244 | 49 / 201 |
| `eu_v7` | 0.3602 | 0.156 | **0.3686** | 249 | 184 / 66 |

**Los tres NER con presupuesto corregido (entre paréntesis, sin presupuesto).**

| modelo | DisTEMIST | SympTEMIST | DrugTEMIST |
|---|---:|---:|---:|
| `base` | 0.4937 (0.0021) | 0.3313 (0.0729) | 0.4982 (0.1258) |
| `control` | **0.4957** (0.0114) | **0.3316** (0.0679) | 0.5034 (0.1299) |
| `d03` | 0.4409 (0.2435) | 0.3147 (0.2920) | **0.5771** (0.4971) |
| `eu_v7` | 0.3686 (0.3602) | 0.3264 (0.3195) | 0.5684 (0.5471) |
| `v9` | 0.3975 (0.2937) | 0.3086 (0.2978) | 0.5554 (0.5345) |

**Lectura.**
- **base y control reproducen A.6 a ±0.003.** Nunca cierran solos, así que el
  bug no los tocaba y sus filas viejas son fiables.
- **La pérdida de JSON de A.6 es exactamente el bug.** Los documentos que
  cierran solos cuadran con lo que faltaba: v7 69 + 184, v9 202 + 49 y
  d03 230 + 16, todos ≈ 250.
- **Bien implementado, el presupuesto no le baja el F1 a nadie** (0 de 15
  celdas). Ayuda más a quien menos cierra solo.
- **Lo que queda de A.6 es más débil y depende del conjunto.** Con presupuesto,
  los SFT siguen por debajo del base en DisTEMIST (v7 −0.125, no −68 %). En
  SympTEMIST los cinco empatan y en DrugTEMIST los SFT superan al base por +0.06
  a +0.08.

---

## Qué hay que corregir a partir de esto

- **HISTORIA §A.6:**
  - Las filas con presupuesto pasan a v7 0.369, v9 0.398 y d03 0.441.
  - Se retira el resultado n.º 1, «v7 perdió el 68 %» (§GRPO-19).
- **HISTORIA §7.4 / §33, README de `higia-generacion-abierta` y ficha de HF de
  v7:**
  - «A los SFT se la rompe» pasa a «a los SFT no les hace nada».
  - El argumento de los canarios del GRPO hay que reformularlo sin el ejemplo
    de v7.
- **«JSON válido» de la tabla unificada:** reemplazarlo por el v2. En
  `qwen_grpo`, 0.970 pasa a 0.176 / 0.584 / 0.656 (§GRPO-15).
- **F1 de d03 (con JSON v2):** DisTEMIST 0.2210 y DrugTEMIST 0.4774.
- **README de `higia-generacion-abierta`:** openbio8 copia la plantilla, no se
  abstiene.
- **Fila ‡ de A.4:** ya tiene las celdas del base (exp. 3). Además, hay que anotar
  los 7 duplicados de `medbullets_es`.
- **HISTORIA §9.7 y Apéndice B:** reemplazar 74,1 / 92,0 % y 12 / 43 % por las
  cifras del exp. 5.
- **Pendiente de infraestructura:** comparar el hash del espejo HF de `control`
  con el checkpoint del cluster (T4, comando en `t4/t4_espejo_control.md`).
- **Ficha HF de `control`:** dice «PeruMedQA-2022 0.8411» y A.4 da 0.8299. Hay
  que confirmar si son protocolos distintos.
