# Higia — el proyecto, de principio a fin

Cómo se llegó desde dos datasets médicos y una partición de Bloom hasta RL con
recompensa verificable, pasando por un SFT que le costó 15 puntos al modelo y una
condición de evaluación que hunde a los 20 modelos que la han visto.

Todo lo que sigue está **medido**: los números salen de los ficheros en disco, de
los logs de entrenamiento y de los repos enlazados al final. Donde algo es
inferencia y no medición, se dice.

> **Fe de erratas (30-sep-2026).** Una corrida de `control` estaba archivada como
> «base» de Qwen3.5-9B, y sus números (original 0.8804, shuffle 0.8918,
> paraphrase 0.8788, noto 0.6054, noto_distractor 0.8820, counterfactual 0.9316)
> se atribuyeron al base en §3.5, §6.6, §7.2, §7.3, §10, A.2, A.4 y A.5. Los
> valores canónicos del base genuino sobre las seis condiciones de EUNACOM son:
> **original 0.8259 · shuffle 0.8324 · paraphrase 0.8324 · noto 0.5412 ·
> noto_distractor 0.8349 · counterfactual 0.8747**. El resto de las métricas del
> base (NLL 0.6934, ECE, AUROC de A.1, `incorpus`, generación abierta) **se
> mantiene**: el mal etiquetado afectaba a la accuracy sobre las variantes, no a
> la calibración. El base genuino tiene además medidos **peru22 (0.8392)**,
> CareQA (0.8770, σ≈0.002), CasiMedicos, NUBes, terminación (0.780) e idioma
> (0 %); medqa_es, medbullets_es y medxpertqa_es quedan **sin medir** para él.
> Las consecuencias interpretativas están marcadas en §3.2, §7.3, §8, §9.6, §11
> y la nota ‡ de A.4.

**Índice**

1. [El punto de partida](#1-el-punto-de-partida-dos-corpus-y-una-partición-de-bloom)
2. [El resultado que cambió el proyecto](#2-el-resultado-que-cambió-el-proyecto-más-datos-peor-modelo)
3. [Corpus v4, congelamiento parcial y el cambio de formato](#3-corpus-v4-congelamiento-parcial-y-el-cambio-de-formato)
4. [La ingeniería de datos](#4-la-ingeniería-de-datos-seis-corpus-cada-uno-respondiendo-a-una-hipótesis)
5. [La incertidumbre, desde el principio](#5-la-incertidumbre-desde-el-principio)
6. [La suite de variantes](#6-la-suite-de-variantes-separar-saber-medicina-de-reconocer-la-respuesta)
7. [Presupuesto de razonamiento y merging](#7-presupuesto-de-razonamiento-y-merging)
8. [Nueve experimentos](#8-nueve-experimentos-para-explicar-el-daño-y-qué-sobrevivió)
9. [GRPO](#9-grpo-rl-con-recompensa-verificable)
10. [Modelos externos](#10-los-modelos-externos-noto-no-es-un-problema-nuestro)
11. [Lo que queda en pie](#11-lo-que-el-proyecto-deja-en-pie)
12. [Lo que falta](#12-lo-que-falta-y-no-lo-arregla-el-cómputo)
13. [Infraestructura](#13-infraestructura-los-fallos-que-costaron-horas)
14. [Estructura del árbol](#14-estructura-del-árbol-y-trampas-de-nomenclatura)

**[Apéndice A — Resultados completos](#apéndice-a--resultados-completos)**
  · A.1 incertidumbre en 21 modelos · A.2 calibración con 5 barajados
  · A.3 las 4 corridas de GRPO × 11 conjuntos · A.4 los 19 modelos × 10 conjuntos
  · A.5 la matriz de 6 condiciones · A.6 generación abierta · A.7 dónde está cada cosa

**[Apéndice B — Interpretabilidad](#apéndice-b--interpretabilidad-logit-lens-j-lens-y-probing)**
  · B.1 logit lens · B.2 J-lens (jacobian lens): las tres fases · B.3 probe por capas

---

## 1. El punto de partida: dos corpus y una partición de Bloom

### 1.1 Las fuentes

El corpus fundacional (**176 483 registros**, md5 `aa40bfc5…`, 690 MB) se armó de
cinco fuentes:

| fuente | registros | qué aporta |
|---|---:|---|
| PubMed consolidado | 99 520 | conocimiento de literatura, en prosa |
| MedQuAD | 46 081 | preguntas y respuestas clínicas |
| HuatuoGPT-GRPO traducido | 19 704 | razonamiento médico traducido |
| MedQA | 10 178 | opción múltiple tipo USMLE |
| SPACCC (USMLE generadas) | 1 000 | preguntas sintéticas en español |

### 1.2 El esquema de registro

```
Pregunta               obligatorio
Respuesta              obligatorio
Razonamiento_Complejo  opcional   si está, el target pasa a ser
                                  "## Thinking\n\n{cot}\n\n## Final Response\n\n{resp}"
taxonomia_bloom        opcional   RECORDAR|COMPRENDER|APLICAR|ANALIZAR|EVALUAR|CREAR
Archivo_fuente         opcional   procedencia
```

El **99,4 %** de los registros (175 474) trae `Razonamiento_Complejo`.

### 1.3 Bloom se usó como partición binaria, no como los seis niveles

El esquema admite seis niveles, pero lo que hay en el corpus son dos, en mitades
casi exactas:

```
ANALIZAR   88 253
APLICAR    88 230
```

El trainer los usa como **curriculum**: `BLOOM_ORDER` agrupa los ejemplos por
nivel (de RECORDAR a CREAR), `curriculum_order()` baraja **dentro** de cada
grupo, y `build_epoch_dataloader(epoch)` lo **rebaraja en cada época con otra
semilla** — para que los runs no terminen siempre en los ejemplos de razonamiento
largo, que es lo que pasaría con un orden fijo. W&B registra
`curriculum/bloom_level` y `bloom_name` para poder verlo.

### 1.4 El corpus grande contiene al chico

Después se armó un corpus de **658 922** registros (md5 `38c7ec53…`, 3,06 GB).
Comparando los dos por contenido, no por nombre:

| corpus | registros | con CoT | con Bloom |
|---|---:|---:|---:|
| 176 483 | 176 483 | 175 474 (99,4 %) | 176 483 (100 %) |
| 658 922 | 658 922 | 175 474 (26,6 %) | 658 922 (100 %) |

**Los mismos 175 474 ejemplos con CoT aparecen en los dos**: el grande contiene
al chico y le suma ~482 000 ejemplos sin razonamiento. La hipótesis era la obvia
—más datos, mejor modelo— y resultó falsa.

> **Trampa de nomenclatura.** El nombre del archivo va corrido un número respecto
> de la etiqueta: `…_v2.json` es el corpus **v1** (176 483) y `…_v3.json` es el
> corpus **v2** (658 922). Solo `…_v4.json` coincide. Y **no existe un corpus
> v3**: el sufijo `-v3` en los repos de HuggingFace es la versión de la
> *configuración*, no del corpus.

---

## 2. El resultado que cambió el proyecto: más datos, peor modelo

Primera evaluación seria: elicitación sobre las **1 229 preguntas de EUNACOM**,
greedy y con 10 barajados por modelo. Los números salen de los `uq_metrics.csv`
de cada carpeta de modelo.

### 2.1 En el modelo fuerte, el SFT destruye

| modelo | corpus | acc greedy | acc voto mayoritario |
|---|---|---:|---:|
| **Qwen3.5-9B base** | — | **0.8259** | **0.8641** |
| Qwen + SFT v1 (chico) | 176 483 | 0.6705 | 0.7697 |
| Qwen + SFT v2 (grande) | 658 922 | 0.6542 | 0.7762 |

**El SFT costó 15,5 puntos, y cuadruplicar los datos lo empeoró.** Y el hueco
entre greedy y voto mayoritario se ensancha de 3,8 puntos en el base a 12,2 en el
SFT: el modelo entrenado depende mucho más del orden de las alternativas.

### 2.2 En modelos débiles, el mismo SFT ayuda

| modelo | base | tras SFT | Δ |
|---|---:|---:|---:|
| Llama-3.1-8B | 0.5224 | 0.5696 | **+4,7** |
| Salamandra-7B | 0.2075 | 0.4321 | **+22,5** |
| Qwen1.5-MoE | 0.3303 | 0.4443 | **+11,4** |

Y en Llama el corpus grande también empeora respecto del chico (0.4768 contra
0.5696), replicando el patrón del Qwen en un modelo distinto.

### 2.3 La lección que ordena todo lo demás

**El SFT ayuda a un base débil y daña a uno fuerte.** No es que el corpus fuera
malo: Salamandra gana 22 puntos con él. Es que el Qwen3.5-9B **ya sabía casi todo
lo que ese corpus podía enseñarle**, y mover sus pesos hacia un objetivo externo
lo alejaba de un óptimo que ya ocupaba.

Todo lo que viene después —congelar capas, interpolar pesos, cambiar el formato,
rediseñar el corpus, y finalmente el RL— son intentos de enseñar algo **sin**
mover los pesos lo suficiente como para romper lo que ya había.

---

## 3. Corpus v4, congelamiento parcial y el cambio de formato

### 3.1 El corpus v4

**119 455 registros** (md5 `6db83ce9…`), recortado y limpiado. Dos cosas:

- El **63,6 %** conserva CoT (75 959 registros).
- **No tiene `taxonomia_bloom`**: el campo desapareció. Por eso los logs de los
  cinco runs sobre v4 imprimen `DESCONOCIDO: 119.455 ejemplos (al final)` — **el
  curriculum de Bloom quedó inactivo en todos ellos**. No es un fallo de
  ejecución: el campo no está en los datos.

### 3.2 Congelar capas: cuanto menos se entrena, mejor

Se entrenó solo el N % superior de las 32 capas, más la norma final y `lm_head`:

| variante | capas entrenables | acc greedy | acc majvote |
|---|---|---:|---:|
| v4 completo, 1 época | 32 de 32 | 0.8047 | 0.8462 |
| v4 completo, 3 épocas | 32 de 32 | 0.7966 | 0.8519 |
| v4 **top-10 %** | 3 de 32 | 0.8503 | 0.8617 |
| v4 **top-25 %** | 8 de 32 | **0.8674** | 0.8755 |
| v4 top-25 % **sin `lm_head`** | 8 de 32 | 0.8535 | **0.8804** |
| v4 top-50 % | 16 de 32 | 0.8153 | 0.8308 |

Tres lecturas:

1. **El top-25 % no solo recupera el terreno: supera al base** (0.867 contra
   0.826, **+4,2 puntos**). Es la confirmación directa de §2.3 —el daño venía de
   mover demasiados pesos— y la refina: movidos los justos, el corpus sí enseña.
2. **La curva no es monótona**: top-10 (0.850) < top-25 (0.867) > top-50 (0.815).
   Hay un punto óptimo, no «menos siempre es mejor».
3. **`lm_head` importa**: congelarlo baja el greedy 1,4 puntos pero **sube el voto
   mayoritario** al máximo de la tabla (0.8804). Entrenar la cabeza de salida
   ayuda a la respuesta puntual y perjudica la robustez al orden.

### 3.3 El formato: de markdown al canal nativo de Qwen

El target histórico era:

```
<|im_start|>assistant
<think>

</think>

## Thinking

{razonamiento}

## Final Response

{respuesta}<|im_end|>
```

O sea: el canal de razonamiento **nativo** de Qwen queda **vacío**, se cierra de
inmediato, y el razonamiento se reinventa como secciones markdown dentro del
content. **Son dos estructuras de razonamiento superpuestas, y la de markdown no
tiene ningún prior en el modelo base.**

En SFT parcial (8 de 32 capas) el modelo no tiene capacidad para sobrescribir el
comportamiento preentrenado del canal, y se le escapa: **el top-25 de 1 época no
paraba de generar**, repitiendo `## Final Response` hasta 10 veces. En el SFT
completo, con las 32 capas, sí puede: `finished = 1.000`.

El formato nuevo mete el razonamiento donde el modelo lo espera:

| | markdown (histórico) | native (nuevo) |
|---|---|---|
| target | `<think>\n\n</think>\n\n## Thinking\n\n{cot}\n\n## Final Response\n\n{resp}` | `<think>\n{cot}\n</think>\n\n{resp}` |
| canal nativo | vacío | lleva el razonamiento |
| frontera razonamiento→respuesta | la cadena `## Final Response`, carácter a carácter | `</think>`, **token único 248069** |
| prompt de eval | `assistant\n<think>\n\n</think>\n\n## Thinking\n\n` | `assistant\n<think>\n` |

**El razonamiento no se quitó.** Sigue supervisado completo: el 83 % de lo que el
modelo aprende a emitir es razonamiento (media de 539 tokens de CoT contra 112 de
respuesta final). Lo único que cambió es el envoltorio.

### 3.4 Dos bugs encontrados al cambiar el formato

**La frontera de labels estaba corrida un token.** El código enmascaraba así:

```python
labels = [-100] * len(query_ids) + input_ids[len(query_ids):]
```

Eso supone que `encode(full_input)` empieza con `encode(query)`. **No es cierto**:
`query` termina en `<think>\n` y `full_input` sigue con `\n</think>`, y el BPE
fusiona los dos saltos en un único token `\n\n`. Medido en el tokenizer de
Qwen3.5: los prefijos divergen en la posición **10 de 11**. La frontera caía
*dentro* del bloque `</think>`, y el prompt de evaluación no coincidía con el
prefijo que el modelo había visto.

El arreglo corta por **string** y concatena los ids, y **se verifica en vez de
suponerse**:

```python
if not full_input.startswith(query):
    raise ValueError(...)
query_ids = tok.encode(query)
resp_ids  = tok.encode(full_input[len(query):])
labels    = [-100] * len(query_ids) + resp_ids
```

**`GRAD_ACCUM=120` daba 30 pasos del optimizer.** Con `bsz/gpu=4 × 8 GPUs ×
accum=120` el batch efectivo era 3 840, o sea `118 451/3 840 ≈ 30` pasos por
época. **El run de 1 época del top25 entrenó con 30 pasos del optimizer en
total.** Buena parte de su mal comportamiento puede ser simplemente que estaba
subentrenado, no solo mal formateado. Con `GRAD_ACCUM=30` pasa a 123 pasos por
época, 369 en total.

### 3.5 Lo que costó el cambio

**La comparabilidad con los runs anteriores se rompió a propósito**, porque
cambiaron dos cosas a la vez (formato y `GRAD_ACCUM`). Para una ablación estricta
habría que reentrenar el full con ambas.

Y una observación que enmarca el resto del proyecto: medido con el formato nuevo
y 3 épocas,

| modelo | acc(elicit) | finished | acuerdo elic/texto |
|---|---:|---:|---:|
| base `Qwen/Qwen3.5-9B` | **0.8259** | 0.735 | 0.931 |
| `top25_3ep_native` (8 de 32 capas) | 0.8153 | 0.995 | 0.982 |
| `full_3ep_native` (32 capas) | **0.7836** | 1.000 | 0.995 |

**Más SFT, peor.** Lo único que el SFT compra de forma inequívoca es **formato**:
`finished` pasa de 0.735 a 1.000 y el acuerdo elicitación/texto de 0.931 a 0.995.
Lo paga con conocimiento.

*(El 0.8259 del base está **subestimado**: el 26,5 % de sus respuestas se cortó
por `max_new=4096`, y en el quintil más difícil solo el 5,6 % llegó a emitir EOS.
Su techo real es más alto y la brecha, mayor.)*

---

## 4. La ingeniería de datos: seis corpus, cada uno respondiendo a una hipótesis

Con el diagnóstico hecho —el SFT **completo** daña al base fuerte, y degrada el
resultado incluso con formato nativo (§3.5)— la pregunta pasó a ser **qué**
enseñarle. Y el **cómo** quedó fijado desde aquí: **todos los runs de esta
sección en adelante —v5, v7, v9 y `control`— se entrenaron con congelamiento
top-25 %** (8 de 32 capas), la receta ganadora de §3.2. Los merges WiSE-FT
(`d03`, `d04`, `d05`, `wise*`) interpolan el base con esos checkpoints top-25. El
SFT completo no vuelve a aparecer. Cada corpus que sigue nació de un experimento
que salió mal antes.

### 4.1 Primero, filtrar: la contaminación

De las fuentes brutas (`mcq_fuentes.json`, **13 011** ítems) se pasó a
`mcq_limpio.json` (**13 003**: HEAD-QA 12 381 + CasiMedicos 622) con un filtro de
solapamiento literal contra el test. CasiMedicos entra al entrenamiento **y** se
usa para evaluar: cualquier número medido sobre él lleva esa advertencia delante.

### 4.2 El sesgo de NOTA, y por qué hay un tope de 1 200

En PeruMedQA, **4 004 preguntas llevan «ninguna de las anteriores» como opción y
es la correcta en exactamente 1**. Meterlas todas habría enseñado cuatro mil
veces que NOTA nunca es la respuesta — justo el sesgo que los 800 ítems
NOTA-positivos de `mcq_noto_train.json` intentaban corregir, ahogados 5 a 1.

Por lo mismo se **excluye 2023-2025**: desde 2023 el 100 % de las preguntas de
PeruMedQA lleva NOTA como quinta opción y nunca es correcta. Antes era el 0,1 %.
EUNACOM está en el 0,3 %, o sea que el formato pre-2023 es el que se parece al
test. Entrenar con el nuevo habría enseñado que una de las cinco opciones está
siempre ocupada y nunca vale.

**Este detalle es el antecedente directo del hallazgo de `noto`**: el sesgo
estaba en los datos mucho antes de que se supiera medirlo.

### 4.3 Los seis corpus

| corpus | registros | composición | qué probó |
|---|---:|---|---|
| `v4_limpio` | 118 451 | prosa de abstracts PubMed | el modelo nunca vio el formato MCQ en que se le evalúa |
| `v5` | 124 685 | v4 + 9 487 MCQ con CoT **on-policy** | el desajuste de tarea era real: **+7,5 puntos**, insuficiente |
| `v6` | 48 863 | trazas PubMed rehechas + 792 de refuerzo NOTA | tope duro de 4 096 tokens por registro |
| `v7` | 176 418 | v6 + MCQ on-policy + replay + NOTA | tres tipos de registro, tres tratamientos de la pérdida |
| `v9` | 133 470 | v4 + 18 272 MCQ destilados del 27B, **sin PubMed** | un profesor 2,5 puntos mejor produjo un alumno **peor** |
| `control` | 41 545 | on-policy puro, sin conocimiento nuevo | **la receta explica −0,37 de −1,72** del daño |

Tres decisiones que conviene entender:

**El CoT se generó con el propio modelo base (on-policy), no con un profesor
externo.** Un CoT ajeno enseña a imitar a otro modelo; uno propio refuerza lo que
ya sabe hacer.

**Los 258 registros que pasaban de 4 096 tokens se acortaron con un modelo
económico, no se truncaron.** Una traza cortada a media frase enseña a no
terminar, que es justo la patología que se intentaba quitar.

**En v7, el canal `<think>` vacío va enmascarado en la pérdida.** Sin eso el
modelo recibía gradiente por producir un bloque de razonamiento vacío. Y el 30 %
del replay lleva el canal activo, para no borrar el comportamiento previo.

**En v9 se sacó PubMed a propósito.** El experimento `eval_incorpus` había
mostrado que el conocimiento inyectado no se aprendía: el modelo iba *peor* justo
donde había visto el material (0.8517 contra 0.8602 del base). Mantenerlo era
gastar el 35 % del corpus en algo medido como inútil.

### 4.4 Cuatro decisiones de generación, cada una costó un experimento

**El prefill en español, porque pedirlo no funciona.** Instrucción «responde en
español»: **114 de 128** trazas salieron en inglés. Empezar la respuesta con
«Analicemos este caso paso a paso.» y dejarle continuar: **0 de 200**. El idioma
se decide en los primeros tokens generados; una instrucción compite con el prior
del modelo, un prefill ya está en el contexto como texto producido.

*(Esta misma decisión, aplicada al 100 % de los rollouts de GRPO, es la que
produjo el artefacto del §8: el modelo aprendió a continuar en español, no a
empezar.)*

**`--max_tokens 6144`, no 2048.** Con 2 048 la tasa de aceptación fue **0 de
32**: 98 de 128 muestras no llegaban a cerrar `</think>`. Los rechazos no eran
por razonamiento malo sino por truncación. **Un presupuesto corto no produce
trazas cortas, produce trazas rotas.**

**Selección por la mediana de las 4 muestras válidas, no la más breve.** La
primera versión se quedaba con la traza correcta más corta: 701 palabras de media
frente a las 1 414 del base. Se estaba enseñando a razonar menos y luego midiendo
si razonar menos empeoraba el resultado.

**Barajado por ítem con semilla derivada del índice.** Toda fuente trae la clave
cargada (PeruMedQA: la E aparece el 10,9 % frente al 20 % de las demás, porque
suele ser el hueco de NOTA). Una semilla global barajaría todo igual y
trasladaría el sesgo en vez de romperlo.

### 4.5 Construir conjuntos de evaluación que no existían

**NUBes** (negación y alcance en historia clínica) exigió resolver tres trampas
de la anotación: el alcance apunta al hallazgo directamente solo en 1 404 de
2 948 casos —en 1 122 apunta a una frase que lo contiene, y sin propagarlo se
pierde el 38 % de los negados—; la negación morfológica (972 casos: «afebril»,
«asintomático») no tiene relación de alcance y se deja fuera; y NUBes **no anota
los hallazgos afirmados** (8 162 negados, 2 342 inciertos, **1 afirmado**), lo
que descarta la tarea de tres clases.

**CasiMedicos-Arg**: se usan los 553 casos anotados, no los 117 del split
oficial. Ese split existe para *entrenar* un etiquetador supervisado; aquí se
evalúa zero-shot y ningún modelo ha visto las etiquetas, así que ningún split es
más limpio. Quedarse en `test` descartaba el **79 % de los datos** a cambio de
nada.

**\*TEMIST**: los repos traen script de carga, que `datasets` ya no soporta —
pero los `.conll` están sueltos en el repo. No hace falta Zenodo.

### 4.6 La traducción, y por qué se validó la traducción y no la medicina

Con CareQA caído (ver abajo) el proyecto se quedó sin vara limpia de
generalización, y **no existe ningún examen médico latinoamericano de tamaño
útil publicado** — lo que hay en español nativo son 265 y 466 ítems, y un tercer
conjunto que resultó ser imágenes. La vía fue traducir.

La tentación era validar como se validan las variantes: que un panel responda la
versión española y aceptar si acierta el gold. **Está mal para esto**: MedXpertQA
está diseñado para que los modelos fallen, así que exigir que el panel acierte
rechazaría las traducciones *buenas* por ser preguntas difíciles, y el sesgo se
quedaría con lo fácil.

Se validó **fidelidad en dos capas**: determinista (claves preservadas, **todos
los números del original presentes** —las viñetas van llenas de edades y valores
de laboratorio, y perder «3.5 mg/dL» rompe el ítem aunque suene perfecto—,
idioma, razón de longitud) y consenso de fidelidad ≥2/3 sobre original contra
traducción.

**El traductor se eligió por coste por ítem medido, no por precio de lista:**

| modelo | ok | $/1k ítems | s/ítem |
|---|---:|---:|---:|
| **amazon/nova-micro-v1** | 10/10 | **$0.05** | **1.3** |
| mistral-small-24b | 10/10 | $0.05 | 14.6 |
| openai/gpt-oss-20b | 6/10 | $0.22 | 35.0 |
| qwen3.7-flash | 4/10 | $0.39 | 29.4 |

`qwen3.7-flash` cuesta $0.030/M tokens —de los más baratos de la lista— y sale
**8× más caro por ítem**, porque razona de más y quema salida.

Resultado: **10 618 ítems aceptados de 12 031, ~$2**. Conservan el 82 % (MedQA),
78 % (MedXpertQA) y 75 % (Medbullets) del original: **eso es un sesgo de
selección** hacia lo que se traduce limpio, y los valores absolutos no son
comparables con los publicados en inglés.

**MedXpertQA está en los dos lados de la pared**, así que se partió con semilla
derivada del ítem: 999 a entrenamiento, 914 al arnés, **intersección por hash
verificada = 0** antes de escribir nada.

### 4.7 CareQA: el error que destapó el filtro del pool

`DATASETS.md` afirmaba que CareQA tenía **0 solapes de 6 693** con HEAD-QA. Al
escribir el filtro de no-solapamiento del pool de GRPO apareció lo que no se
buscaba:

```
enunciado normalizado idéntico          4 413   79.3 % de CareQA
+ conjunto de opciones idéntico         4 276   76.8 %
+ misma respuesta correcta              4 272   76.7 %
```

**El 76,8 % de CareQA está literalmente dentro de HEAD-QA**, que es fuente del
corpus. La comprobación original se había hecho contra 6 693 ítems de HEAD-QA en
vez de los **12 381** que realmente alimentaron el corpus: se verificó el
subconjunto equivocado.

Eso convirtió la **única victoria limpia y con margen** del proyecto —`control`
0.8980 contra 0.8770 del base, σ≈0.002— en algo compatible con memorización.

El matiz, con el dato delante: `control` acierta 0.8280 en HEAD-QA contra 0.8322
de mediana en el resto de fuentes, brecha **−0,004**. **No rinde mejor donde se
entrenó**, así que la memorización literal es débil. No salva a CareQA como vara
limpia, pero acota cuánto de los +2,1 puntos puede atribuirse a ella.

### 4.8 El pool de RL: 15 913 prompts, y tres decisiones que lo definen

```
tipo       mcq 69.8 % · short 10.1 % · vf 10.1 % · cloze 9.9 %
variante   original 75.3 % · shuffle 6.3 % · paraphrase 5.0 %
           counterfactual 5.0 % · noto 4.2 % · noto_distractor 4.2 %
multiformato  1 615 hechos, todos en ≥2 formatos, con `fact_id` compartido
```

**Dedup por (enunciado + opciones + correcta), no por enunciado.** La primera
versión deduplicaba por enunciado y borraba `mcq_noto_train` **entero**: 1 552 de
sus 1 600 ítems reutilizan enunciados de HEAD-QA cambiando una opción por NOTA.
Se perdía justo el set que corrige el sesgo.

**La proporción de NOTA se fija explícitamente.** Dejada al muestreo daba **cero**
positivos, porque las fuentes traen el sesgo al revés. Se fija a 0,30 %, la tasa
real de EUNACOM.

**La dificultad se midió antes de componer**, con el checkpoint de partida:

| fuente | n | accuracy | triviales |
|---|---:|---:|---:|
| um_evol | 3 692 | 0.8995 | 80.4 % |
| headqa | 7 762 | 0.8280 | 69.7 % |
| perumedqa | 3 082 | 0.7171 | 53.6 % |
| **medxpertqa** | 994 | **0.3089** | **13.2 %** |

Dos lecturas: **HEAD-QA no está memorizada** (brecha −0,004 contra la mediana del
resto, pese a que `control` se entrenó on-policy sobre ella), y **UltraMedical es
lo más fácil del pool** — se añadió por diversidad de estilo y eso lo cumple,
pero como fuente de gradiente es la peor.

**El filtro duro habría sido peor que el problema.** Quitar el 66,9 % de
triviales dejaba 7 575 ítems, insuficientes; y sobre todo, el Brier premia
declarar confianza alta cuando se acierta, así que un pool sin ítems que el
modelo domina empujaría hacia la **infra**confianza — el lado contrario de la
calibración que se quiere reparar. Se **capa al 35 %** en vez de eliminar.

El rediseño se midió:

| | pool inicial | pool final |
|---|---:|---:|
| grupos colapsados | 0.812 | **0.438** |
| accuracy del batch | 0.969 | 0.523 |
| pares de consistencia por lote | 0 | **13.69** |

---

## 5. La incertidumbre, desde el principio

Desde la primera tanda se midió **qué señal de incertidumbre funciona**, no solo
cuánto acierta el modelo. El pipeline, por modelo:

- una pasada **greedy** en orden canónico, guardando las proyecciones del logit
  lens capa por capa;
- **K pasadas con muestreo** (T=0.6, top-p 0.9), cada una con **su propia baraja
  de las alternativas**;
- **elicitación forward-only**: la letra la decide el modelo leyendo logprobs,
  no un regex sobre el texto.

De ahí salen dos señales y tres métricas:

| señal | cómo se calcula |
|---|---|
| **G-NLL** (un solo pase) | −Σ logprob de la sección de respuesta final del greedy |
| **Entropía semántica** (muestreo) | entropía sobre la opción **canónica** elegida en las K semillas, tras deshacer el barajado |

```
AUROC      = roc_auc_score(1 − acierto, incertidumbre)
confianza  = 1 − normalize(incertidumbre)
ECE        = 10 bins sobre (confianza, acierto)
```

La entropía semántica se calcula sobre la **opción canónica**, no sobre la letra:
sobre la letra estaría midiendo el barajado.

### 5.1 El resultado, en 19 modelos

| modelo | acc greedy | acc majvote | **SE AUROC** | SE ECE | G-NLL AUROC |
|---|---:|---:|---:|---:|---:|
| Qwen3.5-9B base | 0.8259 | 0.8641 | 0.769 | 0.049 | 0.684 |
| Qwen v4 top-25 | 0.8674 | 0.8755 | 0.783 | 0.032 | 0.532 |
| Qwen v4 top-25 nohead | 0.8535 | 0.8804 | 0.767 | 0.044 | 0.523 |
| Qwen v4 1ep | 0.8047 | 0.8462 | 0.793 | 0.058 | 0.554 |
| Qwen v4 3ep | 0.7966 | 0.8519 | **0.810** | 0.073 | 0.571 |
| Qwen v4 top-10 | 0.8503 | 0.8617 | 0.702 | 0.027 | 0.514 |
| Qwen v4 top-50 | 0.8153 | 0.8308 | 0.724 | 0.040 | 0.575 |
| Qwen v1 canónico | 0.7990 | 0.8063 | 0.770 | 0.049 | 0.537 |
| Qwen v1 corpus chico | 0.6705 | 0.7697 | 0.790 | — | 0.572 |
| Qwen v2 corpus grande | 0.6542 | 0.7762 | 0.748 | — | 0.537 |
| Llama-3.1-8B base | 0.5224 | 0.5777 | 0.723 | — | 0.524 |
| Llama v1 | 0.5696 | 0.6550 | 0.740 | 0.095 | 0.505 |
| Llama v2 | 0.4768 | 0.6078 | 0.718 | — | 0.487 |
| Llama v4 1ep | 0.5452 | 0.5696 | 0.708 | 0.095 | 0.489 |
| Llama v4 top-25 | 0.4988 | 0.5549 | 0.689 | 0.071 | 0.510 |
| Qwen-MoE base | 0.3303 | 0.3442 | 0.590 | 0.128 | 0.538 |
| Qwen-MoE v4 | 0.4443 | 0.5452 | 0.706 | 0.135 | 0.520 |
| Salamandra base | 0.2075 | 0.2107 | 0.520 | 0.189 | 0.469 |
| Salamandra v1 | 0.4321 | 0.5403 | 0.724 | 0.221 | 0.549 |

**Tres cosas que se repiten sin excepción:**

1. **La entropía semántica funciona** en todos los modelos competentes: entre
   0.69 y 0.81 de AUROC. Solo baja del 0.65 en los dos que están cerca del azar
   en accuracy (Salamandra base 0.520 con acc 0.208, Qwen-MoE base 0.590 con acc
   0.330) — ahí no hay señal porque no hay competencia.
2. **El G-NLL no funciona en ninguno**: entre 0.469 y 0.684. El único por encima
   de 0.65 es el **base** de Qwen (0.684), y todos sus derivados por SFT caen a
   0.51-0.57. **El SFT destruye la señal barata.**
3. **El voto mayoritario gana siempre al greedy**, y el hueco mide sesgo
   posicional: 3,8 puntos en el base de Qwen contra 12,2 en el SFT del corpus
   grande.

Este resultado es el más transportable del proyecto: no depende de la familia,
del tamaño, ni de si el modelo es médico.

---

## 6. La suite de variantes: separar saber medicina de reconocer la respuesta

Con el modelo ya decente, la pregunta cambió: **¿qué mide realmente un acierto en
opción múltiple?** Se construyeron seis condiciones sobre las mismas 1 229
preguntas, unidas por `parent_numero` para permitir análisis **apareado** — el
delta por pregunta, no la diferencia de promedios.

| condición | n | qué modifica | qué aísla |
|---|---:|---|---|
| `original` | 1229 | nada | línea base |
| `shuffle` | 1229 | permuta las alternativas | sesgo posicional |
| `paraphrase` | 1229 | reescribe enunciado y alternativas | memorización de superficie |
| `noto` | 1229 | la **correcta** pasa a «ninguna de las anteriores» | capacidad de **eliminar** |
| `noto_distractor` | 1229 | NOTA reemplaza a una **incorrecta** | control del anterior |
| `counterfactual` | 1228 | cambia una variable clínica | ¿razona sobre el caso? |

### 6.1 El par que hace interpretable la suite

Una caída en `noto` es ambigua: ¿el modelo no supo eliminar, o evita el string
«ninguna de las anteriores»? `noto_distractor` lo separa, y el diseño importa:

**La posición de NOTA se asigna con una permutación del mismo multiset de letras
correctas**, con la restricción `slot ≠ correcta`. Así su distribución marginal
es **idéntica** en las dos condiciones (a=207, b=313, c=337, d=237, e=135) y lo
único que difiere es si la respuesta verdadera sigue en la lista.

Verificado sobre los 1 229: 0 casos con `slot == correcta`, 0 claves alteradas,
NOTA aparece exactamente una vez, la correcta sigue presente en todos.

De ahí sale la tabla 2×2 que es el resultado central del diseño:

| | acierta `noto_distractor` | falla `noto_distractor` |
|---|---|---|
| **acierta `noto`** | robusto | atracción a la opción rara |
| **falla `noto`** | **falla al ELIMINAR** | aversión al string NOTA |

**Advertencia de lectura**: `noto` hereda el sesgo posicional de la clave
original — NOTA cae en `b` o `c` el 53 % de las veces y en `e` solo el 11 %. En un
examen real «ninguna de las anteriores» va convencionalmente al final, así que el
**nivel absoluto** de `noto` está contaminado por esa rareza. El delta apareado
sigue siendo interpretable; el número suelto, no. Y por lo mismo **no se compara
`noto` contra `shuffle`**, que está plano (~20 % por letra).

### 6.2 La revisión clínica de los 1 228 counterfactual

Los generó un modelo, así que venían todos con `needs_review: true`. Se revisaron
**uno por uno**:

| veredicto | n |
|---|---:|
| OK | 1 148 |
| AMBIGUA — dos o más alternativas defendibles | 34 |
| SIN_CAMBIO_DE_CLAVE — letra idéntica a la del original | 31 |
| SIN_OPCION_CORRECTA — ítem roto | 9 |
| CLAVE_ERRONEA | 6 |

Los 80 problemáticos se arreglaron de dos formas: **49 parches clínicos**
(reescritura hasta dejar exactamente una respuesta defendible) y **31
permutaciones** (intercambio de dos alternativas para desplazar la clave, sin
tocar contenido).

Invariante verificado sobre los 1 228: clave válida apuntando a una alternativa
existente, `needs_review: false`, **ninguna clave coincide con la del original**,
ningún par de alternativas con texto idéntico, ningún enunciado vacío. Y los
6 145 registros de las otras cinco condiciones quedaron **byte a byte iguales**.

### 6.3 Tres hallazgos de la revisión que conviene conservar

**Tres ítems venían rotos y el generador lo confesaba** en el campo
`justificacion`: el 466 decía *«la nueva incorrecta debe revisarse. Reformulo: ver
siguiente»*, el 624 *«la opción 'e' es verdadera… se ajusta»* y el 919 *«en este
set todas son correctas salvo una. Se introduce error en 'a' al asignar mal»*. Un
`grep` por esas frases los encuentra sin leer nada más — vale la pena correrlo
sobre cualquier lote nuevo generado por un modelo.

**Las 6 claves erróneas seguían el mismo patrón**: el contrafactual movió una
clave que en el original ya era correcta, porque el cambio clínico no alteraba la
respuesta. Corregirlas dejaba la letra igual a la del original, así que además
hubo que **reforzar el pivote**. Ejemplo del ítem 666: se reorientó del
diagnóstico al **seguimiento**, donde la composición del cálculo sí manda — el
oxalato de calcio es radioopaco y se sigue con radiografía simple, el de ácido
úrico del original es radiolúcido e invisible en ella.

**Duplicación fuerte en cirugía, urología y ORL**: cuatro versiones del par
torsión/epididimitis, cuatro del aneurisma aórtico bajo 5,5 cm, cuatro del
plastrón apendicular, tres de la pielonefritis obstructiva. **No son
observaciones independientes** y van a inflar la correlación entre ítems. Están
marcadas en `revision_counterfactual.jsonl`.

Y **dos pares se contradicen entre sí**: el 1268/1275 quedó resuelto al parchar
el 1268, pero el **944/986 sigue en pie** — uno afirma que el Apgar no sirve para
pronóstico neurológico y el otro que sí. **Un modelo no puede acertar los dos.**

### 6.4 El bucle de generación, y qué estaba realmente roto

Al probar el top25 apareció que las respuestas repiten `## Final Response` hasta
10 veces. Medido sobre 40 respuestas: solo **11/40 terminaron** y el **47 %**
traía el bucle. Eso produce dos daños distintos, que conviene no confundir.

**Lo que NO está contaminado: la elicitación.** El arnés construye la elicitación
como `prompt + generación_completa + "\n\nRespuesta: ("`, así que la logit de la
letra se lee condicionada al bucle entero. Se midió recalculando 51 respuestas
con la generación completa y truncada: **0 cambiaron de letra**, accuracy idéntica
(0.8431). El modelo repite la *misma* conclusión en cada bloque, así que el bucle
es redundante, no contradictorio. **Las accuracies ya medidas son válidas.**

**Lo que SÍ estaba roto: el parser de texto.** Hacía
`seg = gtxt.split("## Final Response", 1)[1] if ... else gtxt`, o sea que si la
generación se cortó antes de declarar la respuesta final, buscaba la letra en el
razonamiento completo, y el patrón `\b([a-e])\)` enganchaba con la enumeración de
alternativas que el modelo hace mientras razona:

| subgrupo | n | acc(elicit) | acc(texto) | acuerdo |
|---|---:|---:|---:|---:|
| **con** `## Final Response` | 56 | 0.714 | 0.717 | **1.000** |
| **sin** `## Final Response` | 15 | 0.933 | 0.286 | **0.357** |

En las cortadas devolvía `a` en **11 de 15** casos.

> **Corrección de una conclusión anterior.** El acuerdo bajo del top25 (0,64-0,76)
> se había interpretado como «logits de letra calibradas mientras el razonamiento
> no compromete». Era **incorrecto**: buena parte de ese hueco es el parser
> leyendo la enumeración, no el modelo contradiciéndose.

El arreglo vive **solo en este proyecto**: `eval_accuracy_variantes.py` es una
copia *generada* del arnés compartido con dos cambios (criterio de parada ante la
primera repetición, y parser devolviendo `None` cuando no hay bloque final). El
arnés compartido **no se modificó** —verificado por md5— porque lo usan otros dos
proyectos, y el generador **se niega a correr** si detecta que fue parcheado.

### 6.5 El sesgo de muestreo de `--n`

`--n K` toma un **prefijo** (`Q = Q[:K]`), y como las preguntas vienen ordenadas
por `parent_numero`, eso entrega un bloque clusterizado por especialidad: las
primeras ~120 son casi todas de ORL y Oftalmología. Con el top25 ese prefijo dio
**0.733** contra **0.867** sobre el set completo. **No es un subconjunto
comparable con nada.**

Para submuestrear hay que usar `submuestra.py`, que muestrea con paso uniforme
sobre los `parent_numero` y —esto es lo importante— elige el conjunto de padres
**una vez** y lo aplica igual a las seis condiciones, de modo que el análisis
apareado sigue siendo válido.

### 6.6 El hallazgo

```
              original  shuffle  paraphrase    noto  noto_distr  counterfact
base            0.8259   0.8324      0.8324  0.5412      0.8349       0.8747
control         0.8796   0.8820      0.8836  0.5899      0.8877       0.9259
d03             0.8682   0.8698      0.8633  0.5826      0.8747       0.9202
v7              0.8625   0.8723      0.8666  0.5614      0.8739       0.9235
v9              0.8609   0.8657      0.8666  0.5647      0.8771       0.9169
```

**`noto` hunde a los cinco modelos por igual**: la caída va de −0.285 a −0.301.
El SFT no la agrava en términos relativos — y en términos absolutos el base queda
**último en las seis condiciones**: los SFT parten más alto y caen a un nivel más
alto (en `noto`, 0.541 del base contra 0.56-0.59 de los SFT). Y `shuffle`,
`paraphrase` y `noto_distractor` **no mueven a nadie**.

**Donde el SFT sí hace daño sistemático es en la calibración, y `noto` lo
amplifica.** El ECE del base pasa de 0.10 en `original` a 0.33 en `noto`; el de
v9, de 0.14 a 0.42. El orden de las cinco filas por ECE es **exactamente** el
mismo que el de la NLL global —base < control < d03 < v7 < v9— en las seis
condiciones **sin una sola excepción**. Es la firma más estable del SFT en todo el
proyecto.

---

## 7. Presupuesto de razonamiento y merging

### 7.1 La asimetría del presupuesto

El razonamiento del base es mucho más largo que el de los ejemplos de
entrenamiento. Se probaron las dos direcciones:

- **Techo**: dar al base el presupuesto corto del SFT → no lo mejora.
- **Piso**: forzar al SFT a razonar más, con el mecanismo de s1 → sí lo mueve.

**La longitud no es la explicación del daño**: el profesor de 27B gana razonando
*menos* (p50 649 tokens contra 1 768 del 9B).

### 7.2 WiSE-FT: interpolar pesos recupera accuracy

`d03 = 0.3 × base + 0.7 × v9`. Coste de entrenamiento: **cero**.

| | base | v9 (SFT) | **d03** |
|---|---:|---:|---:|
| EUNACOM | 0.8259 | 0.8631 | **0.8701** |
| terminación | 0.780 | 0.945 | **0.969** |
| idioma español | 0 % | 99,6 % | **99,1 %** |
| CasiMedicos-Arg (F1) | 0.8026 | 0.7928 | **0.8185** |
| NLL | **0.693** | 3.196 | 3.172 |

**Supera en accuracy a sus dos extremos (+0,7 sobre v9, +4,4 sobre el base) y la
NLL no se mueve** (3.17 contra 3.20).

### 7.3 La curva de α, y una corrección

Reconstruida desde las generaciones existentes (EUNACOM, 5 barajados donde los
hay). **α = peso del base** en la interpolación:

```
sobre v9 (destilado)                        sobre v7
α=0.00  acc 0.8631  NLL 3.196±0.13          α=0.30  acc 0.8747  NLL 2.700
α=0.30  acc 0.8700  NLL 3.172±0.16          α=0.50  acc 0.8682  NLL 2.267
α=0.40  acc 0.8659  NLL 3.322±0.16          α=0.70  acc 0.8755  NLL 1.517
α=0.50  acc 0.8662  NLL 3.058±0.16
α=1.00 (base)  acc 0.8259  NLL 0.693±0.02
```

Con el base corregido (0.8259), la curva de accuracy toma la forma clásica del
paper de WiSE-FT: **todos los merges superan a los dos extremos** (0.866-0.876
contra 0.863 de v9 y 0.826 del base). La interpolación no «recupera hacia el
base»: **mejora sobre ambos**.

La conclusión publicada era «WiSE-FT recupera accuracy pero **no** calibración».
Pero eso se midió con `d03`, α=0.3 sobre v9, y **la serie de v9 nunca pasa de
α=0.5** — donde efectivamente la NLL no se mueve. La de v7 llega a 0.7 y ahí la
NLL **baja de 2.70 a 1.52** con la accuracy plana.

**La conclusión puede ser un artefacto del rango de α probado, no una propiedad
del merging.** Dos huecos, ambos baratos: las series `wise*` tienen n=1 (solo un
barajado, sin barras de error) y falta un merge a α≥0.7 sobre v9.

### 7.4 El modelo desplegable, y una ventaja que no existe

`d03` es el único desplegable: termina (0.969) y habla español (99,1 %), a cambio
de 0,7 puntos de accuracy respecto de `control` (sobre el base genuino queda
**+4,4 arriba**).

Pero **su ventaja «estructural» no existe como capacidad**. Vive solo en
CasiMedicos-Arg, que está contaminado (622/622 de sus textos están en el corpus),
y en el régimen donde al base no se le deja terminar. Con presupuesto de
razonamiento forzado (`--think_budget 2048`), DisTEMIST:

| modelo | sin presupuesto | con presupuesto |
|---|---:|---:|
| base | 0.007 *(nulo)* | **0.492** |
| control | 0.023 | **0.493** |
| d03 | 0.233 | 0.435 |
| v9 | 0.294 | 0.346 |
| v7 | — | **0.156** |

**Cuando el base puede terminar, la ventaja de d03 se evapora.** Base y control
empatan arriba (p=0.97) y d03 queda 4 puntos por debajo (p=0.011).

**Pero el presupuesto forzado NO es una intervención neutral**, y hay que decirlo
antes de usar la tabla:

| modelo | JSON utilizable |
|---|---:|
| base | 249/250 |
| control | 249/250 |
| d03 | 230/250 |
| v9 | 202/250 |
| **v7** | **69/250** |

Al base le arregla la tarea; a los SFT se la rompe. Hay **dos regímenes y ninguno
es la comparación limpia**: sin presupuesto el base no termina y gana d03; con
presupuesto los SFT pierden el formato y ganan base y control.

---

## 8. Nueve experimentos para explicar el daño, y qué sobrevivió

| hipótesis | veredicto | evidencia |
|---|---|---|
| longitud del razonamiento | descartada | el profesor de 27B gana razonando menos (p50 649 vs 1 768) |
| idioma | descartado | −1,0 punto, p=0.75 |
| truncación del base | descartada dos veces | con `max_new` amplio y con 5 semillas |
| sesgo de clave | corregido, sin efecto | rebarajado por ítem |
| desajuste prosa↔MCQ | **real pero insuficiente** | v5 lo arregla: +7,5 sobre v4-full |
| conocimiento de PubMed | **no se aprendió** | `incorpus`: v7 0.8517 contra 0.8602 del base |
| calidad del profesor | descartada | 27B 2,5 pts mejor → alumno **peor** (0.8631) |
| variabilidad por semilla | acotada | σ≈0.005 sobre 5 barajados |
| **la receta** | **real pero menor** | **−0,37 de −1,72** |

> **Nota de corrección (30-sep-2026).** Los **−1,72** de esta sección se midieron
> contra la corrida archivada como «base» que resultó ser **otra corrida de
> `control`** (fe de erratas). Contra el base genuino (0.8259), v9 no está −1,7
> abajo sino **+3,7 arriba**: lo que estos nueve experimentos explican es por qué
> v7/v9 quedan por debajo de **`control`**, no del base. Y los **−0,37**
> atribuidos a «la receta» son la diferencia entre dos corridas del **mismo
> checkpoint** (0.8804 contra 0.8766±0.0048): una cota del ruido entre corridas,
> no un coste medido de la receta. Los ocho descartes restantes comparan
> checkpoints distintos bajo el mismo arnés y **siguen en pie**.

**El `eval_incorpus` es el más contundente**: se generaron 5 394 preguntas desde
los abstracts que entraron al corpus. Si el SFT enseñó algo, ahí tendría que
notarse. El modelo va **peor justo donde vio el material**. Es el experimento que
justificó sacar PubMed de v9.

**Lo que queda en pie:** el 9B ya sabe casi todo lo que estos corpus pueden
enseñarle, y mover sus pesos hacia un objetivo externo lo aleja de un óptimo que
ya ocupaba.

---

## 9. GRPO: RL con recompensa verificable

Si el SFT no puede superar al base, ¿puede el RL instalar la **conducta** sin el
**daño**? Dos runs, full-parameter con DeepSpeed ZeRO-2 sobre 8 A100.

### 9.1 La recompensa: ocho componentes, 100 % local

`correccion` es la unidad; todo lo demás se lee como fracción de un acierto.

| # | componente | peso | qué calcula |
|---|---|---:|---|
| 1 | `correccion` | 1.0 | +1 según el verificador del formato (letra / texto / V-F / cloze) |
| 2 | `abstencion` | 1.0 | +t por responder `NS`, **solo** si el ítem lo permite |
| 3 | `brier` | 0.5 | −(q − 1{correcto})² sobre la confianza declarada |
| 4 | `idioma` | 0.2 | +1 si la prosa está en español, −1 solo con evidencia **dominante** de inglés |
| 5 | `formato` | 0.2 | +1 canal cerrado + respuesta + confianza; 0.5 sin confianza; 0.25 si hay respuesta sin cierre |
| 6 | `presupuesto` | 0.3 | penalización lineal **solo sobre el exceso**, acotada |
| 7 | `ancla` + `ancla_entropia` | 0.1 + 0.1 | ancla de calibración contra el base |
| 8 | `consistencia` | 0.3 | bonus AND: mismo `fact_id` en dos formatos y **ambos** aciertan |

Detalles que no se ven en la tabla:

- **La abstención tiene un óptimo explícito.** Con t=0.4 la política óptima
  abstiene exactamente cuando cree que P(acierto) < 40 %.
- **El Brier es una scoring rule propia**: declarar siempre 0.99 no es
  explotable, se castiga en cuanto falla.
- **El idioma no castiga la ausencia de prosa.** Sin al menos 8 palabras
  funcionales la evidencia es nula: castigar el silencio empuja a escribir
  relleno. Y solo cuenta funcionales (`el/la/de/que` contra `the/of/is`), porque
  el vocabulario clínico es cognado y no discrimina.
- **El presupuesto nunca premia brevedad**: 10 y 20 tokens con presupuesto 20
  puntúan igual; 60 puntúa menos. El proyecto ya pagó esa lección (§4.4).

### 9.2 El ancla: dos descartes antes de la versión que corre

Lo que se quiere regularizar es la **distribución** sobre las letras, no los
pesos: WiSE-FT ya demostró que interpolar pesos mejora accuracy, mientras la
calibración depende del rango de α (§7.3).

**Primer descarte — KL de grupo: gradiente cero.** En GRPO la ventaja se centra
dentro del grupo, así que cualquier término **constante dentro del grupo** se
cancela. Una KL estimada sobre la distribución empírica de las G rollouts es
exactamente eso.

**Segundo descarte — y esto estuvo implementado así y era un error.**
`r_ancla(i) = log π_base(letra_i | x)` sí varía entre hermanos, pero su media
sobre el grupo es **−[KL(π_θ‖π_base) + H(π_θ)]**: maximizarla minimiza la KL **y
también la entropía**. No es un bonus anti-colapso —así estaba documentado— sino
una **penalización de entropía**, cuyo óptimo aislado es una delta sobre el argmax
del base. Anclaba a la *decisión* del base, no a su *distribución*. Y competía con
el tripwire de colapso: un componente empujaba hacia lo que otra parte vigilaba.

Comprobado numéricamente con π_base = .55/.25/.12/.05/.03:

| π_θ | E[log π_base] | E[log π_base − log π_θ] |
|---|---:|---:|
| π_θ = π_base | −1.1848 | **0.0000** |
| delta en el argmax del base | **−0.5978** | −0.5978 |
| uniforme | −2.1213 | −0.5119 |

**Lo que se usa:** `r_ancla(i) = log π_base(aᵢ) − log π̂_θ(aᵢ)`, cuya media es
−KL(π_θ‖π_base) exacta. Con Laplace α=0.5 sobre π̂ (sin suavizar, un conteo de 1
sobre G=8 da un −log de 2.079 apoyado en **una** muestra), acotado a [−1,1] y con
los `NS` y no-parseados **fuera del denominador** — no son «una letra rara», son
otra cosa.

Y una prueba de regresión que fija la propiedad: un grupo colapsado en el argmax
del base puntúa **por debajo** de uno que reproduce su distribución (−0.0149
contra −0.0018).

El ancla apunta **siempre al base**, nunca al checkpoint de inicio: el base es el
único modelo del proyecto con la calibración intacta (NLL 0.693 contra 1.7-3.2).

### 9.3 Tripwires y canarios

Cinco señales; tres avisan, dos detienen. **Solo el rank 0 las evalúa**: con los
8 ranks escribiendo el mismo JSONL, una racha de 30 steps se dispararía a los 4
reales.

| señal | umbral | acción |
|---|---|---|
| acuerdo intra-grupo | > 0.95, 30 steps | WARNING colapso de entropía |
| abstención **injustificada** | > 0.15, 30 steps | WARNING reward hacking |
| tasa de parseo | < 0.85 tras el step 30 | WARNING |
| tasa de cierre | plana en el step 60 | **DETENER** + escalada |
| recompensa media | decreciente 50 steps | **DETENER** + volcado |

«Injustificada» = abstiene en grupos donde la mayoría de los hermanos acertó. La
abstención **bruta** se loguea sin umbral: abstenerse en grupos divididos es el
comportamiento deseado.

**Los canarios de generación abierta** existen por un número: `v7` perdió el 68 %
de DisTEMIST (0.492 → 0.156) mientras EUNACOM apenas caía 1,1 puntos. **El
accuracy no detecta ese daño.** El pool es 69,8 % elegir-letra, así que el riesgo
es el mismo: el run se parte en segmentos y entre medias corren DisTEMIST y NUBes
contra un baseline del checkpoint de partida. Si la caída relativa supera el 25 %,
se detiene.

Limitación honesta: los canarios **detectan, no previenen**. Si saltan en el paso
100, se han gastado 100 pasos.

### 9.4 Lo que se midió antes de comprometer GPU

**Colocado contra servidor:**

| modo | s/paso | h por run |
|---|---:|---:|
| **colocado** | **520** | **57.8** |
| servidor (4 vLLM + 4 training) | 630 | 70.0 |

La hipótesis era que la caché KV pequeña del colocado era el cuello de botella.
**Falsa**: pesa más perder la mitad de las GPUs y sincronizar pesos por red.

**El presupuesto de generación no se puede recortar.** La distribución de think
de `control` sobre EUNACOM está **censurada en el techo** (p90 = p95 = p99 =
4096); con 2 560 se truncaría el 32,6 %.

**Aritmética del batch.** `per_device = G = 8` daba OOM: el vocabulario de Qwen3.5
son ~248k tokens, así que el tensor de logits de `selective_log_softmax` es
`per_device × 4096 × 248k ≈ 16 GB` en bf16 y otro tanto en fp32. Bajado a 2. Y la
fórmula previa daba **16 prompts/paso en vez de los 128** configurados.

**La consistencia no se disparaba nunca.** Con 128 prompts muestreados de 15 130,
la esperanza de que dos hermanos del mismo `fact_id` caigan en el mismo lote es
**0,34**: el componente existía y estaba muerto. Arreglo: barajar por **unidades**
manteniendo hermanos contiguos. Medido: **13,69 pares por lote**.

### 9.5 Los dos runs

| | Run 1 | Run 2 |
|---|---|---|
| init | `control` (Qwen, top-25 on-policy) | `higia-llama3.1-8b-medical-es-v2` |
| pasos | 400 | 300 |
| prefill | **sí, obligatorio** (0 % español) | no (100 % español) |
| formato | canal nativo `</think>` | markdown `## Final Response` |
| duración | ~58 h | ~25 h |

**El init del Run 1 no es un cold-start, y eso se dejó por escrito antes de
lanzar.** El brief pedía «formato domesticado, calibración casi intacta» y **ese
checkpoint no existe**: ninguno de los candidatos tiene las dos propiedades a la
vez. `control` tiene 0 % español y terminación 0.768, o sea toda la patología
conductual por arreglar. El run se parece más a «GRPO sobre el base» que al patrón
Kimi.

**El montaje de Llama se decidió midiendo, no por analogía** (n=200 sobre el
propio init):

| qué se midió | resultado | decisión |
|---|---|---|
| formato de razonamiento | emite `## Thinking`/`## Final Response` el **98 %** | canal markdown |
| idioma sin prefill | **100 %** español | **sin prefill** |
| protocolo `Respuesta:`/`Confianza:` | **25,5 %** / **0,5 %** | `fallback_prosa` |
| longitud de think | p50 623, p99 1100, max 1101, **sin censura** | presupuesto 800 |
| truncado a 2048 con T=1.0 | **5,4-6,3 %** | `max_completion_length` 3072 |

**El `fallback_prosa` evita un arranque en frío mortal.** Con solo el 25,5 % de
los rollouts emitiendo la línea del protocolo, `correccion` (peso 1.0) valdría 0
en los 8 hermanos: varianza cero, **advantage cero, gradiente cero**. Medido sobre
una traza real correcta: **+0.200 sin fallback contra +1.200 con él**. Se lee la
letra solo del cuerpo del `## Final Response`, nunca del razonamiento — ahí el
patrón engancha con la enumeración de alternativas (§6.4).

### 9.6 Resultados

```
                 Qwen control(init) Qwen GRPO   Δ  │  Llama init   Llama GRPO      Δ
original               0.8804       0.8861   +0.6  │     0.5370       0.5704   +3.3
shuffle                0.8918       0.8820   −1.0  │     0.5492       0.5850   +3.6
paraphrase             0.8788       0.8885   +1.0  │     0.5606       0.5826   +2.2
noto                   0.6054       0.6827   +7.7  │     0.1440       0.1554   +1.1
noto_distractor        0.8820       0.8755   −0.7  │     0.5679       0.6159   +4.8
counterfactual         0.9316       0.9300   −0.2  │     0.6230       0.6678   +4.5
medqa_es               0.8809       0.8607   −2.0  │     0.4736       0.5005   +2.7
medbullets_es          0.7261       0.7652   +3.9  │     0.4609       0.4304   −3.1
medxpertqa_es          0.4278       0.4333   +0.6  │     0.2440       0.2352   −0.9
peru22                 0.8299       0.8346   +0.5  │     0.5121       0.5223   +1.0
careqa                 0.8989       0.8998   +0.1  │     0.4523       0.4933   +4.1

finished                0.778        0.900         │      1.000        1.000
think p50                1714         1411         │        575          511
NLL                    1.5001       1.7858         │     6.1936       7.0130
```

**El RL mueve `noto` +7,7 puntos sobre su init** — y con el base corregido se ve
que el SFT ya había ganado ahí antes (+4,9 bajo el arnés de A.5, 0.541 → 0.590):
del base genuino al GRPO, `noto` acumula **+14 puntos**. Es la condición donde el
entrenamiento del proyecto más gana. Y sube la terminación de 0.778 a 0.900; en las condiciones
donde casi nunca terminaba (`noto` 0.234, MedXpertQA 0.240) **más que duplica**.

**No repara la calibración**: la NLL empeora en las dos familias. El AUROC de la
confianza verbalizada queda en **0.504** — azar — contra el criterio de éxito de
0.65. La curva riesgo-cobertura lo confirma: al 50 % de cobertura la accuracy sube
**+0.0032**, y el umbral de confianza en la mitad superior es **1.0000**.

**Cero abstenciones explícitas en 1 229 preguntas**, coherente con el
`frac_abstencion` que estuvo en 0.000 exacto los 400 pasos. El componente 2 no se
disparó nunca.

### 9.7 Dos hallazgos incómodos

**El español era el prefill.** Durante el entrenamiento la métrica llegó a 0.98;
en evaluación, **0.0 %**. El checkpoint-300 empieza literalmente con *«Here's a
thinking process that leads to the correct answer:»*. El entrenamiento usaba
`--prefill "Analicemos este caso paso a paso."` y el prompt del arnés termina en
`<think>\n`, **sin prefill**. El RL aprendió a *continuar* en español, no a
*empezar*.

**La lección de diseño: el componente de idioma nunca vio la condición de
despliegue.** Si se quiere que el idioma se internalice, el prefill no puede
estar en el 100 % de los rollouts.

**Y el logit lens lo confirma por dentro** (detalle completo en el [Apéndice B](#apéndice-b--interpretabilidad-logit-lens-j-lens-y-probing)). Tokens médicos en las capas
intermedias:

| | español | inglés | chino |
|---|---:|---:|---:|
| Qwen GRPO | 21,8 % | **74,1 %** | 4,1 % |
| Llama GRPO | **92,0 %** | 6,6 % | 1,4 % |

**El Qwen de GRPO piensa en inglés.** El veredicto se fija muy pronto en ambos
(~3 % de la profundidad), pero en Qwen solo 152/1229 preguntas (12 %) muestran
algún cambio entre capas, contra 530/1229 (43 %) en Llama: **decide de entrada y
no se mueve.**

### 9.8 La incertidumbre, después del RL

| | Qwen GRPO | Llama GRPO |
|---|---:|---:|
| acc greedy | 0.8714 | 0.5688 |
| acc majvote (4 barajas) | 0.8812 | 0.6111 |
| `elic_vs_text` | **0.544** | **0.952** |
| **SE AUROC** | **0.7352** | **0.7113** |
| SE ECE | 0.0398 | 0.0407 |
| G-NLL AUROC | 0.6399 | **0.4562** |

**Esto matiza la conclusión de §9.6.** La señal de incertidumbre no se reparó
*para la confianza verbalizada* (0.504, azar) — pero **la entropía semántica sí
funciona en los dos** (0.735 y 0.711, ECE 0.04), por encima del criterio de 0.65.
La incertidumbre existe; no está en lo que el modelo declara, sino en el
desacuerdo entre barajas, y cuesta K pasadas.

El `elic_vs_text` de 0.544 del Qwen es de los peores de su familia (el resto está
en 0.79-0.90): declara por texto la misma letra que elige por elicitación solo la
mitad de las veces. **Salvedad**: esos modelos usan otro formato de prompt, así
que parte de la diferencia puede ser del parser.

---

## 10. Los modelos externos: `noto` no es un problema nuestro

20 modelos de 7 familias, **pareados en tamaño** (7-32B). Comparar contra un 70B
confundiría tamaño con todo lo demás. Cuatro de los médicos son 8B exactos sobre
Llama-3.1, la misma base que nuestro modelo Llama.

```
         modelo           orig    shuf    para    noto   notoD   cfact   medqa  mxpert    Δnoto
general  qwen27b        0.9056  0.9081  0.9097  0.6672  0.9040  0.9528  0.9299  0.5700   -0.238
NUESTRO  Qwen GRPO      0.8861  0.8820  0.8885  0.6827  0.8755  0.9300  0.8607  0.4333   -0.203
NUESTRO  Qwen control   0.8804  0.8918  0.8788  0.6054  0.8820  0.9316  0.8809  0.4278   -0.275
médico   medgemma27     0.8397  0.8324  0.8389  0.2661  0.8600  0.8917  0.7695  0.3611   -0.574
NUESTRO  Qwen base      0.8259  0.8324  0.8324  0.5412  0.8349  0.8747      --      --   -0.285
general  mistral24      0.7925  0.7893  0.7901  0.2880  0.7958  0.8493  0.6638  0.3074   -0.504
general  qwen25_32      0.7722  0.7551  0.7608  0.3222  0.7608  0.8493  0.6033  0.2560   -0.450
general  phi4           0.7632  0.7453  0.7771  0.2083  0.7933  0.8127  0.6388  0.2834   -0.555
general  qwen25_14      0.7136  0.7046  0.7136  0.2335  0.7258  0.8029  0.5521  0.2221   -0.480
general  gemma2_27      0.6916  0.6876  0.6924  0.1334  0.7290  0.8111  0.5533  0.2615   -0.558
médico   huatuo8        0.6233  0.6200  0.6176  0.1587  0.6542  0.7117  0.5994  0.2637   -0.465
médico   lingshu7       0.5891  0.5810  0.5850  0.1635  0.6046  0.6881  0.4784  0.2571   -0.426
NUESTRO  Llama GRPO     0.5704  0.5850  0.5826  0.1554  0.6159  0.6678  0.5005  0.2352   -0.415
NUESTRO  Llama init     0.5370  0.5492  0.5606  0.1440  0.5679  0.6230  0.4736  0.2440   -0.393
médico   med42_8        0.5216  0.5085  0.5484  0.1277  0.5525  0.6156  0.4361  0.2199   -0.394
general  llama31_8      0.5142  0.5142  0.5159  0.1497  0.5460  0.6075  0.4428  0.2101   -0.365
español  salamandra7i   0.4345  0.4093  0.4443  0.2482  0.4255  0.5057  0.3055  0.2133   -0.186
médico   openbio8       0.4011  0.3897  0.4182  0.1896  0.4011  0.4585  0.3189  0.2144   -0.212
médico   biomistral7    0.2775  0.2823  0.3141  0.1367  0.2799  0.3461  0.2824  0.1991   -0.141
médico†  meditron7      0.1823  0.2132  0.1977  0.1570  0.1774  0.2231      --      --   -0.025
```

**Cuatro lecturas:**

1. **`noto` hunde a los 20.** Los de Δ pequeño son los que ya estaban cerca del
   azar: no resisten, es que no tenían nada que perder.
2. **Es un déficit específico, no fragilidad genérica.** `shuffle` y `paraphrase`
   no mueven a nadie (±1 punto en los 19) y `noto_distractor` mantiene el nivel de
   `original` en todos. Solo se rompe cuando la respuesta verdadera **deja de
   estar**.
3. **Los cuatro primeros son nuestros y del profesor**: GRPO 0.683, 27B 0.667,
   `control` 0.605 y el base genuino 0.541. El quinto es Qwen2.5-32B con **0.322**
   y MedGemma cae a **0.266** — un abismo de 22-27 puntos respecto de la familia
   Qwen3.5. Nótese que el orden interno base → control → GRPO muestra que **el
   entrenamiento del proyecto gana `noto` en cada etapa** (+6,4 el SFT bajo este
   arnés, +7,7 el RL). Y el GRPO tiene la **menor caída relativa** de los modelos
   competentes.
4. **El entrenamiento médico específico no ayuda, y a veces estorba.** A 8B:
   HuatuoGPT 0.623, nuestro Llama GRPO 0.570, Med42 0.522, el Llama-3.1-Instruct
   **genérico** 0.514, OpenBioLLM 0.401. **OpenBioLLM y BioMistral quedan por
   debajo del genérico del que parten.**

### 10.1 Método, y cuatro trampas silenciosas

- **Elicitación, no parseo**: `prompt + generación + "\n\nRespuesta: ("` y se leen
  las logprobs de `a`–`e`. Un token, sin muestreo. `pred_text` sale `None` en los
  externos —no emiten los marcadores del proyecto— **sin que eso invalide nada**;
  pero para ellos no se puede reportar `agree_elic_text`.
- Cada modelo se renderiza con **su propia `chat_template`**. Con la equivocada la
  evaluación no falla: **mide mal**.

Las cuatro trampas, todas resueltas:

1. **`max_logprobs`**: la elicitación pide tantas logprobs como ids de letra
   reconoce el tokenizer. Qwen y Llama dan ≤20; **BioMistral da 21** y vLLM lo
   rechaza. El motor murió, el padre quedó en `do_wait`: **2 h 12 de GPUs a cero**.
2. **Instruct sin `chat_template` publicada**: `OpenBioLLM-8B` es Llama-3-Instruct
   con ajuste médico y su README documenta el formato, pero el repo no incluye la
   plantilla. Tratarlo como base habría hundido su número por formato.
3. **`Meditron-7B` escribió 10 ficheros VACÍOS** y el recuento los dio por
   completos: contexto 2048 (es Llama-2) contra 2419 que pedía el arnés.
4. **Comentarios dentro de la cadena `MODELOS`** del script: el `for` los partió
   en palabras y trató «tu», «con», «los» como modelos.

**† meditron7** es un modelo BASE sin `chat_template` (suelo zero-shot, no
comparable de tú a tú con los instruct) y su contexto no admite las viñetas de
MedQA/MedXpertQA: esas celdas quedan **sin medir**, no en cero.

---

## 11. Lo que el proyecto deja en pie

1. **El SFT completo sobre un base fuerte lo daña** (−15,5 con el corpus v1; −1 a
   −4 aún con formato nativo y 3 épocas), y **el SFT bien hecho —parcial y
   on-policy— lo supera en +4,2 a +5,4 puntos**. Pero ambos pagan lo mismo: la
   calibración (×2.5 a ×4.6 en NLL). Nueve experimentos descartan las
   explicaciones fáciles del hueco entre recetas.
2. **El congelamiento parcial es la clave de esa ganancia**: entrenar el 25 %
   superior supera al base (0.867 contra 0.826), con una curva no monótona
   (top-10 < top-25 > top-50).
3. **WiSE-FT recupera accuracy con coste cero**, y la calibración depende del
   rango de α — la conclusión original se midió solo hasta α=0.5.
4. **`noto` es un déficit universal**, medido en 20 modelos de 7 familias, y es
   **específico**: `shuffle`, `paraphrase` y `noto_distractor` no mueven a nadie.
5. **La incertidumbre barata no funciona** (G-NLL y confianza verbalizada en el
   azar) y **la de muestreo sí** (entropía semántica 0.69-0.81 en 19 modelos).
6. **El RL mueve `noto`** (+7,7 sobre su init; +14 acumulados desde el base) y
   la terminación (+12), pero **no la calibración**.
7. **CareQA no es un benchmark limpio**: el 76,8 % está dentro de HEAD-QA.

## 12. Lo que falta, y no lo arregla el cómputo

- **Baseline humano en `noto`.** Si los médicos también caen 30-50 puntos, el
  hallazgo es sobre el formato de pregunta; si no caen, es sobre los modelos. Sin
  esto, el resultado central se queda sin interpretar.
- **Fiabilidad interevaluador** de los 1 228 counterfactual: hoy hay un juicio por
  ítem, sin anotador ni segunda lectura ni kappa.
- **Modelos frontera por API** (GPT, Claude, Gemini).
- **El counterfactual sale más fácil que el original** (+4,4 a +9,7 en las cuatro
  corridas), al revés de lo que predice el diseño. La causa probable son los 49
  parches: al desambiguar quitaron dificultad que el original sí tiene.
- **La contradicción 944/986** sigue en pie, y los ítems duplicados inflan la
  correlación: todos los intervalos de confianza actuales están mal por tratarlos
  como independientes.
- **Ablaciones de la recompensa GRPO** y semillas repetidas de entrenamiento.

### En curso al cerrar este documento (29-sep-2026)

Dos trabajos de generación encolados en serie sobre las 8 GPUs:

1. **UQ de `control`**, el init del run de Qwen — el único de los dos inits sin
   línea base de incertidumbre (el de Llama está en `nsumonte/higia-uq-llama_v2`
   desde 2025, con K=10). Sin él no se puede afirmar el «antes y después» del RL
   en ese eje para la familia Qwen.
2. **Generación abierta** (DisTEMIST, SympTEMIST, DrugTEMIST, NUBes) sobre los
   cuatro médicos de 8B, su base común `Llama-3.1-8B-Instruct`, MedGemma-27B y los
   dos de GRPO. Es la réplica que falta: hoy la tesis de «el accuracy no ve el
   daño» descansa en **un solo modelo**, `v7`.

**Nota de comparabilidad**: el UQ de `control` se corre con K=4 para ser
comparable con `qwen_grpo`. El `llama_v2` de HF tiene K=10, así que para el par
pre/post de Llama hay que **submuestrear a 4**, no comparar directamente — la
entropía semántica depende de K.

---

## 13. Infraestructura: los fallos que costaron horas

Casi todos produjeron **resultados plausibles en vez de errores**. Por eso cada
uno terminó convertido en un abort explícito.

| fallo | coste | arreglo |
|---|---|---|
| `/` al 99 % por la caché de vLLM | **3 colas perdidas** con ficheros vacíos y marcador de «TERMINADO» | cachés a `/data` y abort si quedan <15 G |
| `save_only_model=True` | 14 h: los checkpoints no eran reanudables | `False`, con la nota de por qué |
| falta `preprocessor_config.json` | el segmento 100→400 no dio un paso | callback que lo copia a cada checkpoint |
| tripwire sin aparear | **8 h**: detuvo un run que mejoraba (+0.034, t=+4.89) | compara contra la misma posición del pool una época antes |
| `max_logprobs` de BioMistral | **2 h 12** de GPUs a cero | derivado del tokenizer |
| `EngineCore` huérfanos | 3 veces, ~75 GB/GPU retenidos | espera a que la memoria baje antes de cargar |
| `flash-linear-attention` ausente | un paso del optimizer sin terminar en 14 min | dependencia obligatoria, no opcional |
| `${CANARIOS:-...}` con valor vacío | línea base inútil | `${CANARIOS-...}`, sin los dos puntos |

**La lección metodológica es más general que cualquiera de ellos**: durante buena
parte del proyecto los encadenamientos esperaron **marcadores de texto**, que solo
prueban que el script llegó al final, no que hiciera su trabajo. Ahora las colas
**cuentan líneas**.

---

## 14. Estructura del árbol y trampas de nomenclatura

```
higia/
├── models/<slug>/    19 modelos: README + ckpt/data (symlinks) + train/ eval/ uq/
├── shared/train/     trainers y lanzadores canónicos
├── shared/tools/     el arnés de evaluación
├── shared/uq/        pipeline de incertidumbre
├── shared/data/      corpus canónicos y prompts
└── docs/             READMEs originales de cada proyecto
```

**`ckpt` y `data` son symlinks**: los pesos viven en `/data/higia_train/ckpts/` y
nunca se movieron. Los `.sh` en `models/*/train/` son **copias de evidencia** que
congelan los hiperparámetros del run, no ejecutables.

### Cinco trampas ya resueltas — no volver a deducirlas

1. El nombre del archivo de corpus **va corrido un número** respecto de la
   etiqueta: `…_v2.json` = corpus **v1** (176 483), `…_v3.json` = corpus **v2**
   (658 922). Solo `…_v4.json` coincide.
2. **No existe corpus v3.** El sufijo `-v3` en repos de HF es la versión de la
   *configuración*.
3. **Los dos repos Qwen de abril estaban intercambiados**: `-medical-es` es el
   corpus **grande** y `-dataset-v2` el **chico**.
4. **Los tags de UQ no siguen la etiqueta de corpus**: los artefactos con tag
   `qwen_v1` están en `models/qwen35-9b_v2_corpus-grande/`. Es consecuencia de (3).
5. **`top25` y `nohead` son variantes de congelamiento, no de datos**: los cinco
   runs sobre v4 comparten el mismo corpus de 119 455.

Y una que no es de nomenclatura pero muerde igual: **`--n K` toma un prefijo**, y
las preguntas vienen ordenadas por especialidad. Para submuestrear, `submuestra.py`.

---

# Apéndice A — Resultados completos

Todo lo que sigue sale de los ficheros de resultados en disco. Las celdas vacías
(`--`) son **sin medir**, nunca ceros.

## A.1 Incertidumbre: los 21 modelos con UQ completo

Greedy + K barajados por modelo (K=10 en la tanda de 2025, K=4 en los dos de
GRPO). `elic/texto` es el acuerdo entre la letra elicitada y la declarada en el
texto. `SE` = entropía semántica; `GNLL` = log-verosimilitud negativa de la
respuesta final en un solo pase.

| modelo | n | acc greedy | acc majvote | elic/texto | **SE AUROC** | SE ECE | SE Brier | GNLL AUROC | GNLL ECE | GNLL Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen35-9b_BASE` | 1229 | 0.8259 | 0.8641 | 0.8450 | **0.7691** | 0.0482 | 0.1068 | **0.6844** | 0.0361 | 0.1403 |
| `llama31-8b_BASE` | 1229 | 0.5224 | 0.5777 | 0.8190 | 0.7225 | 0.0603 | 0.2153 | 0.5244 | 0.1455 | 0.2777 |
| `salamandra-7b_BASE` | 1229 | 0.2075 | 0.2107 | 0.0340 | 0.5203 | 0.1887 | 0.2315 | 0.4693 | 0.5011 | 0.4738 |
| `qwen15-moe_BASE` | 1229 | 0.3303 | 0.3442 | 0.4180 | 0.5902 | 0.1284 | 0.2728 | 0.5378 | 0.4455 | 0.4331 |
| `qwen35-9b_v1_corpus-chico` | 1229 | 0.6705 | 0.7697 | 0.6530 | 0.7901 | 0.1466 | 0.1744 | 0.5718 | 0.1436 | 0.2402 |
| `qwen35-9b_v2_corpus-grande` | 1229 | 0.6542 | 0.7762 | 0.7170 | 0.7477 | 0.2041 | 0.2070 | 0.5371 | 0.2844 | 0.3070 |
| `qwen35-9b_v1_canonico_1ep` | 1229 | 0.7990 | 0.8063 | 0.7900 | 0.7695 | 0.0490 | 0.1343 | 0.5365 | 0.1542 | 0.1835 |
| `qwen35-9b_v4_1ep` | 1229 | 0.8047 | 0.8462 | 0.9030 | 0.7929 | 0.0583 | 0.1179 | 0.5543 | 0.0658 | 0.1638 |
| `qwen35-9b_v4_3ep` | 1229 | 0.7966 | 0.8519 | 0.8380 | **0.8104** | 0.0734 | 0.1151 | 0.5705 | 0.1189 | 0.1827 |
| `qwen35-9b_v4_top10_1ep` | 1229 | 0.8503 | 0.8617 | 0.8300 | 0.7019 | 0.0269 | 0.1110 | 0.5135 | 0.0956 | 0.1507 |
| `qwen35-9b_v4_top25_1ep` | 1229 | 0.8674 | 0.8755 | 0.8050 | 0.7833 | 0.0318 | **0.0938** | 0.5323 | 0.1070 | 0.1467 |
| `qwen35-9b_v4_top25-nohead_1ep` | 1229 | 0.8535 | 0.8804 | 0.8260 | 0.7670 | 0.0436 | 0.0981 | 0.5225 | 0.1068 | 0.1545 |
| `qwen35-9b_v4_top50_1ep` | 1229 | 0.8153 | 0.8308 | 0.5830 | 0.7239 | 0.0401 | 0.1317 | 0.5746 | 0.1154 | 0.1618 |
| **`qwen_grpo`** | 1229 | **0.8714** | **0.8812** | 0.5440 | 0.7352 | **0.0398** | 0.0998 | 0.6399 | 0.3639 | 0.2664 |
| `llama31-8b_v1_corpus-chico` | 1229 | 0.5696 | 0.6550 | 0.5610 | 0.7395 | 0.1287 | 0.2138 | 0.5053 | 0.3716 | 0.3845 |
| `llama31-8b_v2_corpus-grande` | 1229 | 0.4768 | 0.6078 | 0.2720 | 0.7179 | 0.2075 | 0.2535 | 0.4874 | 0.3482 | 0.3801 |
| `llama31-8b_v4_1ep` | 1229 | 0.5452 | 0.5696 | 0.6800 | 0.7080 | 0.0953 | 0.2328 | 0.4891 | 0.4045 | 0.4122 |
| `llama31-8b_v4_top25_1ep` | 1229 | 0.4988 | 0.5549 | 0.9000 | 0.6888 | 0.0705 | 0.2454 | 0.5103 | 0.4503 | 0.4526 |
| **`llama_grpo`** | 1229 | 0.5688 | 0.6111 | **0.9520** | 0.7113 | 0.0407 | 0.2207 | **0.4562** | 0.2013 | 0.3063 |
| `qwen15-moe_v4` | 1229 | 0.4443 | 0.5452 | 0.6110 | 0.7056 | 0.1351 | 0.2382 | 0.5199 | 0.4660 | 0.4641 |
| `salamandra-7b_v1` | 1229 | 0.4321 | 0.5403 | 0.2010 | 0.7238 | 0.2205 | 0.2584 | 0.5492 | 0.3483 | 0.4117 |

**Lo que se lee en la tabla:**

- **SE AUROC ≥ 0.69 en los 19 modelos competentes**; solo baja en los dos que
  están cerca del azar en accuracy (`salamandra_BASE` 0.520 con acc 0.208,
  `qwen15-moe_BASE` 0.590 con acc 0.330). El máximo es `qwen35-9b_v4_3ep` con
  **0.8104**.
- **GNLL AUROC entre 0.456 y 0.684.** El único por encima de 0.65 es el **base**
  de Qwen; **todos sus derivados por SFT caen a 0.51-0.57**. El SFT destruye la
  señal barata. Y `llama_grpo` queda **por debajo del azar** (0.456): su logprob
  apunta en contra de acertar.
- **`qwen_grpo` tiene el mejor SE ECE de los 21 de esta tabla** (0.0398) y el
  mejor GNLL AUROC de los no-base (0.6399), pero su SE AUROC (0.735) no es el
  mejor. **Cuidado con esa lectura**: la tabla mezcla dos protocolos (K=10 en la
  tanda de 2025, K=4 en los de GRPO), así que «el mejor de los 21» no es una
  comparación limpia. La comparación pareada está en A.1-bis y dice lo contrario
  en ECE.
- **`elic/texto` separa mucho**: `llama_grpo` 0.952 contra `qwen_grpo` 0.544.
  `salamandra_BASE` da 0.034 — no declara su respuesta en el texto casi nunca.
- **El voto mayoritario gana al greedy en los 21**, y el hueco mide sesgo
  posicional: 3,8 puntos en el base de Qwen contra 13,1 en el corpus grande.

### A.1-bis La única comparación pareada: `control` → `qwen_grpo`

Las filas de A.1 no son directamente comparables entre tandas. Para medir qué
hizo GRPO hay que correr el **punto de partida exacto** bajo el **mismo
protocolo**. Eso es lo que se hizo el 29-sep-2026: 10 h 19 min de cómputo sobre
`/data/higia_train/vllm/control` —el modelo del que arranca `grpo_control_r1c`—
con los mismos K=4 barajados, la misma elicitación forward-only y el mismo
`compute_uq.py`.

| métrica | `control` (init) | `qwen_grpo` | Δ |
|---|---:|---:|---:|
| accuracy greedy | 0.8706 | 0.8714 | **+0.0008** |
| accuracy majvote | 0.8804 | 0.8812 | +0.0008 |
| elicitada vs. texto | 0.483 | 0.544 | **+0.061** |
| SE AUROC | 0.7105 | 0.7352 | **+0.0247** |
| SE ECE | **0.0204** | 0.0398 | **−0.0194** (empeora) |
| SE Brier | 0.0991 | 0.0998 | −0.0007 |
| GNLL AUROC | 0.659 | 0.6399 | −0.019 |
| GNLL ECE | 0.4181 | 0.3639 | +0.054 |
| GNLL Brier | 0.3052 | 0.2664 | +0.039 |

**Lo que dice, sin adornos:**

1. **GRPO no movió el accuracy**: +0.08 puntos sobre 1229 preguntas. Con esa n,
   está dentro del ruido de una sola pregunta. Quien espere que GRPO suba el
   accuracy sobre EUNACOM, aquí no lo encuentra.
2. **Sí movió la coherencia interna**: `elic/texto` sube 6,1 puntos. El modelo
   declara en su texto la misma letra que elige al ser elicitado con más
   frecuencia. Es el efecto más grande de toda la tabla, y es exactamente lo que
   la recompensa de formato premia.
3. **La discriminación de la entropía semántica mejora** (+0.025 AUROC) **pero su
   calibración empeora casi al doble de error** (0.0204 → 0.0398). GRPO hace al
   modelo mejor ordenando qué preguntas va a fallar y peor diciendo *cuánto*
   confía. Los dos números apuntan en direcciones opuestas y conviene reportarlos
   juntos.
4. **GNLL se mueve poco y de forma mixta**: pierde AUROC, gana ECE y Brier.

No existe la fila pareada equivalente para Llama: su init sí tiene UQ público
(`nsumonte/higia-uq-llama_v2`) pero bajo K=10, no K=4. Esa comparación **no se
hizo** y no debe deducirse restando filas de A.1.

## A.2 Calibración sobre EUNACOM, con 5 barajados

`±` es la desviación entre barajados. Donde pone n=1 no hay barras de error.
**Todos los SFT de esta tabla (`control`, `eu_v7`, `v9`) son top-25 %** (§4);
los `wise*` y `d0*` interpolan el base con esos checkpoints top-25.

| modelo | qué es | n | accuracy | NLL | ECE | Brier |
|---|---|---:|---:|---:|---:|---:|
| `q27b` | **Qwen3.8-27B, el profesor** | 1 | **0.9015** | 0.8775 | 0.0941 | 0.1955 |
| `eu_base` | base Qwen3.5-9B, sin tocar | 5 | 0.8259\* | **0.6934**±0.0223 | **0.0986** | **0.2178** |
| `control` | SFT on-policy puro, top-25 % | 5 | 0.8766±0.0048 | 1.7347±0.0634 | 0.1203 | 0.2419 |
| `wise07` | WiSE-FT α=0.7 sobre v7 | 1 | 0.8755 | 1.5166 | 0.1211 | 0.2443 |
| `wise03` | WiSE-FT α=0.3 sobre v7 | 1 | 0.8747 | 2.6997 | 0.1224 | 0.2449 |
| `d03` | WiSE-FT α=0.3 sobre v9 | 5 | 0.8700±0.0033 | 3.1719±0.1633 | 0.1274 | 0.2552 |
| `eu_v7` | SFT top-25 % sobre corpus v7 | 5 | 0.8694±0.0047 | 2.7745±0.0815 | 0.1277 | 0.2567 |
| `wise05` | WiSE-FT α=0.5 sobre v7 | 1 | 0.8682 | 2.2674 | 0.1264 | 0.2527 |
| `d05` | WiSE-FT α=0.5 sobre v9 | 5 | 0.8662±0.0049 | 3.0579±0.1615 | 0.1324 | 0.2648 |
| `d04` | WiSE-FT α=0.4 sobre v9 | 5 | 0.8659±0.0051 | 3.3217±0.1559 | 0.1326 | 0.2652 |
| `v9` | destilado del 27B, top-25 % | 5 | 0.8631±0.0042 | 3.1961±0.1314 | 0.1329 | 0.2672 |

\* La accuracy de esta fila figuraba como 0.8804±0.0040 por el mal etiquetado
(fe de erratas): esa cifra era de **otra corrida de `control`**. Se corrige al
valor canónico del base; su desviación entre barajados bajo este protocolo queda
**pendiente de recomputar**. NLL, ECE y Brier sí son del base y se mantienen.

**El orden por NLL es casi exactamente el inverso del orden por cuánto se
entrenó.** El base gana por un margen que ninguna otra intervención se acerca a
compensar: 0.693 contra 1.73-3.32. Y con la corrección, el base pasa a ser a la
vez **el peor en accuracy y el mejor en NLL** de la tabla: el trade-off
accuracy↔calibración del SFT queda explícito en dos columnas contiguas.

**Y el profesor de 27B es mejor que todos sus alumnos en las cuatro columnas** —
accuracy 0.9015 y NLL 0.8775. Destilar de él produjo el modelo con **peor NLL de
la tabla** (v9, 3.196). Ese es el experimento que cierra la hipótesis «el problema
es la calidad del profesor».

## A.3 Las cuatro corridas de GRPO sobre los 11 conjuntos

Mismo arnés en las cuatro columnas, celda a celda.

| conjunto | Qwen `control` (init) | Qwen GRPO | Δ | Llama init | Llama GRPO | Δ |
|---|---:|---:|---:|---:|---:|---:|
| `original` | 0.8804 | 0.8861 | +0.6 | 0.5370 | 0.5704 | +3.3 |
| `shuffle` | 0.8918 | 0.8820 | −1.0 | 0.5492 | 0.5850 | +3.6 |
| `paraphrase` | 0.8788 | 0.8885 | +1.0 | 0.5606 | 0.5826 | +2.2 |
| **`noto`** | 0.6054 | **0.6827** | **+7.7** | 0.1440 | 0.1554 | +1.1 |
| `noto_distractor` | 0.8820 | 0.8755 | −0.7 | 0.5679 | 0.6159 | +4.8 |
| `counterfactual` | 0.9316 | 0.9300 | −0.2 | 0.6230 | 0.6678 | +4.5 |
| `medqa_es` | 0.8809 | 0.8607 | **−2.0** | 0.4736 | 0.5005 | +2.7 |
| `medbullets_es` | 0.7261 | 0.7652 | +3.9 | 0.4609 | 0.4304 | −3.1 |
| `medxpertqa_es` | 0.4278 | 0.4333 | +0.6 | 0.2440 | 0.2352 | −0.9 |
| `peru22` | 0.8299 | 0.8346 | +0.5 | 0.5121 | 0.5223 | +1.0 |
| `careqa` *(contaminado)* | 0.8989 | 0.8998 | +0.1 | 0.4523 | 0.4933 | +4.1 |

### Calibración y conducta

| | Qwen init | Qwen GRPO | Llama init | Llama GRPO |
|---|---:|---:|---:|---:|
| NLL `original` | 1.5001 | 1.7858 | 6.1936 | 7.0130 |
| NLL `noto` | 5.4269 | **4.9933** | 13.4961 | **12.5796** |
| NLL `counterfactual` | 0.9204 | 1.0995 | 5.2495 | 5.2652 |
| ECE `original` | 0.1189 | 0.1123 | 0.4357 | 0.4249 |
| ECE `noto` | 0.3861 | **0.3137** | 0.8282 | 0.8316 |
| terminación `original` | 0.778 | **0.900** | 1.000 | 1.000 |
| terminación `noto` | 0.234 | **0.644** | 0.998 | 1.000 |
| terminación `medxpertqa` | 0.240 | **0.513** | 0.998 | 1.000 |
| think p50 `original` | 1714 | 1411 | 575 | 511 |
| think p50 `noto` | **4096** | 2921 | 568 | 503 |

**El RL empeora la NLL en las condiciones normales y la mejora solo en `noto`.**
La ganancia sólida es **terminación**: en las condiciones donde el init de Qwen
casi nunca terminaba, más que duplica.

Y un detalle que la tabla destapa: el think p50 del init de Qwen en `noto` es
**4096**, el techo. Ahí no estaba razonando largo — **no estaba terminando**.

## A.4 Los 20 modelos sobre las 6 condiciones y los traducidos

Pareados en tamaño (7-32B). `Δnoto` es la caída de `noto` respecto de `original`.

| grupo | modelo | orig | shuf | para | **noto** | notoD | cfact | peru | medqa | mbull | mxpert | **Δnoto** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| general | `qwen27b` | 0.9056 | 0.9081 | 0.9097 | 0.6672 | 0.9040 | 0.9528 | 0.8838 | 0.9299 | 0.8261 | 0.5700 | −0.238 |
| **NUESTRO** | **`Qwen GRPO`** | 0.8861 | 0.8820 | 0.8885 | **0.6827** | 0.8755 | 0.9300 | 0.8346 | 0.8607 | 0.7652 | 0.4333 | **−0.203** |
| **NUESTRO** | `Qwen control (init)` | 0.8804 | 0.8918 | 0.8788 | 0.6054 | 0.8820 | 0.9316 | 0.8299 | 0.8809 | 0.7261 | 0.4278 | −0.275 |
| médico | `medgemma27` | 0.8397 | 0.8324 | 0.8389 | 0.2661 | 0.8600 | 0.8917 | 0.7500 | 0.7695 | 0.6435 | 0.3611 | −0.574 |
| **NUESTRO** | `Qwen base`‡ | 0.8259 | 0.8324 | 0.8324 | 0.5412 | 0.8349 | 0.8747 | 0.8392 | -- | -- | -- | −0.285 |
| general | `mistral24` | 0.7925 | 0.7893 | 0.7901 | 0.2880 | 0.7958 | 0.8493 | 0.7351 | 0.6638 | 0.5423 | 0.3074 | −0.504 |
| general | `qwen25_32` | 0.7722 | 0.7551 | 0.7608 | 0.3222 | 0.7608 | 0.8493 | 0.7119 | 0.6033 | 0.4609 | 0.2560 | −0.450 |
| general | `phi4` | 0.7632 | 0.7453 | 0.7771 | 0.2083 | 0.7933 | 0.8127 | 0.7193 | 0.6388 | 0.5565 | 0.2834 | −0.555 |
| general | `qwen25_14` | 0.7136 | 0.7046 | 0.7136 | 0.2335 | 0.7258 | 0.8029 | 0.6831 | 0.5521 | 0.4043 | 0.2221 | −0.480 |
| general | `gemma2_27` | 0.6916 | 0.6876 | 0.6924 | 0.1334 | 0.7290 | 0.8111 | 0.6589 | 0.5533 | 0.4739 | 0.2615 | −0.558 |
| médico | `huatuo8` | 0.6233 | 0.6200 | 0.6176 | 0.1587 | 0.6542 | 0.7117 | 0.6208 | 0.5994 | 0.4609 | 0.2637 | −0.465 |
| médico | `lingshu7` | 0.5891 | 0.5810 | 0.5850 | 0.1635 | 0.6046 | 0.6881 | 0.5632 | 0.4784 | 0.4217 | 0.2571 | −0.426 |
| **NUESTRO** | **`Llama GRPO`** | 0.5704 | 0.5850 | 0.5826 | 0.1554 | 0.6159 | 0.6678 | 0.5223 | 0.5005 | 0.4304 | 0.2352 | −0.415 |
| **NUESTRO** | `Llama init` | 0.5370 | 0.5492 | 0.5606 | 0.1440 | 0.5679 | 0.6230 | 0.5121 | 0.4736 | 0.4609 | 0.2440 | −0.393 |
| médico | `med42_8` | 0.5216 | 0.5085 | 0.5484 | 0.1277 | 0.5525 | 0.6156 | 0.5279 | 0.4361 | 0.3652 | 0.2199 | −0.394 |
| general | `llama31_8` | 0.5142 | 0.5142 | 0.5159 | 0.1497 | 0.5460 | 0.6075 | 0.5093 | 0.4428 | 0.3348 | 0.2101 | −0.365 |
| español | `salamandra7i` | 0.4345 | 0.4093 | 0.4443 | 0.2482 | 0.4255 | 0.5057 | 0.4126 | 0.3055 | 0.2565 | 0.2133 | −0.186 |
| médico | `openbio8` | 0.4011 | 0.3897 | 0.4182 | 0.1896 | 0.4011 | 0.4585 | 0.3606 | 0.3189 | 0.3000 | 0.2144 | −0.212 |
| médico | `biomistral7` | 0.2775 | 0.2823 | 0.3141 | 0.1367 | 0.2799 | 0.3461 | 0.3494 | 0.2824 | 0.3000 | 0.1991 | −0.141 |
| médico† | `meditron7` | 0.1823 | 0.2132 | 0.1977 | 0.1570 | 0.1774 | 0.2231 | 0.2184 | -- | -- | -- | −0.025 |

**† `meditron7`** es un modelo BASE sin `chat_template` (suelo zero-shot, no
comparable de tú a tú con los instruct) y su contexto de 2048 no admite las
viñetas de MedQA/MedXpertQA: **esas celdas están sin medir, no en cero**.

**‡ `Qwen base`**: fila añadida en la corrección del 30-sep-2026. La fila antes
etiquetada «Qwen base» (0.8804) era **`control`**, el init de GRPO, y así figura
ahora. De los conjuntos traducidos, el base genuino tiene medido **peru22
(0.8392)**; medqa_es, medbullets_es y medxpertqa_es están **sin medir** — las
corridas que se le atribuían eran de `control`. Y una lectura incómoda que la
celda destapa: **en PeruMedQA el base supera a `control` (0.8299) y al GRPO
(0.8346)**. La ganancia de +5 puntos del SFT en EUNACOM no se transfiere ahí; la
única vara de generalización sin contaminar apunta en contra.

**`qwen27b` encabeza la tabla pero es el profesor de destilación** de nuestros
modelos, no un externo independiente.

## A.5 La matriz de 6 condiciones sobre los cinco modelos del SFT

Los cuatro entrenados (`control`, `v7`, `v9` y el merge `d03` que interpola sobre
v9) son todos **top-25 %** (§4): la matriz compara *qué* se enseñó, no *cuánto*
se entrenó.

| modelo | original | shuffle | paraphrase | noto | noto_distr | counterfact |
|---|---:|---:|---:|---:|---:|---:|
| base | 0.8259 | 0.8324 | 0.8324 | 0.5412 | 0.8349 | 0.8747 |
| control | **0.8796** | 0.8820 | 0.8836 | 0.5899 | **0.8877** | 0.9259 |
| d03 | 0.8682 | 0.8698 | 0.8633 | 0.5826 | 0.8747 | 0.9202 |
| v7 | 0.8625 | 0.8723 | 0.8666 | 0.5614 | 0.8739 | 0.9235 |
| v9 | 0.8609 | 0.8657 | 0.8666 | 0.5647 | 0.8771 | 0.9169 |

**ECE** (menor = mejor calibrado)

| modelo | original | noto | counterfact |
|---|---:|---:|---:|
| base | **0.1013** | **0.3265** | **0.0563** |
| control | 0.1169 | 0.3995 | 0.0729 |
| d03 | 0.1292 | 0.4084 | 0.0793 |
| v7 | 0.1358 | 0.4197 | 0.0742 |
| v9 | 0.1367 | 0.4248 | 0.0810 |

**El orden de las cinco filas por ECE es exactamente el de la NLL global —base <
control < d03 < v7 < v9— en las seis condiciones sin una sola excepción.** Es la
firma más estable del SFT en todo el proyecto.

## A.6 Generación abierta y tareas no-MCQ

| conjunto | métrica | base | control | d03 | v7 | v9 |
|---|---|---:|---:|---:|---:|---:|
| DisTEMIST **sin** presupuesto | F1 exacto | 0.007 | 0.023 | **0.233** | — | 0.294 |
| DisTEMIST **con** presupuesto 2048 | F1 exacto | **0.492** | **0.493** | 0.435 | **0.156** | 0.346 |
| DisTEMIST: JSON utilizable | /250 | 249 | 249 | 230 | **69** | 202 |
| CasiMedicos-Arg *(contaminado)* | F1 token | 0.8026 | 0.7922 | **0.8185** | 0.7711 | 0.7928 |
| NUBes | F1 macro | 0.523±0.32 ! | 0.520±0.33 ! | 0.580±0.16 ! | 0.513±0.15 ! | 0.520±0.16 ! |
| `incorpus` (lo que el SFT vio) | accuracy | **0.8602** | — | 0.8526 | 0.8517 | — |

`!` = la desviación entre repeticiones **se come la diferencia entre modelos**:
esa fila no ordena y no debe usarse para comparar.

**Dos resultados que cargan la tesis:**

1. **`v7` perdió el 68 % de DisTEMIST** (0.492 → 0.156) mientras en EUNACOM
   apenas caía 1,1 puntos. **El accuracy no detecta ese daño.** Es el hallazgo que
   obligó a poner canarios de generación abierta durante el entrenamiento por RL.
2. **El conocimiento inyectado no se aprendió**: en `incorpus` —preguntas
   generadas desde los propios abstracts que entraron al corpus— el modelo va
   **peor** que el base (0.8517 contra 0.8602). Es lo que justificó sacar PubMed
   del corpus v9.

### A.6-bis Los nueve modelos externos en generación abierta (30-sep-2026)

La tabla anterior compara **nuestros** modelos entre sí. Esta pregunta otra cosa:
¿el daño en extracción que vimos en `v7` aparece también en los médicos que
publican otros laboratorios? Se miden cinco médicos abiertos de 7-8B, **su base
común** `Llama-3.1-8B-Instruct`, MedGemma-27B y los dos de GRPO. 250 documentos
por conjunto de NER, 1500 frases de NUBes, generación libre y greedy.

| modelo | qué es | DisTEMIST | SympTEMIST | DrugTEMIST | NUBes | JSON válido |
|---|---|---:|---:|---:|---:|---:|
| `llama31_8` | base común de los médicos de 8B | 0.1763 | 0.2199 | 0.5161 | 0.3735 | 0.719 |
| `openbio8` | médico 8B | 0.0752 | 0.1047 | 0.1385 | 0.0045 | 0.957 |
| `med42_8` | médico 8B | **0.3318** | 0.2684 | **0.7539** | 0.3371 | 0.955 |
| `huatuo8` | médico 8B | 0.2615 | **0.2829** | 0.7350 | 0.3017 | 0.981 |
| `biomistral7` | médico 7B | 0.0057 | 0.0439 | 0.0776 | 0.0012 | 0.119 |
| `lingshu7` | médico 7B | 0.2059 | 0.2417 | 0.6545 | 0.2572 | 0.925 |
| `medgemma27` | médico 27B | **0.3858** | **0.3552** | **0.7962** | 0.3586 | 0.996 |
| `llama_grpo` | NUESTRO, tras GRPO | 0.0595 | 0.0810 | 0.0708 | 0.0950 | 0.354 |
| `qwen_grpo` | NUESTRO, tras GRPO | 0.1065 | 0.2080 | 0.3666 | **0.6035** | 0.970 |

**Lo que contesta, y lo que refuta:**

1. **La hipótesis fuerte queda refutada.** `openbio8`, `med42_8` y `huatuo8`
   parten los tres de Llama-3-8B-Instruct. Si los tres hubieran perdido
   extracción respecto a su base, tendríamos una réplica en tres laboratorios
   independientes. **No ocurre**: med42 mejora en los tres conjuntos (+0.156,
   +0.049, +0.238) y huatuo también (+0.085, +0.063, +0.219). Solo `openbio8`
   se hunde (−0.101, −0.115, −0.378).
2. **Lo que queda en pie es la versión útil**: *algunas* recetas de entrenamiento
   médico destruyen la extracción, y **el accuracy en opción múltiple no lo
   delata**. Eso sigue justificando los canarios de generación abierta.
3. **F1 bajo no es una sola cosa.** `openbio8` y `biomistral7` puntúan parecido y
   fallan de forma opuesta: openbio **formatea bien** (JSON 0.91-0.99) y **se
   abstiene** —devuelve `[]` en 151/250 de DisTEMIST y 204/250 de DrugTEMIST,
   predice 1 217 menciones donde el oro tiene 6 787—, mientras biomistral **no
   llega a formatear** (JSON 0.119) y su F1 mide terminación, no extracción. **La
   fila de biomistral no es comparable con las demás.**
4. **Ojo con los Δ sobre la base.** `llama31_8` tiene solo 0.416 de JSON válido en
   DisTEMIST: parte de la ventaja de med42 y huatuo es que **formatean mejor**, no
   solo que extraen mejor. Los Δ mezclan las dos cosas.
5. **`qwen_grpo` gana NUBes por margen amplio** (0.6035 contra 0.3586 del mejor
   externo) y pierde claramente en los tres NER. NUBes es negación e
   incertidumbre, no extracción de entidades: es la tarea más cercana a lo que
   GRPO premió.
6. **`llama_grpo` está roto en generación abierta**: 0.354 de JSON válido. Es el
   mismo defecto de formato que documenta §GRPO-7.

**Dos filas hubo que rehacerlas.** En la primera tanda `openbio8` salió con 0
registros en los cuatro conjuntos y `med42_8` con 0 en los tres de NER. **No era
comportamiento de los modelos, era el arnés**: openbio no publica `chat_template`
(viene en `None`, y `jinja2.Template(None)` aborta) y med42 tiene
`max_position_embeddings=8192` contra los 10 992 que pedía el script. Se corrigió
prestándole a openbio la plantilla de **Llama-3** —no la de 3.1, que inyecta un
bloque `system` con fecha y colapsa su salida a JSON vacío— y recortando el
presupuesto de **salida**, nunca el prompt. Detalle en la ficha del repo
`nsumonte/higia-generacion-abierta`.

**Regla que esto confirma:** una celda `--` es **sin medir**, nunca un cero. Las
dos filas caídas llegaron a publicarse con «JSON válido 0.000» y «0.216», que se
leen como rendimiento del modelo y no lo eran.

## A.7 Dónde está cada cosa

### Mediciones y artefactos

| resultado | repo de HuggingFace | tamaño |
|---|---|---:|
| generaciones de las 4 corridas de GRPO, 11 conjuntos | `nsumonte/higia-grpo-resultados` | 0.9 GB |
| generaciones de los 15 modelos externos | `nsumonte/higia-benchmark-externos` | 0.3 GB |
| proyecciones por capa (logit lens) de 15 modelos | `nsumonte/higia-uq-hidden-states` | 38 GB |
| **lentes Jacobianas fiteadas** (12 lentes consolidadas) | `nsumonte/higia-jlens` | 12.5 GB |
| UQ de los modelos de 2025, K=10 (**públicos**) | `nsumonte/higia-uq-{llama,qwen}_{v1,v2,base}` | ~20 GB |
| la suite de 6 condiciones + revisión clínica | `nsumonte/eunacom-variantes` | 6 MB |
| pool de RL y held-out | `nsumonte/higia-grpo-pool` | 24 MB |
| benchmarks traducidos | `nsumonte/higia-benchmarks-es` | 14 MB |
| el código completo | `nsumonte/higia-grpo-codigo` | 1.3 MB |

### Modelos

| modelo | repo | accuracy EUNACOM |
|---|---|---:|
| Qwen tras GRPO | `nsumonte/higia-qwen3.5-9b-grpo-es` | 0.8861 |
| el mejor SFT, on-policy puro | `nsumonte/higia-qwen3.5-9b-sft-control` | 0.8766 |
| merge WiSE-FT α=0.3 sobre v9 | `nsumonte/higia-qwen3.5-9b-wiseft-d03` | 0.8701 |
| SFT v7 (**resultado negativo documentado**) | `nsumonte/higia-qwen3.5-9b-sft-v7` | 0.8693 |
| destilado del Qwen3.8-27B | `nsumonte/higia-qwen3.5-9b-sft-v9-destilado` | 0.8631 |
| Llama tras GRPO | `nsumonte/higia-llama3.1-8b-grpo-es` | 0.5704 |
| el init del run de Llama | `nsumonte/higia-llama3.1-8b-medical-es-v2` | 0.5370 |

Los `higia-{qwen3.5-9b,llama3.1-8b}-medical-es*` de 2025 y los `v4-*` siguen en
la cuenta y corresponden a las tandas de §2 y §3.

### Lo que NO está subido, y por qué

- **Los 234 GB de shards por GPU del J-lens.** Cada lente consolidada es la media
  de sus 8 shards; con ella se reproduce cualquier análisis.
- **Los hidden states en bruto**: 1024 × 33 × 4096 floats por pregunta. Lo que se
  guarda son sus proyecciones (§B.1).
- **Los corpus de entrenamiento** (`corpus_v5/v7/v9/control.json`): ya no están en
  disco; sus tamaños proceden de los registros de las corridas.

---

# Apéndice B — Interpretabilidad: logit lens, J-lens y probing

Tres herramientas distintas, que se confunden fácilmente porque las tres
«proyectan capas a vocabulario». Lo que leen **no es lo mismo**.

| herramienta | qué lee | dónde vive |
|---|---|---|
| **logit lens** | proyecta `h_l` con el unembed: *qué predeciría el modelo ahora* | `shared/uq/logit_lens_v2.py` |
| **J-lens** (jacobian lens) | transporta `h_l` con el Jacobiano medio y suma sobre posiciones **futuras**: *qué está dispuesto a decir más adelante, aunque no lo verbalice* | `shared/jlens/` |
| **probe por capas** | dónde se «cristaliza» el veredicto y en qué idioma piensa | `shared/uq/probe_layerwise.py` |

```
logit lens:  lens_l(h) = unembed(h_l)
J-lens:      J_l = E_corpus[ ∂h_final / ∂h_l ]      # [d_model, d_model]
             lens_l(h) = unembed( J_l @ h )
```

## B.1 El logit lens: qué se guarda y qué dijo

> **Cifras superadas.** El 74,1 / 92,0 % y el 12 / 43 % de esta sección salen del
> mapeo de targets viejo, que metía letras de alternativas y el espacio en los
> buckets. Las cifras vigentes, con targets limpios (v2) y el control de
> truncamiento, están en el **Apéndice C.1–C.2** (BITACORA §GRPO-21/22). La lectura
> cualitativa se sostiene acotada: el «inglés profundo» aparece durante el
> razonamiento, no en la respuesta.

Por pregunta, arrays de `(tokens × capas)` — típicamente 1024 × 33:

| campo | qué es |
|---|---|
| `entropy` | entropía de la distribución proyectada en cada capa |
| `kl_to_final` | KL de cada capa contra la salida final: **dónde se cristaliza la respuesta** |
| `p_es_target` / `p_en_target` / `p_zh_target` | probe trilingüe: en qué idioma está el token médico en cada capa |
| `baseline_score_mean`, `pair_score_mean` | puntuaciones del probe |
| `gen_ids`, `gen_tokens_str`, `medical_tokens`, `sections`, `seq_logprobs` | la generación y su segmentación |

Son 2,0 GB por modelo. **Los hidden states en bruto no se guardan**: serían
1024 × 33 × 4096 floats por pregunta, dos órdenes de magnitud más, y el análisis
se hace sobre estas proyecciones.

**El hallazgo, sobre los dos modelos de GRPO** (1 229 preguntas cada uno):

| | español | inglés | chino |
|---|---:|---:|---:|
| Qwen GRPO | 21,8 % | **74,1 %** | 4,1 % |
| Llama GRPO | **92,0 %** | 6,6 % | 1,4 % |

**El Qwen de GRPO piensa en inglés por dentro**, no solo genera en inglés sin el
prefill. Es la confirmación mecanicista de §9.7.

Y el veredicto se fija **muy pronto** en ambos (~3 % de la profundidad), pero con
una diferencia: en Qwen solo **152/1229** preguntas (12 %) muestran algún cambio
de veredicto entre capas, contra **530/1229** (43 %) en Llama. El Qwen decide de
entrada y no se mueve.

*(Las columnas `out_lang_*` del CSV salen vacías: el detector fastText se
desactivó para no descargar un modelo externo, y `compute_uq.py` no lo usa. El
dato de idioma válido es el interno.)*

## B.2 El J-lens: qué es y por qué se montó

Implementación del método de *"Verbalizable Representations Form a Global
Workspace in Language Models"* (Anthropic, 2026-07) sobre Qwen3.5-9B.

La diferencia con el logit lens no es de grado: el J-lens **transporta** la
activación con el Jacobiano medio y suma sobre posiciones futuras, así que lee
**disposiciones hacia salida futura**, no la predicción del token siguiente.

### Fase 0 — tres riesgos que podían matar el proyecto, descartados

| riesgo | resultado |
|---|---|
| layout multimodal no detectable / forward text-only roto | `AutoModelForCausalLM` devuelve la variante de solo texto, 427 tensores, **sin torre visual** |
| el gradiente no atraviesa las 24 capas de atención lineal (Gated DeltaNet) | `‖g‖ = 2.52e+03`, finito y no nulo, cruzando las 32 capas |
| el kernel de GDN libera su estado y `retain_graph` no sobrevive N backwards | repetir el pass 0 tras N backwards da `max\|dif\| = 0.000e+00` **exacto** |

**La clave de los dos últimos es contraintuitiva**: en ese venv **no están
instalados `causal_conv1d` ni `fla`**, así que transformers cae en las
implementaciones de PyTorch puro → autograd limpio, cero kernels custom. Es el
atajo que una implementación en MLX no tuvo, y que la obligó a escribir un
backward en Metal.

> **No instalar `fla` en el venv que fitea la lente** sin re-verificar ese
> tercer riesgo. Y nótese la tensión con §13: para **entrenar** Qwen3.5, `fla`
> es obligatorio (sin él un paso del optimizer no termina en 14 minutos). Son
> dos entornos con requisitos opuestos.

### Sanity checks

**Numérico**: la diagonal media de `J_l` crece hacia la identidad al acercarse a
la capa objetivo, como predice la teoría para un residual stream.

| capa | ‖J‖/√d | diag media | offdiag media |
|---|---:|---:|---:|
| L08 | 1.302 | 0.207 | −4.0e−06 |
| L16 | 1.283 | 0.511 | −4.8e−06 |
| L24 | 1.276 | 1.011 | −2.4e−07 |
| L28 | 1.191 | 1.050 | −6.0e−06 |

**Semántico**, con un fit de solo 4 prompts — y muestra el efecto central del
método, que el contenido esté activo mientras la salida real es una palabra
función:

```
'Fact: The currency used in the country shaped like a boot is'
  J-lens  L28: 'euro' | 'euros' | 'Euro' | '欧元' | 'EUR'      <- top-1 correcto
  logit   L28: 'called' | 'euros' | 'Euro' | 'euro' | 'EUR'   <- top-1 es forma superficial
  modelo  L31: 'the' | 'called' | 'not' | 'known'             <- "euro" nunca se verbaliza
```

### Fase 1 — el J-lens lee contenido mucho antes que el logit lens

| capa | acc J-lens | acc logit | MRR J-lens | MRR logit |
|---|---:|---:|---:|---:|
| L08 | **13.6 %** | 3.4 % | 0.210 | 0.095 |
| L12 | **18.6 %** | 3.4 % | 0.259 | 0.105 |
| L16 | **20.3 %** | 1.7 % | 0.268 | 0.107 |

El corpus de fiteo se eligió cerrando un 2×2 de idioma × dominio: `es_med`
(prosa médica del corpus v4, la de trabajo), `en_wiki` (el de todas las lentes
publicadas), `es_wiki` y `en_med`. Y se comprobó que **100 prompts bastan**,
ampliando a 300.

### Fase 2 — el J-lens localiza el SFT parcial

`top25` contra completo es una **ablación estricta**: mismo LR, corpus, épocas y
longitud; solo cambia el congelamiento. Diferencia `full − top25` con jackknife
pareado, n=300:

| capa | dif | dif/SE | veredicto |
|---|---:|---:|---|
| L00 | +0.322 | **40.4** | completo cambia más |
| L08 | +0.168 | **31.5** | completo cambia más |
| L16 | +0.071 | **18.0** | completo cambia más |
| L20 | +0.003 | 1.9 | indistinguible ← **cruce** |
| L22 | −0.014 | **−12.4** | top25 cambia más |
| L24 | −0.015 | **−17.0** | top25 cambia más |
| L30 | +0.008 | **22.8** | completo cambia más |

**`top25` no cambia más «por encima del límite» sino en una banda estrecha
L22–L26**; de L28 arriba vuelve a ganar el completo. **El cambio se acumula hacia
abajo, no hacia donde se entrenó** — y tiene explicación: como
`J_l = E[∏_{k>l} ∂h_k/∂h_{k-1}]`, la Jacobiana de una capa baja acumula la
perturbación de *todos* los bloques de arriba, mientras `J_30` involucra uno solo.

**La prueba fuerte**, con la predicción hecha **antes** de mirar los datos: si el
cruce es una lectura de dónde se entrenó, debe moverse con el límite.

| arm | límite de congelamiento | cruce medido | desfase |
|---|---|---:|---:|
| top10 | L29 | **25.8** | +3.2 capas |
| top25 | L24 | **20.1** | +3.9 capas |
| top50 | L16 | **sin cruce** | — |

**Dos de tres**, y en el orden correcto con desfase consistente. La excepción
tiene explicación medida: `top50` concentra solo un 2,5 % más de ΔW por capa.

### Fase 3 — el experimento estrella salió negativo, y los controles lo sostienen

**La pregunta**: ¿considera el modelo en silencio la alternativa correcta antes
de verbalizar una incorrecta? Sobre 1 129 ítems de EUNACOM (excluidos los 100
usados para fitear la lente), de los que el modelo acierta 988 y falla 141.

**Modo letra — negativo.** Recuperación sobre los 141 fallos: **17,0 % a 24,1 %**
según la capa. **La tasa base** —responder siempre la letra más frecuente— es
**29,1 %**. Nunca la supera. Y L08–L18 dan exactamente el mismo valor en cuatro
capas: el readout elige siempre la misma letra.

**El detector parecía el resultado útil, hasta el control.** Marcando los ítems
donde la lente discrepa de la respuesta, P(error) sube de 12,5 % a 30,4 %: lift
2,4×, capturando el 41 % de los fallos al marcar el 17 % de los ítems. Pero:

| capa | lift J-lens | lift **logit lens** |
|---|---:|---:|
| L20 | 1.52× | **1.99×** |
| L24 | 1.97× | **2.39×** |
| L26 | 2.28× | 2.21× |
| L30 | 2.43× | 2.38× |

**El logit lens iguala o supera al J-lens en todas las capas.** Es un hallazgo
sobre desacuerdo entre representación interna y salida, **no sobre este método**.

**Dos controles del negativo**, ambos pasados:

- **Ventana de fiteo**: la lente era de 128 tokens y los prompts MCQ tienen
  mediana 168, leídos en la última posición — fuera de distribución. Se refiteó a
  256 (a esa longitud la memoria pasa de 49 a 98 GB y `dim_batch=16` da OOM).
  **Da lo mismo.**
- **Diseño de la sonda**: las letras son fichas sin contenido y el J-lens gana
  leyendo conceptos. Se repitió leyendo el primer token del **texto** de cada
  alternativa, descartando ítems donde dos comparten prefijo — quedan 370 de
  1 129, **porque en medicina las alternativas se parecen mucho**. Salió **peor**:
  accuracy 17-33 % contra base 29,5 %, lift 0.79-1.07×.

**Para leer la letra, el logit lens es mejor**: 73,6 % contra 60,6 % en L20.
Coherente con lo que es cada herramienta — leer el token siguiente es para lo que
sirve el logit lens; el J-lens lee disposiciones hacia salida *futura*.

### Qué queda del J-lens

Un **negativo bien controlado** —el modelo no «sabe en silencio» la respuesta que
no dice, al menos no de forma legible por este método— y un **positivo
metodológico**: el J-lens localiza dónde el fine-tuning cambió el transporte, con
un cruce que sigue al límite de congelamiento en dos de tres arms. Eso es una
herramienta de diagnóstico de fine-tuning, que es un uso distinto del que motivó
el método original.

## B.3 El probe por capas

`probe_layerwise.py` sobre los pkl del greedy, 1 229 preguntas por modelo.
Produce `per_question.csv`, `probe_arrays.npz` y cinco figuras:
`sonda1_crystallization`, `sonda2_heatmap`, `sonda3_trilingual`,
`sonda3b_language_trajectory` y `sonda4_verdict`.

Los resultados están en §B.1 (son la misma medición leída de otra forma) y los
artefactos completos en `nsumonte/higia-uq-hidden-states`.

## B.4 Corrección

En una revisión anterior de este proyecto se afirmó que **no existía jacobian
lens en el código**. Era incorrecto: la búsqueda se hizo sobre `shared/uq/`,
`shared/tools/` y `eunacom_variantes/`, y **`shared/jlens/` no se miró** — son
39 ficheros con tres fases de experimentos documentadas en su propio
`EXPERIMENTOS.md`.

---

# Apéndice C — Tanda P1: blindaje de los hallazgos fuertes (14–16 de octubre de 2026)

Cinco tareas (T5–T9) para someter a prueba los cuatro hallazgos que sostienen el
paper: el lens trilingüe, el costo causal de razonar en español, el merging y la
columna NUBes. Las reglas comunes fueron:

- el arnés @cdd58ed sin modificar;
- cada checkpoint identificado por el sha256 de sus pesos;
- conteo de líneas contra lo esperado en cada salida;
- «--» para una celda sin medir, nunca 0.

El detalle de cada tarea está en la BITACORA (§GRPO-20 a §GRPO-24) y en los
entregables `~/higia_runs/t{5..9}/`.

| hallazgo | veredicto | número que lo decide |
|---|---|---|
| Lens: el modelo procesa en inglés | **recalificar** | con targets limpios, el SFT de Llama baja el inglés profundo de 18,2 a 5,2 (no de 27,2 a 13,3); el inglés profundo vale **durante el razonamiento** (Δ ≤ 1,8 a 4096 tokens), no en la respuesta |
| Costo causal del español | **blindado** | MedQA-es: −5,0 pts (qwen_grpo, McNemar p = 1,5·10⁻⁶) y −3,8 (control) |
| Merging WiSE-FT | **corregir** | la accuracy es una meseta hasta α = 0,8; d08 iguala a d03 (−0,2 pts, p = 0,34) con NLL 1,30 contra 3,26 |
| NUBes | **blindado** | RL − control = +0,165 ± 0,025 en 5 órdenes (mínimo +0,142); el 0,6035 puntual es una corrida alta (media 0,589 ± 0,009) |

**Las cifras de §B.1 quedan sustituidas.** El «74,1 % en / 92,0 % es» y el «12 % / 43 % de cambio de veredicto» no son logit lens (§GRPO-14). Las cifras válidas son las de C.1 y C.2.

## C.1 El lens con targets limpios (T5)

**El problema.** El lens del exp. 5 estaba contaminado por el mapeo de targets a
ids, no solo por los targets reconstruidos. `load_targets_as_token_ids` agrega
el primer token de cada variante (« w», «w», « W», «W») aunque sea un
fragmento. Así, los buckets es/en incluían:

- las **letras A–E** de las alternativas;
- palabras funcionales (« de», « la», « the», « of», «mente»).

El bucket zh incluía el **espacio** (id 220), que se llevaba entre el 61 y el
92 % de su masa.

**Los targets nuevos (v2).** Se rehicieron desde cero, con procedencia:

- **Fuentes:** Wikidata (ítems con MeSH, etiqueta y alias es/en/zh), filtrado
  por las ramas clínicas del árbol MeSH 2026 de NLM.
- **Criterio:** solo ids que son **palabra completa de un token**, sin cognados
  ni ids compartidos (es∩en∩zh = ∅).
- **Tamaño:** Qwen 69 pares; Llama solo 16, porque pocas palabras médicas en
  español son un único token de su tokenizer.
- **Código:** generador, JSON y hashes en `uq/t5/` y `t5_config.yaml`.

**Cómo se midió.** Una sola pasada sobre las mismas generaciones del exp. 5
(1 229 preguntas × 6 checkpoints) calculó tres conjuntos: v2, los viejos sin
fragmentos (viejo1) y los viejos tal cual. El último sirve de control:
**reproduce el exp. 5 con |Δ| = 0,000**.

**Masa en la banda de capas 0,75–1,00 (×100):**

| lectura | exp. 5 | v2 | |
|---|---|---|---|
| control ≡ qwen_grpo | ±0,4 | |Δ| máx 0,12 / 0,40 / 0,03 | se sostiene |
| Llama: el SFT baja el inglés profundo | 27,2 → 13,3 (grpo 13,4) | **18,2 → 5,2** (grpo 5,7) | la dirección se sostiene; la cifra cambia |
| llama_grpo: 13,4 contra 8,0 publicado | — | viejo1 9,8 · v2 5,7 | 3,6 de los 5,4 pts eran fragmentos |
| Qwen: inglés profundo (base / control / grpo) | 43,3 / 50,0 / 49,9 | 55,8 / 65,9 / 65,9 | el inglés domina más todavía |
| Qwen: español en la salida | 24–27 | 7,9–9,3 | ⅔ eran letras y fragmentos |
| zh | 0,1–4,0, «no interpretable» | ≤ 0,2 en los entrenados; 1,8 en el base | casi vacío |

**Chequeo de frecuencia.** El criterio «ningún id con más del 1 % del bucket»
es imposible con buckets de 8 a 159 ids. Se reemplazó por dos condiciones:

- el id dominante debe ser una palabra clínica (« trauma», « pain», «疼痛»);
- las conclusiones deben sobrevivir a quitar los top-1 y top-3 de cada bucket.

Las dos se cumplen. **Límite:** en Llama, « trauma» se lleva el 33–52 % del
bucket es, así que sus cifras absolutas son frágiles; los contrastes entre sus
tres checkpoints no.

## C.2 El truncamiento del lens (T6)

**Diseño.** 100 preguntas (seed 20261014) y los 3 Qwen. Se comparó el lens
sobre la generación de 1 024 tokens del exp. 5 con una nueva de 4 096. Para
separar las partes, la de 4 096 se cortó también en `</think>` y en sus
primeros 1 024 tokens.

**Banda 0,75–1,00 con v2, es / en (×100):**

| | 1024 (exp. 5) | 4096 · solo think | 4096 · respuesta | 4096 completo |
|---|---|---|---|---|
| base | 4,7 / 54,2 | 5,7 / 50,7 | 23,9 / 25,6 | 8,2 / 47,4 |
| control | 5,4 / 64,2 | 6,1 / 62,7 | 32,1 / 34,3 | 9,9 / 58,6 |
| qwen_grpo | 5,2 / 66,2 | 4,8 / 64,5 | 32,2 / 35,3 | 10,1 / 58,8 |

La regla de la spec (|Δ| > 2) dice **recalificar** (máximo 7,4), pero el cambio
es de composición:

- `</think>` cae en el token ~1 500–1 650, así que el exp. 5 midió **solo
  razonamiento**.
- La respuesta final en español, que a 4 096 tokens entra en el 73–93 % de las
  preguntas, tiene el perfil opuesto.
- Dentro del razonamiento, el cambio es ≤ 1,8 en los entrenados. Los primeros
  1 024 tokens de la corrida nueva reproducen el exp. 5 a ≤ 1,4.

**Qué cambia en el texto.** «Inglés en capas profundas» vale **durante el
razonamiento**. En la respuesta, el español pesa en capas profundas tanto como
el inglés.

## C.3 El costo causal en un segundo benchmark (T7)

**Diseño.** El del exp. 4 (§GRPO-13) sobre MedQA-es completo (n = 1 041), con
tres condiciones:

- **A:** libre.
- **B:** prefill «Analicemos este caso paso a paso.»
- **C:** prefill «Let's analyze this case step by step.»

| modelo | A | B | C | B − A (p) | C − B (p) | NLL A / B | escape en B |
|---|---:|---:|---:|---:|---:|---:|---:|
| qwen_grpo | 0,8646 | 0,8146 | 0,8655 | −0,050 (1,5·10⁻⁶) | +0,051 (5,9·10⁻⁶) | 2,59 / 4,09 | 2,0 % |
| control | 0,8742 | 0,8367 | 0,8732 | −0,038 (2,7·10⁻⁴) | +0,037 (2,9·10⁻⁴) | 1,99 / 2,84 | 21,1 % |

**La penalización se replica y es 2–2,5 veces mayor que en EUNACOM** (−1,95 y
−2,36 en el exp. 4). No es un efecto de terminación:

- B termina **más** que A.
- Restringida a las preguntas terminadas en ambas condiciones, la caída se
  mantiene: qwen_grpo 28/5 discordantes (p = 6,6·10⁻⁵), control 8/0.
- Volver al inglés (C) la anula.

> Forzar el razonamiento en español reduce la exactitud también en MedQA-es
> (n = 1 041): −5,0 puntos en el modelo GRPO y −3,8 en el control (McNemar
> p < 0,001 en ambos), con un efecto mayor que en EUNACOM; retomar el
> razonamiento en inglés anula la caída, que persiste al restringir a respuestas
> terminadas en ambas condiciones.

## C.4 El barrido de α de WiSE-FT (T8)

**Diseño.** θ = α·base + (1 − α)·v9, con la receta de d03. d03 se reproduce
byte a byte (`d86b9c91…`). Se evaluó en el EUNACOM original con 5 órdenes de
alternativas.

| α | modelo | acc (5 órdenes) | majvote | NLL | ECE | terminación |
|---:|---|---:|---:|---:|---:|---:|
| 0,0 | v9 (A.2) | 0,8631 ± 0,0042 | -- | 3,196 | 0,133 | 0,945 |
| 0,3 | d03 | 0,8693 ± 0,0059 | 0,8779 | 3,256 | 0,128 | 0,965 |
| 0,6 | d06 | 0,8638 ± 0,0058 | 0,8747 | 2,268 | 0,135 | 0,972 |
| 0,7 | d07 | 0,8627 ± 0,0036 | 0,8747 | 1,693 | 0,134 | 0,967 |
| 0,8 | d08 | 0,8672 ± 0,0049 | 0,8828 | 1,303 | 0,128 | 0,957 |
| 1,0 | base (A.2) | 0,8259 | -- | 0,693 | 0,099 | 0,780 |

**Puente con A.2.** d03 en GB10 da 0,8693, contra 0,8700 publicado.

**Lectura.**

- La accuracy es **plana hasta α = 0,8**.
- La NLL baja de forma monótona con α.
- El ECE no se mueve: el merge recorta la confianza extrema de los errores.
- d08 y d03 son indistinguibles en accuracy: Δ = −0,0021, IC95 [−0,0088, +0,0050].

**Conclusión: corregir.** α = 0,3 no es un óptimo, y d08 domina a d03 si se
considera la NLL. También deja de valer «el merge no mejora la NLL»: es cierto a
α = 0,3 y falso a α ≥ 0,6.

**noto y G-NLL.** El criterio para correrlos (NLL < 1,0 con acc ≥ 0,86) no lo
cumple ningún merge. α = 0,9 queda propuesto.

## C.5 La varianza de NUBes (T9)

**Diseño.** 5 órdenes de presentación de las 1 500 frases. Todo lo demás quedó
fijo: arnés, variante de prompt 1 y greedy.

**El arnés no es determinista entre órdenes.** Al cambiar el orden, cambia la
salida de:

- ~11 % de las frases en qwen_grpo y d03;
- ~21 % en control;
- ~1,6 % en medgemma27.

La causa probable, no verificada, es la composición del lote de vLLM. El ± de
A.6 venía de otra fuente: 3 redacciones del prompt.

| modelo | publicado | media ± sd (5 órdenes) | rango |
|---|---:|---:|---|
| qwen_grpo | 0,6035 | **0,589 ± 0,009** | 0,575–0,598 |
| d03 | 0,5530 | 0,540 ± 0,010 | 0,528–0,548 |
| control | 0,4384 | 0,424 ± 0,021 | 0,397–0,454 |
| medgemma27 | 0,3586 | 0,355 ± 0,000 | 0,354–0,355 |

**Los rangos no se solapan**, y cada contraste apareado por orden es positivo en
los 5 órdenes:

| contraste | media ± sd | mínimo |
|---|---:|---:|
| RL − control | +0,165 ± 0,025 | +0,142 |
| RL − d03 | +0,049 ± 0,009 | |
| d03 − control | +0,116 ± 0,021 | |

**Qué ajustar en el texto.** En la Tabla 5, reportar las medias (0,589 ± 0,009
en lugar de 0,6035). «RL mejora NUBes +0,165» se mantiene con su ± 0,025.
