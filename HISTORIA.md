# Higia — el proyecto, de principio a fin

Cómo se llegó desde dos datasets médicos y una partición de Bloom hasta RL con
recompensa verificable, pasando por un SFT que empeoró al modelo y una condición
de evaluación que hunde a los 19 modelos que la han visto.

Todo lo que sigue está **medido**. Donde algo es inferencia y no medición, se
dice. Los números salen de los ficheros en disco y de los repos de HuggingFace
enlazados al final.

---

## 1. El punto de partida: dos corpus y una partición de Bloom

El corpus fundacional (**176 483 registros**) se armó de cinco fuentes:

| fuente | registros |
|---|---:|
| PubMed consolidado | 99 520 |
| MedQuAD | 46 081 |
| HuatuoGPT-GRPO traducido | 19 704 |
| MedQA | 10 178 |
| SPACCC (USMLE generadas) | 1 000 |

Cada registro tiene `Pregunta`, `Respuesta`, `Razonamiento_Complejo` (CoT, en el
99,4 % de ellos) y `taxonomia_bloom`.

**El uso de Bloom fue una partición binaria, no los seis niveles.** Medido sobre
el corpus: `ANALIZAR` 88 253 y `APLICAR` 88 230 — dos mitades casi exactas. El
trainer las usa como *curriculum*: `BLOOM_ORDER` agrupa los ejemplos por nivel,
baraja dentro de cada grupo y **rebaraja cada época con otra semilla**, para que
los runs no terminen siempre en los ejemplos de razonamiento largo.

Después vino un corpus **grande de 658 922**, que **contiene al chico**: los
mismos 175 474 ejemplos con CoT más ~482 000 sin él. La hipótesis era la obvia —
más datos, mejor modelo.

> **Trampa de nomenclatura que hay que conocer.** El nombre del archivo va
> corrido un número respecto de la etiqueta: `…_v2.json` es el corpus **v1**
> (176 483) y `…_v3.json` es el corpus **v2** (658 922). Solo `…_v4.json`
> coincide. Y **no existe un corpus v3**.

---

## 2. El resultado que cambió el proyecto: más datos, peor modelo

Primera evaluación seria, con elicitación sobre las 1 229 preguntas de EUNACOM
(los números están en los `uq_metrics.csv` de cada modelo):

| modelo | corpus | acc greedy |
|---|---|---:|
| **Qwen3.5-9B base** | — | **0.8259** |
| Qwen + SFT v1 (chico, 176K) | 176 483 | 0.6705 |
| Qwen + SFT v2 (grande, 659K) | 658 922 | 0.6542 |

**El SFT costó 15 puntos, y cuadruplicar los datos lo empeoró todavía más.**

Pero en otros modelos pasaba lo contrario:

| modelo | base | tras SFT v1 |
|---|---:|---:|
| Llama-3.1-8B | 0.5224 | **0.5696** |
| Salamandra-7B | 0.2075 | **0.4321** |
| Qwen1.5-MoE | 0.3303 | **0.4443** |

**La lección que ordena todo lo que vino después: el SFT ayuda a un base débil y
daña a uno fuerte.** No es que el corpus fuera malo — es que el Qwen3.5-9B ya
sabía casi todo lo que ese corpus podía enseñarle, y mover sus pesos hacia un
objetivo externo lo alejaba de un óptimo que ya ocupaba.

---

## 3. Corpus v4 y el congelamiento parcial: recuperar el terreno

El corpus **v4 (119 455)** recortó y limpió. Dos cosas de él:

- **No tiene `taxonomia_bloom`**: el campo desapareció, así que el curriculum de
  Bloom quedó **inactivo en los cinco runs sobre v4**. Los logs imprimen
  `DESCONOCIDO: 119.455 ejemplos`. No es un fallo de ejecución, es que el campo
  no está en los datos.
- El 63,6 % conserva CoT.

Y se probó **congelar capas**: entrenar solo el 10 %, 25 % o 50 % superior.

| variante | capas entrenables | acc greedy |
|---|---|---:|
| v4 completo, 1 época | todas | 0.8047 |
| v4 completo, 3 épocas | todas | 0.7966 |
| v4 **top-10 %** | 3 de 32 | 0.8503 |
| v4 **top-25 %** | 8 de 32 | **0.8674** |
| v4 top-25 % sin `lm_head` | 8 de 32 | 0.8535 |
| v4 top-50 % | 16 de 32 | 0.8153 |

**Cuanto menos se entrena, mejor sale** — hasta un punto. El top-25 % recupera
casi todo el terreno perdido (0.867 contra 0.826 del base). Es la confirmación
directa de la lección anterior: el daño venía de mover demasiados pesos.

---

## 4. La incertidumbre, desde el principio

Ya en esta fase se midió qué señal de incertidumbre funciona. Sobre los mismos
1 229 ítems, con greedy + 10 barajados por modelo:

| modelo | acc greedy | acc voto mayoritario | **SE AUROC** | G-NLL AUROC |
|---|---:|---:|---:|---:|
| Qwen3.5-9B base | 0.8259 | 0.8641 | 0.769 | 0.684 |
| Qwen v4 top-25 | 0.8674 | 0.8755 | 0.783 | 0.532 |
| Qwen v4 3ep | 0.7966 | 0.8519 | **0.810** | 0.571 |
| Llama v1 | 0.5696 | 0.6550 | 0.740 | 0.505 |
| Salamandra base | 0.2075 | 0.2107 | 0.520 | 0.469 |

**La entropía semántica funciona en todos los modelos competentes (0.69-0.81) y
el G-NLL en ninguno (0.47-0.68).** Y el voto mayoritario sobre barajas distintas
gana siempre al greedy, lo que mide de paso cuánto sesgo posicional hay.

Este resultado, medido aquí sobre 19 modelos, es el que más viaja: no depende de
la familia, del tamaño ni de si el modelo es médico.

---

## 5. La suite de variantes: separar saber medicina de reconocer la respuesta

Con el modelo ya decente, la pregunta cambió: **¿qué mide realmente un acierto
en opción múltiple?** Se construyeron seis condiciones sobre las mismas 1 229
preguntas, unidas por `parent_numero` para permitir análisis **apareado**.

| condición | qué modifica | qué aísla |
|---|---|---|
| `original` | nada | línea base |
| `shuffle` | permuta las alternativas | sesgo posicional |
| `paraphrase` | reescribe enunciado y alternativas | memorización de superficie |
| `noto` | la **correcta** pasa a «ninguna de las anteriores» | capacidad de **eliminar** |
| `noto_distractor` | NOTA reemplaza a una **incorrecta** | control del anterior |
| `counterfactual` | cambia una variable clínica | ¿razona sobre el caso? |

**El par `noto` / `noto_distractor` es el diseño central.** Una caída en `noto`
es ambigua: ¿el modelo no supo eliminar, o evita el string «ninguna de las
anteriores»? El control lo separa, y la posición de NOTA se asigna con una
**permutación del mismo multiset de letras correctas**, de modo que su
distribución marginal es **idéntica** en ambas condiciones. Lo único que difiere
es si la respuesta verdadera sigue en la lista.

Los 1 228 counterfactual los generó un modelo y se revisaron **uno por uno**:
1 148 OK, 34 ambiguos, 31 sin cambio de clave, 9 sin opción correcta, 6 con clave
errónea. Los 80 problemáticos se arreglaron con 49 parches clínicos y 31
permutaciones.

### El hallazgo

```
              original    noto   noto_distractor
base            0.8771  0.5924           0.8861
control         0.8796  0.5899           0.8877
d03             0.8682  0.5826           0.8747
v7              0.8625  0.5614           0.8739
v9              0.8609  0.5647           0.8771
```

**`noto` hunde a los cinco modelos por igual** (−0.285 a −0.301) mientras
`shuffle`, `paraphrase` y `noto_distractor` no mueven a nadie. No es fragilidad
genérica ante perturbaciones: es un déficit específico que aparece **solo cuando
la respuesta correcta desaparece de la lista**.

---

## 6. Nueve experimentos para explicar el daño, y qué sobrevivió

| hipótesis | veredicto |
|---|---|
| longitud del razonamiento | descartada (el profesor de 27B gana razonando menos) |
| idioma | descartado (−1.0 punto, p=0.75) |
| truncación del base | descartada dos veces |
| sesgo de clave | corregido, sin efecto |
| desajuste prosa↔MCQ | real; el corpus v5 lo arregló (+7,5) pero fue insuficiente |
| conocimiento de PubMed | **no se aprendió**: el modelo va peor justo donde vio el material |
| calidad del profesor | descartada: un profesor 2,5 puntos mejor produjo un alumno peor |
| **la receta** | **real pero menor: −0.37 de −1.72** |

Lo que queda: **el 9B ya sabe casi todo lo que estos corpus pueden enseñarle.**

### El merging, y una corrección

WiSE-FT —interpolar los pesos del base con los del SFT— recupera accuracy con
coste cero de entrenamiento. Se concluyó que **no** recupera calibración. Pero
la curva completa, reconstruida desde las generaciones existentes, dice algo más
matizado:

```
sobre v9 (destilado)          sobre v7
α=0.0  NLL 3.196              α=0.3  NLL 2.700
α=0.3  NLL 3.172              α=0.5  NLL 2.267
α=0.4  NLL 3.322              α=0.7  NLL 1.517
α=0.5  NLL 3.058
base (α=1.0)  NLL 0.693
```

La serie de v9 **nunca pasa de α=0.5**, y ahí efectivamente la NLL no se mueve.
La de v7 llega a 0.7 y la calibración **sí** se recupera a medias. La conclusión
original puede ser un artefacto del rango probado. Queda anotado como hueco.

---

## 7. GRPO: RL con recompensa verificable

Si el SFT no puede superar al base, ¿puede el RL instalar la conducta sin el
daño? Dos runs, ambos full-parameter con DeepSpeed ZeRO-2 sobre 8 A100.

La recompensa tiene **ocho componentes** y el que más costó diseñar es el ancla
de calibración. Dos descartes antes de la versión que corre:

1. **KL de grupo**: aporta **gradiente cero**. En GRPO la ventaja se centra
   dentro del grupo, así que cualquier término constante dentro del grupo se
   cancela.
2. **`log π_base(letra)` a secas**: su media es −[KL + H(π_θ)], o sea que
   minimiza la KL **y la entropía**, colapsando hacia la decisión del base.

Lo que se usa es `log π_base(aᵢ) − log π̂_θ(aᵢ)`, cuya media es −KL exacta.

### Resultados

```
                    Qwen init    Qwen GRPO   Llama init   Llama GRPO
original               0.8804       0.8861       0.5370       0.5704
noto                   0.6054       0.6827       0.1440       0.1554
terminación             0.778        0.900        1.000        1.000
think p50                1714         1411          575          511
NLL                    1.5001       1.7858       6.1936       7.0130
```

**El RL mueve `noto` +7,7 puntos** — la primera vez que algo mueve esa
condición. Y sube la terminación de 0.778 a 0.900. **No repara la calibración**:
la NLL empeora en ambas familias.

Dos hallazgos incómodos, documentados porque conviene no repetirlos:

- **El español era el prefill.** Durante el entrenamiento la métrica de idioma
  llegó a 0.98; en evaluación, **0.0 %**. El entrenamiento usaba un prefill en
  español y el prompt de evaluación no. El RL aprendió a *continuar* en español,
  no a *empezar*. El logit lens lo confirma: el 74,1 % de los tokens médicos
  intermedios del modelo son ingleses.
- **La confianza declarada es azar.** AUROC 0.504. La incertidumbre útil sigue
  estando en el muestreo (SE 0.735), como en 2025.

---

## 8. Los modelos externos: `noto` no es un problema nuestro

19 modelos de 7 familias, pareados en tamaño (7-32B), sobre las mismas
condiciones.

```
         modelo           orig    noto   notoD   Δnoto
general  qwen27b        0.9056  0.6672  0.9040  -0.238
NUESTRO  Qwen GRPO      0.8861  0.6827  0.8755  -0.203
NUESTRO  Qwen base      0.8804  0.6054  0.8820  -0.275
médico   medgemma27     0.8397  0.2661  0.8600  -0.574
general  phi4           0.7632  0.2083  0.7933  -0.555
general  gemma2_27      0.6916  0.1334  0.7290  -0.558
médico   huatuo8        0.6233  0.1587  0.6542  -0.465
NUESTRO  Llama GRPO     0.5704  0.1554  0.6159  -0.415
médico   med42_8        0.5216  0.1277  0.5525  -0.394
general  llama31_8      0.5142  0.1497  0.5460  -0.365
médico   openbio8       0.4011  0.1896  0.4011  -0.212
médico   biomistral7    0.2775  0.1367  0.2799  -0.141
```

Tres lecturas:

1. **`noto` hunde a los 19.** Los de Δ pequeño son los que ya estaban cerca del
   azar: no resisten, es que no tenían nada que perder.
2. **El podio absoluto es nuestro**: 0.683, 0.667 y 0.605. El cuarto es MedGemma
   con **0.266** — un abismo de 34 puntos.
3. **El entrenamiento médico específico no ayuda, y a veces estorba.** A 8B:
   HuatuoGPT 0.623, nuestro Llama GRPO 0.570, Med42 0.522, el Llama-3.1-Instruct
   **genérico** 0.514, OpenBioLLM 0.401. Dos modelos médicos quedan por debajo
   del genérico del que parten.

---

## 9. Lo que el proyecto deja en pie

1. **El SFT sobre un base fuerte no lo mejora**, y el daño está en la
   calibración (×2.5 a ×4.6 en NLL), no en la accuracy (−1 a −2 puntos).
2. **El congelamiento parcial mitiga**: entrenar el 25 % superior recupera casi
   todo.
3. **`noto` es un déficit universal**, medido en 19 modelos de 7 familias.
4. **La incertidumbre barata no funciona**: G-NLL y confianza verbalizada están
   en el azar; la entropía semántica, entre 0.69 y 0.81.
5. **El RL mueve `noto`** (+7,7) y la terminación (+12), pero **no la
   calibración**.
6. **CareQA no es un benchmark limpio**: el 76,8 % de sus preguntas está
   literalmente dentro de HEAD-QA.

## 10. Lo que falta, y no lo arregla el cómputo

- **Baseline humano en `noto`.** Si los médicos también caen 30-50 puntos, el
  hallazgo es sobre el formato de pregunta; si no caen, es sobre los modelos. Sin
  esto, el resultado central se queda sin interpretar.
- **Fiabilidad interevaluador** de los 1 228 counterfactual: hoy hay un juicio
  por ítem, sin anotador ni segunda lectura.
- **Modelos frontera por API** (GPT, Claude, Gemini).
- **El counterfactual sale más fácil que el original** (+4,4 a +9,7 en las cuatro
  corridas), al revés de lo que predice el diseño. La causa probable son los 49
  parches, que al desambiguar quitaron dificultad que el original sí tiene.

---

## 11. Estructura del árbol

```
higia/
├── models/<slug>/    19 modelos: README + ckpt/data (symlinks) + train/ eval/ uq/
├── shared/train/     trainers y lanzadores canónicos
├── shared/tools/     el arnés de evaluación
├── shared/uq/        pipeline de incertidumbre
├── shared/data/      corpus canónicos y prompts
└── docs/             READMEs originales de cada proyecto
```

**`ckpt` y `data` son symlinks**: los pesos viven en `/data/higia_train/ckpts/`
y nunca se movieron. Los `.sh` en `models/*/train/` son **copias de evidencia**
que congelan los hiperparámetros del run, no ejecutables.

### Trampas ya resueltas — no volver a deducirlas

1. El nombre del archivo de corpus **va corrido un número** respecto de la
   etiqueta (`…_v2.json` = corpus v1).
2. **No existe corpus v3.**
3. Los dos repos Qwen de abril **estaban intercambiados**: `-medical-es` es el
   corpus grande y `-dataset-v2` el chico.
4. **Los tags de UQ no siguen la etiqueta de corpus**: los artefactos con tag
   `qwen_v1` están en `models/qwen35-9b_v2_corpus-grande/`.
5. **`top25` y `nohead` son variantes de congelamiento, no de datos**: los cinco
   runs sobre v4 comparten el mismo corpus de 119 455.
