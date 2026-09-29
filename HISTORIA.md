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

## 4. La ingeniería de datos: seis corpus, cada uno respondiendo a una hipótesis

Con el diagnóstico hecho —el SFT daña al base fuerte— la pregunta pasó a ser
**qué** enseñarle. Cada corpus que sigue nació de un experimento que salió mal
antes.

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

## 6. La suite de variantes: separar saber medicina de reconocer la respuesta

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

## 7. Nueve experimentos para explicar el daño, y qué sobrevivió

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

## 8. GRPO: RL con recompensa verificable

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

## 9. Los modelos externos: `noto` no es un problema nuestro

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

## 10. Lo que el proyecto deja en pie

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

## 11. Lo que falta, y no lo arregla el cómputo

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

## 12. Estructura del árbol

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
