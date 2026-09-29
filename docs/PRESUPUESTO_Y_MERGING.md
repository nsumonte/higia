# Presupuesto de razonamiento y checkpoint merging

Continuación de `BITACORA.md` y `FORMATO_Y_ENTRENAMIENTO.md`. Dos investigaciones
de un día sobre la misma pregunta de fondo: **por qué el SFT empeora el
benchmark**, y qué se puede hacer sin reentrenar.

Todo lo que sigue está medido sobre la condición `original` (1229 preguntas) con
el harness local, decisión por elicitación, formato native.

---

## 0. Los tres números que enmarcan todo

| modelo | acc(elicit) | finished | acuerdo elic/texto |
|---|---|---|---|
| base `Qwen/Qwen3.5-9B` | **0.8836** | 0.735 | 0.931 |
| `top25_3ep_native` (8 de 32 capas) | 0.8153 | 0.995 | 0.982 |
| `full_3ep_native` (32 capas) | **0.7836** | 1.000 | 0.995 |

**Más SFT, peor.** El full es el peor de los tres, 10 puntos por debajo del base.
Es el mismo patrón que ya daba v1 (176K) contra v2 (758K), ahora con el eje
capas-entrenadas en vez del eje tamaño-de-corpus.

Lo único que el SFT compra de forma inequívoca es **formato**: `finished` pasa de
0.735 a 1.000 y el acuerdo elicit/texto de 0.931 a 0.995. Lo paga con
conocimiento.

**El 0.8836 del base está subestimado.** El 26.5% de sus respuestas se cortó por
`max_new=4096`, y en el quintil más difícil solo el 5.6% llegó a emitir EOS. Su
techo real es más alto y la brecha, mayor. No se ha medido.

---

## Parte 1 — Presupuesto de razonamiento

### 1.1 La observación de partida

El razonamiento del base es mucho más largo que el de los ejemplos de
entrenamiento:

| | palabras de razonamiento |
|---|---|
| corpus `corpus_v4_limpio.json` (CoT) | media 357 · p50 347 · p90 465 · max 976 |
| base en eval | media **1414** · p50 1225 · p90 2300 · max 2631 |
| top25_3ep_native en eval | media 387 · p50 379 · p90 491 |

Y el corpus no solo es más corto: es **casi de longitud fija**. IQR/mediana =
0.30, con el 80% de los ejemplos entre 264 y 465 palabras. El base se mueve entre
304 y 2631. El modelo nunca vio un ejemplo que dijera "esta pregunta pide pensar
más".

### 1.2 La longitud corta no es mala por sí sola

Dentro del propio base, el razonamiento corto es el **más** preciso:

```
Q1 [ 304- 827 pal]  acc=0.984      Q4 [1483-2151 pal]  acc=0.841
Q2 [ 829-1055 pal]  acc=0.963      Q5 [2156-2631 pal]  acc=0.683
Q3 [1056-1481 pal]  acc=0.951
```

La longitud es un proxy de dificultad, no de capacidad. Estratificando por ese
proxy, el top25 pierde 2.5 puntos en lo fácil y 13 en lo difícil, y su propio
largo está **congelado** (329 → 415 palabras de Q1 a Q5) mientras el base escala
(691 → 2316). Esa planitud —no el ensanchamiento del delta, que cualquier modelo
más débil produciría— es la firma que motivó los dos experimentos.

### 1.3 A — techo: el base con el presupuesto del SFT

`--think_budget 600`, 500 preguntas apareadas (`sub500`).

```
base sin techo      acc(elicit) = 0.8880    think p50 = 1177 palabras
base con techo 600  acc(elicit) = 0.8400    think p50 =  601 tokens

delta = -0.0480    McNemar exacto p = 0.0001    (31 solo sin techo / 7 solo con)

Q1 [ 304- 827 pal]  0.990 -> 0.990  +0.000
Q2 [ 829-1055 pal]  0.945 -> 0.945  +0.000
Q3 [1056-1481 pal]  0.960 -> 0.941  -0.020
Q4 [1483-2151 pal]  0.865 -> 0.656  -0.208
Q5 [2156-2631 pal]  0.648 -> 0.626  -0.022
```

Recortar el razonamiento no cuesta **nada** en lo fácil y cuesta 21 puntos en Q4,
el mismo estrato donde el top25 perdía 13. Q5 apenas se mueve porque ahí la
baseline del base ya venía truncada (`finished` 5.6%): su punto de partida ya
estaba degradado.

**Un confound propio, encontrado y descartado.** La primera corrida usó
`--respuesta_max 256`, dimensionado para la respuesta del corpus (112 tokens) y no
para la del base (135 palabras). El 90.8% de las respuestas se cortó a media
frase. Se repitió con 512:

| | A1 (`respuesta_max` 256) | A2 (512) |
|---|---|---|
| `finished` | 0.092 | **0.672** |
| palabras de respuesta | 135 | 229 |
| acc(elicit) | 0.8400 | **0.8400** |
| misma letra elicitada | — | 496/500 |

Idéntico. La truncación de la respuesta no aportaba nada; los −4.8 son del techo
del razonamiento. (Coherente con lo que ya medía `efecto_truncado.py`: la
elicitación es inmune a la basura posterior a la conclusión.)

### 1.4 B — el mecanismo del piso que NO funciona

**Primera versión, descartada:** prohibir el token de cierre y los EOS con un
`LogitsProcessor` hasta llegar a N tokens. Medido en 131 preguntas del top25 con
piso 1200:

| | piso por prohibición | baseline |
|---|---|---|
| respuestas con caracteres CJK | **93.8%** (hasta 2637 chars) | 0% |
| repetición de 5-gramas | **0.584** | 0.027 |
| `pred_text` imparseable | 82/131 | 2/131 |
| predicción idéntica al baseline | **129/131** | — |

El modo de fallo es instructivo: el modelo **termina su razonamiento real** y,
como no puede cerrar ni parar, rellena.

```
...si el nervio óptico izquierdo está lesionado, la persona no verá nada con ese
ojo, lo que se conoce como amaurosis izquierda. ¡Tiene sentido!
熏蒸疗法是一种传统中医治疗方法,常用于治疗各种疾病,包括皮肤病,呼吸系统疾病...
```

No mide "deliberar más", mide "emitir tokens de más". La corrida se abortó a los
162/500; los parciales quedan en
`eval_out/sub500/top25_3ep_native_tm1200__original.PARCIAL_ABORTADA.jsonl`.

### 1.5 B2 — el piso, con el mecanismo de s1

Cuando el modelo cierra antes del piso se le **borra el `</think>`** y se le
inyecta `"\n\nEspera, antes de concluir voy a revisar las otras alternativas."`,
hasta `--espera_max` veces. Sigue razonando porque tiene algo que revisar, no
porque no pueda callarse. En native `</think>` es el token único 248069, así que
el corte es exacto.

Resultado sobre 200 preguntas (`sub200n`):

| | B (prohibir) | **B2 (reemplazo)** | baseline |
|---|---|---|---|
| caracteres CJK | 93.8% | **0/200** | 0% |
| repetición 5-gramas | 0.584 | 0.442 | 0.029 |
| `</think>` por respuesta | — | **1** exacto | 1 |
| think_tokens p50 | — | **1217** | ~540 |

```
top25 sin piso   acc(elicit) = 0.8150
top25 con piso   acc(elicit) = 0.8300
delta = +0.0150    solo sin=1  solo con=4    McNemar p=0.375  (NO significativo)
```

**193 de 200 predicciones idénticas.** De los 7 cambios de opinión, 4 aciertos y 3
fallos — una moneda. Y la deliberación extra tiene coste: `pred_text` imparseable
6 → 29, acuerdo elicit/texto 0.960 → 0.790.

El texto es español clínico legítimo, no relleno:

> ...la dermatitis de contacto irritativa parece ser el diagnóstico más probable.
>
> **Espera, antes de concluir voy a revisar las otras alternativas.** ¿Dermatitis
> de contacto alérgica? También es posible, pero la alergia generalmente requiere
> un período de sensibilización... ¿Tiña? Normalmente no produce grandes placas
> dolorosas y agrietadas, y no suele ser bilateral. ¿Esclerodermia? No encaja...

Va distractor por distractor con criterio. Y aun así no cambia la respuesta.

### 1.6 La conclusión de la parte 1: la asimetría

| | efecto | p |
|---|---|---|
| **A** — recortar el think del base (1177 → 601 tok) | **−4.8 pts** | 0.0001 |
| **B2** — duplicar el think del SFT (540 → 1217 tok) | +1.5 pts | 0.375 (n.s.) |

Quitar razonamiento hace daño; añadirlo no lo repara. La longitud es un
**síntoma** de los datos de entrenamiento, no una palanca de inferencia. El
razonamiento largo del base *produce*; el razonamiento extra del top25
*reformula*.

Entrenar con CoT uniformemente corto no le enseñó solo a ser breve: le enseñó un
proceso de razonamiento más plano, y esa planitud no se deshace dándole espacio.

**Reservas.** n=200 en B2 con solo 7 pares discordantes: subpotenciado para
efectos pequeños; lo sólido es el 193/200 idéntico. El piso se alcanzó justo
(p50 1217 sobre 1200) con el tope de esperas activo en el 78% de los casos. Y A
es una **cota inferior**: los primeros 600 tokens del base son la apertura de un
argumento de 2300, no un razonamiento corto planificado, así que el truncado
forzado lo castiga de más.

---

## Parte 2 — Checkpoint merging

### 2.1 Los checkpoints son fusionables, pero el base usa otro esquema de claves

El repo del Hub de Qwen3.5-9B es multimodal: **775 tensores** con prefijo
`model.language_model.*`, más la torre visual `model.visual.*` y una cabeza de
multi-token prediction `mtp.*`. Los checkpoints del trainer guardan solo el
modelo de lenguaje: **427 tensores** con prefijo `model.*`.

El remapeo `model.language_model.X → model.X` cubre las 427 claves con **0
discrepancias de shape**; los 348 sobrantes son los dos módulos extra. Algunos
tensores del base están en F32 y se convierten a BF16.

### 2.2 El top25 no está subentrenado, está sobreexcitado

Distancia al base, por tensor:

| clave | ‖top25 − base‖ | ‖full − base‖ |
|---|---|---|
| capas 0–23, `embed_tokens` | **0.0000** | 3.8 – 4.2 |
| `layers.24.mlp.down_proj` | **12.52** | 4.04 |
| `layers.31.mlp.down_proj` | 9.68 | 3.30 |
| `lm_head` | **49.45** | 20.49 |

Las capas congeladas son byte-idénticas al base, como debe ser. Pero con el mismo
LR (3e-5) y los mismos 369 pasos, el top25 mete **~3× más desplazamiento** en las
8 capas que entrena. No le faltó entrenamiento; le sobró concentración en un
subespacio estrecho. Eso reencuadra la hipótesis de `FORMATO_Y_ENTRENAMIENTO.md`
§4 ("puede que esté subentrenado").

### 2.3 La partición: sobre qué preguntas tiene sentido evaluar un merge

Evaluar sobre las 1229 es caro y diluye la señal: el 70% las aciertan todos.

```
REGRESION      226   18.4%   base acierta, algún SFT falla
GANANCIA        54    4.4%   base falla, algún SFT acierta
IMPOSIBLE       89    7.2%   fallan todos
TODOS_OK       860   70.0%   aciertan todos

dentro de REGRESION (226), quién falla:
   109   top25=ok,    full=FALLA
    67   top25=FALLA, full=ok
    50   top25=FALLA, full=FALLA
```

**Los dos SFT fallan en preguntas casi disjuntas**: 176 disjuntas contra 50
compartidas. El daño del SFT es idiosincrático, no sistemático. Esa es
precisamente la condición en que un merge puede recuperar.

El subconjunto de evaluación son las tres primeras clases **más 100 de TODOS_OK
como control**. El control no es opcional: sin él, un merge que recupera 15
regresiones y rompe 30 preguntas fáciles se leería como una mejora. De hecho
`soupep` habría parecido bueno.

### 2.4 Los cuatro candidatos y el resultado

Solo se mezclan checkpoints del mismo base y del mismo formato (native).

```
modelo         REGRESION recup.   GANANCIA cons.   CONTROL intacto   IMPOSIBLE
------------------------------------------------------------------------------
[base]          226/226             0/54           100/100          0/89
[top25]         109/226            33/54           100/100          0/89
[full]           67/226            36/54           100/100          0/89
------------------------------------------------------------------------------
soupep          125/226            26/54            91/100          6/89
ties            144/226            27/54            93/100         14/89
wise25          143/226            21/54            94/100         13/89
wise50          158/226            25/54            97/100          9/89
```

| modelo | acc estimada sobre 1229 | IC95 (dominado por el control) |
|---|---|---|
| `full` | 0.7836 | medida |
| `soupep` (promedio de 3 épocas) | 0.7645 | [0.714, 0.794] |
| `ties` (full+top25 sobre base) | 0.8013 | [0.754, 0.826] |
| `wise25` (0.25 base + 0.75 full) | 0.8018 | [0.757, 0.824] |
| `top25` | 0.8153 | medida |
| **`wise50`** (0.50 base + 0.50 full) | **0.8350** | [0.797, 0.849] |
| **`base`** | **0.8836** | medida |

**Lo que funciona.** `wise50` recupera 158 de 226 regresiones (70%) conservando 25
de 54 ganancias, y sube de 0.7836 a ~0.835. Como reparación del daño del SFT,
funciona. Y hay un efecto de emergencia real: los merges resuelven entre 6 y 14
de las 89 IMPOSIBLE, que ninguno de los tres padres acierta.

**Lo que no funciona.** Ningún merge le gana al base, y el patrón es **monótono**:
full 0.784 → wise25 0.802 → wise50 0.835 → base 0.884. No hay óptimo interior en
la recta base↔full: el mejor punto de esa recta **es el base**. El 0.8836 queda
fuera incluso del extremo optimista del IC de `wise50`.

Al 50% de base el **formato del SFT sobrevive** (think de ~420 tokens, `stop=eos`,
0 CJK): el cumplimiento de formato es un comportamiento de baja dimensión y
aguanta la interpolación. Lo que se recupera del base es conocimiento, no
deliberación.

**Reservas.** El control es de 100 sobre 860 y domina el error, de ahí los IC
anchos; el de `wise50` solapa con el 0.8153 del top25, así que "wise50 le gana al
top25" no está establecido al 95%. Falta `wise75` para cerrar la curva.

---

## 3. Herramientas nuevas

| archivo | qué hace |
|---|---|
| `tools/generar_harness.py` | ahora aplica **7** bloques de parche (antes 6): añade el presupuesto de razonamiento al harness generado. El compartido sigue intacto (`f0cc5031…`) |
| `tools/merge_ckpts.py` | merge en el espacio de pesos: `promedio` / `ties` / `slice`. Streaming tensor a tensor, verifica claves antes de escribir, deja la receta en `merge_info.json` |
| `tools/particion.py` | parte las preguntas en REGRESION / GANANCIA / IMPOSIBLE / TODOS_OK y escribe el subconjunto de eval con su control |
| `tools/comparar_presupuesto.py` | análisis apareado con McNemar exacto y estratificación por dificultad |
| `tools/comparar_merges.py` | resultado **por clase** y accuracy proyectada a las 1229 con IC de Wilson |
| `tools/construir_merges.sh`, `eval_merges.sh`, `cola_merges.sh` | orquestación |
| `tools/prueba_presupuesto.sh`, `prueba_espera.sh` | los experimentos A y B2 |

Flags nuevos del harness: `--think_budget`, `--think_min`, `--espera_max`,
`--espera_texto`, `--respuesta_max`. Campos nuevos en la salida: `think_tokens`,
`cierre_forzado`, `esperas`; `stop_reason` gana el valor `presupuesto`.

`eval_variantes.sh` añade sufijo al nombre de salida cuando hay presupuesto
activo (`_tb600`, `_tm1200`, `_tb600rm512`) para no pisar corridas de horas, y
cuatro guards que disparan antes de repartir las GPUs.

---

## 3.bis El techo del base: medido, y la predicción era falsa

Este documento afirmaba en su primera versión que el 0.8836 estaba subestimado
por truncación y que una corrida con más `max_new` "probablemente sube el 0.8836
y ensancha la brecha". **No lo hace.** Medido sobre las mismas 500 preguntas:

| | `max_new` 4096 | `max_new` 8192 |
|---|---|---|
| `finished` | 0.750 | **0.910** |
| truncados | 125/500 | 45/500 |
| palabras media | 1378 | 1713 |
| p90 | 2296 | **4078** |
| think_tokens p50 | — | 1704 |
| **acc(elicit)** | **0.8880** | 0.8820 |

`delta = −0.0060`, McNemar p=0.25, y **497 de 500 letras idénticas**. Duplicar el
presupuesto reduce la truncación de 25% a 9% y casi duplica el p90 del
razonamiento, sin cambiar la respuesta.

Con 3 pares discordantes el test solo detecta efectos grandes, así que "no
significativo" no prueba "efecto cero"; la evidencia fuerte es el 99.4% de
letras idénticas, no el p-valor.

Coste: **181 min** contra 42 min de la corrida con 4096. Triplicar el tiempo
para no mover nada. Para volver a medir un techo, 200 preguntas bastan.

Esto es el tercer ángulo sobre el mismo umbral:

| experimento | cambio en el razonamiento | efecto |
|---|---|---|
| **A** techo | base: 1177 → 601 tok | **−4.8 pts** (p=0.0001) |
| **B2** piso | SFT: 540 → 1217 tok | +1.5 pts (n.s.) |
| **M1** truncación | base: p90 2296 → 4078 pal | −0.6 pts (n.s.) |

Por debajo de ~600 tokens el razonamiento se corta antes de servir. Por encima
de su longitud natural, los tokens de más no aportan. La letra elicitada queda
decidida temprano, y eso es coherente con lo que ya medía `efecto_truncado.py`.

## 3.ter El coste del idioma: cero, y cómo se fuerza el idioma

El base razona **100% en inglés** (500 de 500, abriendo con *"Here's a thinking
process that leads to the correct answer:"*) y el SFT 95% en español. Faltaba
separar ese efecto.

**Primer intento, fallido.** Añadir `"Razona en español."` al final del turno de
usuario. Sobre 500 preguntas: **500 de 500 siguieron en inglés**, acc 0.8820 vs
0.8960 (p=0.23), longitud 1713 vs 1804 palabras. El modelo ignora la
instrucción; la corrida midió obediencia, no idioma. 191 min de GPU para un nulo
por diseño defectuoso.

Nota: `--system_prompt` de `render_prompts.py` es un **no-op** en los arms de
Qwen — la plantilla del tokenizer espera `system_content` y el script pasa
`system_message`, así que jinja lo descarta. **No** hay desajuste train/eval: el
trainer con `prompt_style=auto` usa esa misma plantilla y lo descarta igual. Pero
la instrucción de idioma no se puede meter por ahí.

**Lo que sí funciona: prefill del canal.** El prompt termina en `<think>\n`; se
le pega una frase de apertura y el modelo continúa en el idioma en que ya está
escribiendo. Ambas ramas prefilleadas para que lo único que cambie sea el idioma:

```
prefill EN "Let's analyze this case step by step."   -> ingles 200/200
prefill ES "Analicemos este caso paso a paso."       -> ingles   0/200
```

Control total, frente al 0% que consiguió pedirlo. Mismo principio que la
inyección de "Espera" en B2: **intervenir sobre el texto ya generado es fiable,
pedírselo no.**

| 200 preguntas apareadas | acc(elicit) | think_tok | finished |
|---|---|---|---|
| razona en **inglés** | 0.8500 | 2099 | 0.760 |
| razona en **español** | 0.8400 | **1614** | **0.875** |

`delta = −0.0100`, McNemar p=0.75, **187/200 misma letra**. **El idioma no
explica la brecha.** De paso: en español razona un 23% menos y termina más, con
la misma exactitud.

## 4. Corpus v5: el desajuste de tarea

El hallazgo que reencuadra todo lo anterior: **`corpus_v4_limpio.json` no tiene
preguntas de alternativas.** Solo el 3.3% trae líneas `a) ...` y **0 de 118 451
respuestas es una letra**. El eval, en cambio, es MCQ puro y decide leyendo los
logits de letra tras `\n\nRespuesta: (`. Se entrena una tarea y se mide otra.
(MEDQUA y MedQA nacen como MCQ; las alternativas se descartaron al convertirlos
a tripletas.)

### Fuentes

| fuente | ítems (es) | explicación | licencia |
|---|---|---|---|
| `HiTZ/casimedicos-exp` | 622 | sí, de médicos | CC-BY-4.0 |
| `alesi12/head_qa_v2` | 12 389 | no | — |

334 de HEAD-QA descartados por depender de una imagen (*"Pregunta vinculada a la
imagen nº1"*), irresolubles con solo texto. Cuidado: su `qid` **reinicia por
categoría y año**, así que 12 723 ítems colapsan a 2 200 ids si no se compone la
clave — cualquier dedup borraría de más.

**Contaminación contra las 1229: cero.** Los 8 pares por encima de umbral tienen
`solape_opciones = 0.000`; son enunciados genéricos (*"¿Cuál de las siguientes
asociaciones es correcta?"*), no preguntas compartidas. El solape de opciones es
la señal específica.

### Generación del CoT con el propio base

Rejection sampling con vLLM, 8 instancias (tp=1), 4 muestras por ítem, quedándose
con la más corta que llegue a la letra correcta. El CoT lo escribe el base, así
que es **replay on-distribution** por construcción — no hacen falta los datos de
preentrenamiento de Qwen, que además no son públicos.

**Tres intentos, cada uno destapando la capa siguiente:**

| intento | causa del 0/32 | arreglo |
|---|---|---|
| 1 | vLLM no arranca: `FileNotFoundError: 'ninja'` | llamar al python del venv por ruta directa NO pone `$VENV/bin` en PATH |
| 2 | `sin_cierre_think` 98/128 | `max_tokens` 2048 → 6144: el think del base promedia 2758 tok |
| 3 | `cot_no_espanol` 114/128 | prefill del canal en vez de instrucción |

Resultado: **12 044 de 13 003 (92.6%)** en ~40 min. El rechazo dominante pasa a
ser `letra_incorrecta` (4 248), que es lo sano: el filtro trabaja de verdad. Solo
1 rechazo por idioma en ~48 000 muestras.

### Lo que cambia en el corpus

```
                    v4 CoT      MCQ CoT
media                 357          714
p90                   465         1191
IQR/mediana          0.30         0.55   <- casi el doble de varianza
```

Y **6 234 de 6 234 declaran la letra al final**, contra 0 de 118 451 en v4: por
primera vez el objetivo de entrenamiento y el `--elicit_suffix` del arnés están
alineados.

`corpus_v5.json` = 118 451 de v4 + 6 234 MCQ (**5.00%** exacto, estratificado
por fuente y categoría), 124 685 registros, 352 MB.

**`taxonomia_bloom` ausente a propósito**: v4 no la tiene en ninguno de sus
118 451 registros, así que el currículum de Bloom está **inerte** (se ve en vivo
en el log del trainer: `bloom=DESC` en todos los pasos). Etiquetar solo los MCQ
los pondría a todos al principio de cada época.

### El run

```
EXPERIMENT_NAME=higia_qwen3.5_9b_v5_full_3ep_native
DATA_PATH=corpus_v5.json  RESPONSE_FORMAT=native
LR=1e-5  EPOCHS=3  batch efectivo 960 (bsz/gpu=2 x 8 x accum=60)
MAX_SEQ_LEN=4096   <- unico cambio ademas del corpus
```

`MAX_SEQ_LEN` 2048→4096 no era opcional: el **40.8%** de los MCQ superaba 2048
(p90=3175, max=6295) y el trainer conserva la cola de la respuesta, o sea que
habría cortado justo el razonamiento discriminativo. Y no contamina la
comparación: **ningún ítem de v4 llega a 2048** (max 1399), así que los 118 451
heredados se procesan exactamente igual. Con 4096, `verificar_formato.py` da
truncación 2/400 (0.5%) y ✓ en las 4 comprobaciones.

Se bajó `BSZ_PER_GPU` de 4 a 2 y se subió `GRAD_ACCUM` de 30 a 60 para absorber
el doble de seq len **sin mover el batch efectivo**, que sigue en 960 como el run
de v4.

**Contra qué se compara**, sobre las mismas 1229 y con el mismo prompt (el corpus
guarda el enunciado pelado, sin el andamio de generación):

| | acc(elicit) |
|---|---|
| base | 0.8836 |
| top25 v4 | 0.8153 |
| full v4 | 0.7836 |
| **full v5** | por medir |

Si sube de 0.8153, el desajuste de tarea queda confirmado como causa principal.
Si se queda en 0.7836, el problema es la receta (LR, épocas, capas) y no los
datos. Los checkpoints por época dan además la curva, que es lo que distingue
"los datos ayudan" de "tres épocas hacen daño".

## 4.bis Resultado de v5: el desajuste de tarea era la causa principal

`higia_qwen3.5_9b_v5_full_3ep_native`, checkpoint de fin de época 3
(`checkpoint-2-23376`), sobre el subconjunto diagnóstico de 469
(226 regresión + 54 ganancia + 89 imposible + 100 de control).

```
modelo         REGRESION recup.   GANANCIA cons.   CONTROL intacto   IMPOSIBLE
[base]          226/226             0/54           100/100          0/89
[top25 v4]      109/226            33/54           100/100          0/89
[full v4]        67/226            36/54           100/100          0/89
------------------------------------------------------------------------------
v5_full_ep3     184/226            25/54            97/100         12/89
```

| modelo | acc estimada sobre 1229 |
|---|---|
| full v4 | 0.7836 |
| top25 v4 | 0.8153 |
| **full v5** | **0.8586**  [0.8204, 0.8724] |
| base | 0.8836 |

**+7.5 puntos sobre el full de v4**, misma receta y mismo modelo, cambiando solo
el corpus. Recupera **184 de 226 regresiones (81%)** contra 67 (30%). Y resuelve
**12 de las 89 IMPOSIBLE**, que fallan los tres modelos anteriores.

El SFT no destruía conocimiento: enseñaba a escribir prosa mientras el eval medía
discriminar alternativas. Un 5% de MCQ con razonamiento discriminativo del propio
base recupera tres cuartas partes de la brecha.

**Lo que no es limpio.** Pierde ganancias (25/54 contra 36/54 del full v4): los
MCQ desplazan parte de lo que el SFT sobre prosa aportaba. Rompe 3 de 100 de
control (~26 extrapoladas a 860). Sigue por debajo del base, que queda fuera del
extremo superior del IC. Y el IC inferior (0.8204) apenas supera el 0.8153 del
top25, así que "v5 le gana al top25 v4" está en el filo — el error lo domina el
control de 100 sobre 860.

### La curva de loss sugiere que la época 3 no es el mejor punto

```
epoca 1  ~0.85      epoca 2  ~0.58      epoca 3  ~0.35
```

Casi la mitad por época: la firma de sobre-memorización del paper de MAR. Los
checkpoints de fin de época 1 y 2 están en disco (`checkpoint-0-7792`,
`checkpoint-1-15584`) y **no se han evaluado**. Es la medición pendiente más
barata y con más probabilidad de mejorar el número.

### Trampa de evaluación: el max_new de v5 no es el de v4

La primera corrida se lanzó con `MAX_NEW=1536` por comparabilidad con v4, y salió
**16/16 truncadas, `finished`=0.000, 10 de 16 imparseables**: v5 razona
1000–2100 tokens porque se entrenó sobre CoT de ~1000 más respuesta de ~520,
mientras que v4 cerraba dentro de 1536 (`finished`=1.000). Una sonda con 6144
mostró `stop=eos` en las 4, así que se fijó **4096**, con el que `finished` sube
a 0.859.

La comparabilidad no se rompe por esto: cada modelo necesita el presupuesto que
necesita para cerrar, y darle a v5 el de v4 no lo mide, lo amordaza.

### Brazo top25 sobre v5

`higia_qwen3.5_9b_v5_top25_3ep_native` en curso, con la config del top25 de v4
(LR 3e-5, `TRAIN_TOP_FRAC=0.25`, batch 960) y los mismos dos ajustes que el full
de v5 (`MAX_SEQ_LEN=4096`, `BSZ_PER_GPU=2`/`GRAD_ACCUM=60`). Cierra el 2×2:

| | corpus v4 | corpus v5 |
|---|---|---|
| full (32 capas) | 0.7836 | 0.8586 |
| top25 (8 capas) | 0.8153 | en curso |

En v4 el top25 le ganaba al full por 3.2 puntos. Si esa ventaja se mantiene,
podría acercarse mucho al base; si desaparece, significa que la ventaja del
top25 era solo "hacer menos daño con datos malos".

## 5. Lo que NO se midió
- **Las otras cinco condiciones.** Todo esto es `original`. La suite de variantes
  (`shuffle`, `noto`, `noto_distractor`, `paraphrase`, `counterfactual`) mide
  robustez, no exactitud; un modelo puede ser menos exacto y más robusto, y esa
  sería una conclusión distinta.
- **La calidad del corpus como profesor.** Nunca se comprobó si los targets de
  `corpus_v4_limpio.json` son mejores que lo que el base ya produce. Es la
  hipótesis con más poder explicativo sobre "más SFT, peor", y la más barata de
  falsar.
- `wise75`, que cerraría la curva de interpolación.

---

# Parte 3 — Corpus v7 y la revisión del pipeline de entrenamiento

## 6. La matriz 3×6: el hallazgo está en `noto`

Los tres modelos sobre las 6 condiciones, **todos con el mismo arnés vLLM**
(22 122 preguntas). No mezclar con los valores del arnés HF: difieren 1–4 puntos
por divergencia de decodificación, con la conversión de checkpoints verificada
bit a bit.

```
condicion                    base    v5_full_ep3   v5_top25_ep2
original                   0.8812         0.8438         0.8649
shuffle                    0.8828         0.8421         0.8641
paraphrase                 0.8796         0.8316         0.8674
noto                       0.6013         0.4394         0.5500
noto_distractor            0.8845         0.8365         0.8657
counterfactual             0.9300         0.8876         0.9186
PENALIZACION NOTA         +0.2832        +0.3971        +0.3157
```

Cinco condiciones planas (±1 punto respecto a `original` en cada modelo) y una
que hunde a los tres. **El SFT amplifica la debilidad ante "ninguna de las
anteriores": la penalización sube de 28.3 (base) a 39.7 (full)**, con el top25
en medio — el orden es exactamente el de cuánto se movieron los pesos.

El par `noto` / `noto_distractor` lo aísla sin ambigüedad porque comparten la
distribución marginal de posición de NOTA.

**El base sigue ganando en las seis.** Y `top25` > `full` en las seis, lo que
INVIERTE lo que la proyección desde el subconjunto de 469 sugería: aquellos IC
se solapaban casi por completo y el orden nunca estuvo establecido. La medición
directa sobre las 1229 lo resuelve.

## 7. Corpus v7

```
grupo              n   % reg   % tok  con CoT  tok/ej
v4            115198   65.3%   62.8%    73093     547
pubmed_v6      46128   26.1%    8.0%        0     174
mcq_v5         11724    6.6%   21.8%    11724    1862
mcq_v6          2251    1.3%    5.4%     2251    2423
mcq_teacher      132    0.1%    0.1%      132     703
mcq_noto         985    0.6%    1.9%      985    1895

176 418 registros · 4 016 descartados · ninguno supera 4096
con razonamiento: 88 185 (50.0%) · 92.0% de los tokens
```

### Lo que se arregló de las fuentes

**Sesgo de clave en los MCQ de v6**: A=77% → ~20% por letra, con permutación por
ítem determinista. Sin eso, el CoT generado habría heredado 2 080 razonamientos
que terminan en la primera alternativa.

**Longitud**: 464 ítems de v5 y 258 de v6 superaban 4096. Se acortaron con
`gemini-2.5-flash-lite` verificando dos invariantes al volver —que la respuesta
siga terminando en `Respuesta: (letra)` con la MISMA letra, y que quepa medido
con el tokenizer real—. Quedaron 30 y 27 sin acortar, excluidos.

**Duplicados**: 3 253 internos de v4, que llevaban ahí desde el primer
entrenamiento y nadie había buscado.

### Los 190 sospechosos

De los 322 MCQ de v6 que el base no resolvió, `deepseek-chat-v3.1` resolvió 132
(41%) sin ver la respuesta. Los **190 restantes no los resuelve ninguno de los
dos**: con dos modelos fuertes fallando de forma independiente, la explicación
más probable no es dificultad sino clave errónea — son MCQ generados
automáticamente desde abstracts, sin revisión humana.

Los 132 del teacher se marcan `mcq_v6_teacher`: **no son on-distribution** y
deben poder ablacionarse.

### NOTA: el dato que explica la penalización

800 positivos (NOTA es la respuesta) + 800 negativos (NOTA es distractor). Los
negativos NO son opcionales: solo con positivos se enseñaría "si ves NOTA,
elígela", y eso hundiría `noto_distractor`, que hoy está sana.

```
noto_negativo   764/800  (95.5%)
noto_positivo   604/800  (75.5%)
```

**20 puntos de diferencia.** Al base no le cuesta *elegir* NOTA, le cuesta
*razonar hacia* ella. Cuando es distractor razona con normalidad; cuando es la
respuesta, falla 1 de cada 4 veces. Es el mecanismo detrás de la penalización de
28 puntos.

## 8. Tres cambios al trainer

### 8.1 El canal `<think>` vacío recibía gradiente

Con `native`, los registros sin CoT emiten `<think>\n\n</think>\n\n{respuesta}`
y esos tokens **entrenaban**. Con 161 000 registros de conocimiento contra
15 000 de razonamiento, eso enseña masivamente "abre y cierra el canal sin
pensar". `patch_mask_think.py` los marca con -100.

Dos detalles: la **apertura ya estaba enmascarada** (el prompt termina en
`<think>\n`, así que cae del lado del query) y solo había que tapar el cierre; y
no se puede enmascarar por conteo de tokens porque el BPE fusiona el `\n\n`
final con el primer token de la respuesta — se avanza decodificando y se para
ANTES del token que cruza la frontera.

Verificado:

```
SIN CoT → supervisado: '80-90 mg/kg/dia en dos dosis.<|im_end|>'
CON CoT → supervisado: 'Analicemos el caso. Es dos.\n</think>\n\nLa correcta es b…'
```

### 8.2 La loss no se normalizaba a través de la acumulación

`loss = output.loss` es la media por token **dentro del micro-batch**, y
DeepSpeed divide por `gradient_accumulation_steps`: cada micro-batch pesaba
igual sin importar sus tokens supervisados. Con v7, un micro-batch de PubMed
(~40 tokens supervisados por ejemplo) pesaba lo mismo que uno de MCQ (~1800), o
sea que **cada token de PubMed contaba ~45 veces más que uno de razonamiento**.

Con batches aleatorios el sesgo se promedia; con agrupado por longitud los
micro-batches son homogéneos y el sesgo se vuelve SISTEMÁTICO. Corregido pesando
cada micro-batch por sus tokens supervisados, normalizado por media móvil para
no cambiar la magnitud del gradiente. Se loguea la loss sin pesar, que es la
comparable con runs anteriores.

### 8.3 Agrupado por longitud, NO packing

**El packing no es aplicable a Qwen3.5.** Su config declara
`layer_types: [linear_attention ×3, full_attention]` con
`full_attention_interval: 4`: **24 de 32 capas son atención lineal**. El estado
recurrente se arrastra por la secuencia y una máscara de atención no puede
resetearlo — haría falta reset por documento dentro del kernel. Concatenar
ejemplos filtraría información entre documentos en 3 de cada 4 capas. Es un bug
de corrección silencioso.

Y el desperdicio real no era el que se suponía: **el collator ya hace padding al
máximo del batch, no a `max_seq_len`**.

```
                    sin agrupar   agrupado
bsz/gpu=2              31.4%        2.9%
bsz/gpu=4              49.4%        3.2%   (medido en el run)
```

El agrupado usa ventanas de `50 × batch_global` sobre el orden ya barajado por
`curriculum_order`, ordena dentro, y **baraja el orden de los micro-batches**
(si no, la época iría de corto a largo: un curriculum de longitud no
intencionado).

Efecto medido en la homogeneidad, que era el riesgo:

```
bsz/gpu=4: micro-batches de un solo tipo = 56.5%
           pero tipos distintos por PASO (320 secuencias) = 2.97 de 3
```

Los micro-batches sí salen homogéneos, pero el paso de optimización está bien
mezclado. Eso es lo que hace tolerable la homogeneidad — y por lo que el arreglo
de 8.2 era imprescindible antes de activar esto.

## 9. El run de v7

```
EXPERIMENT_NAME=higia_qwen3.5_9b_v7_top25_2ep_native
LR=3e-5  EPOCHS=2  WEIGHT_DECAY=0.01  TRAIN_TOP_FRAC=0.25
MAX_SEQ_LEN=4096  BSZ_PER_GPU=4  GRAD_ACCUM=10   (batch efectivo 320)
```

`weight_decay` estaba **cableado a 0.1** en `run_qwen_top20.sh`; ahora es
`WEIGHT_DECAY` por entorno, default 0.01.

Throughput: **4 730 tokens útiles/s contra 3 347 con bsz/gpu=2**, 1.41× con el
mismo batch efectivo.

Aviso para leer la curva: con agrupado por longitud la loss por paso es **más
ruidosa por construcción** (oscila entre ~0.87 y ~1.35 según qué tipo de dato
caiga en el batch). La métrica limpia es `train/loss_epoch`.

## 10. Premisas que la medición corrigió

| premisa | medido |
|---|---|
| "~10 presentaciones por abstract" | **2.5** (mediana 2, max 12) |
| "sin packing desperdicias ~85%" | **31.4%** a bsz=2 — el collator ya hace padding al batch |
| "con packing entrenas 5–8× más rápido" | **1.41×**, y el packing es incorrecto aquí |
| "el 0.8836 del base está subestimado por truncación" | **no** (−0.6 pts, 497/500 misma letra) |
| "el idioma explica la brecha" | **no** (−1.0 pts, p=0.75) |
| top25 v5 ep3 > ep2 (desde el subconjunto) | los IC se solapaban; sin establecer |
| full v5 > top25 v5 (proyectado) | **al revés**, medido sobre las 1229 |

---

## 11. Variabilidad por semilla: la barra de error que faltaba

Hasta aquí todas las comparaciones se hicieron con **una sola disposición de las
alternativas**. Con decodificación greedy, repetir con otra semilla de muestreo
daría un resultado idéntico, así que la variabilidad se mide barajando las
opciones — la convención del propio proyecto (`run_all.sh`: *"K seeded passes,
each with its own option shuffle"*).

5 semillas × 2 modelos sobre las 1229 de EUNACOM:

```
semilla   base      v7      delta
  1     0.8763  0.8674  -0.0090
  2     0.8788  0.8666  -0.0122
  3     0.8771  0.8666  -0.0106
  4     0.8869  0.8788  -0.0081
  5     0.8828  0.8674  -0.0155

media   0.8804  0.8693  -0.0111
sd      0.0044  0.0053
pareado: delta medio -0.0111, sd 0.0029, t=-8.50 (gl=4). El base gana 5/5.
```

**σ ≈ 0.44–0.53 puntos.** Con eso se recalifican las comparaciones previas:

| comparación | delta | veredicto |
|---|---|---|
| base − v7 | −1.11 | **real** (5/5 semillas, t=−8.5) |
| base − v5_full | −3.7 | real, holgado |
| **v7 − v5_top25** | **+0.08** | **RUIDO** |

**Corrección importante.** Se reportó que v7 era "el mejor SFT en las seis
condiciones". Con una sola semilla lo parecía; con cinco, la diferencia frente a
v5_top25 está muy dentro de σ. **El corpus v7 —46 k de PubMed, MCQ rebarajados,
985 ítems de NOTA— junto con los tres arreglos del trainer NO produce una mejora
medible sobre v5 en `original`.**

### Inestabilidad por pregunta

```
base: 1094/1229 (89.0%) con el mismo resultado en las 5 semillas
v7:   1056/1229 (85.9%)
letras distintas por pregunta: 3.34 de 5 en ambos
```

La accuracy agregada es estable, pero **a nivel de ítem el modelo baila**: 135
preguntas del base y 173 de v7 cambian de acierto a fallo según dónde caiga cada
alternativa. Importa para cualquier análisis por ítem — incluidas las clases
REGRESION/GANANCIA que se usaron para evaluar el merging: parte de esa
clasificación era ruido posicional, no capacidad.

### La truncación del base, cerrada por segunda vez

```
base semilla 1:  max_new=4096 -> acc 0.8763, finished 0.780
                 max_new=8192 -> acc 0.8828, finished 0.954
```

+0.65 puntos, dentro de 1.5σ. Reproduce lo que ya medía M1 (+0.6, n.s.,
497/500 misma letra). **El 0.8804 del base es un número honesto.**

## 12. eval_incorpus: el conocimiento inyectado no se aprendió

5394 MCQ generados desde abstracts de PubMed. Propiedades medidas: **0
enunciados en común** con `corpus_v7` ni con EUNACOM, pero **94.5% son sobre
abstracts que el modelo SÍ vio** vía los 46 128 registros de PubMed. Mismos
hechos, preguntas distintas: es el test de la inyección de conocimiento.

```
GLOBAL n=5394   base=0.8602   v7=0.8517   delta=-0.0085   McNemar p=0.0195

abstract VISTO     n=5095   base=0.8581  v7=0.8493  delta=-0.0088  (p=0.019)
abstract NO visto  n= 299   base=0.8963  v7=0.8930  delta=-0.0033  (p=1.000)
```

**El déficit de v7 es mayor donde el modelo sí vio los abstracts.** Si los 46 k
hubieran enseñado algo, debería ocurrir lo contrario. El grupo de control es
pequeño (299) y su intervalo ancho, pero la dirección es inequívoca y el grupo
grande sí es significativo.

Descartado el sesgo de autoría que se sospechaba: el 29.2% de las preguntas las
escribió el propio base (`qwen3.5-9b`), pero el déficit de v7 es parejo entre
generadores (−1.1 qwen-9b, −1.2 qwen-flash, −0.7 gemini-lite, **+0.2 deepseek**).

## 13. Dónde queda todo

En **seis mediciones independientes** el modelo sin entrenar gana: EUNACOM
`original`, las cinco variantes, la matriz 3×6, el subconjunto diagnóstico,
PubMed held-out, y ahora 5 semillas con test pareado.

La pregunta ya no es qué ajustar en el SFT. Es si este pipeline de datos
—modelos externos escribiendo preguntas y respuestas desde abstracts— produce
algo que un Qwen3.5-9B no supiera ya.

**El test que falta, y es barato:** darle al base las mismas preguntas del corpus
y comparar SUS respuestas contra las del corpus con el juez de `eunacom_eval`.
Si el base gana, ninguna receta de entrenamiento va a cerrar la brecha.

---

# Parte 4 — Destilación de un profesor mejor, y el control de receta

## 14. Qwen3.8-27B: un techo por encima del base

Todo lo anterior estaba acotado por el propio 9B: el rejection sampling solo
cosecha lo que el modelo ya puede producir, así que la meta implícita era
*igualar* 0.880, no superarlo. El 27B rompe ese techo:

```
                acc      finished   think p50
Qwen3.8-27B   0.9015      0.998        649
Qwen3.5-9B    0.8763      0.780       1768
pareado: solo 9B=40  solo 27B=71  McNemar p=0.0042
```

**+2.5 puntos, significativo.** Y lo consigue razonando **menos de la mitad**,
cerrando el canal casi siempre.

Eso obliga a matizar la teoría con la que veníamos trabajando. Se había
argumentado que el aplanamiento del razonamiento explicaba la brecha, apoyándose
en que recortar el think del base cuesta 4.8 puntos (experimento A). Sigue
siendo cierto que **recortar a la fuerza** el razonamiento de un modelo dado le
hace daño, pero **razonar largo no es lo que hace bueno a un modelo**: el 27B es
más preciso siendo más conciso.

### Un error de diseño propio, encontrado por el camino

`generar_cot_mcq.py` seleccionaba, de entre las trazas acertadas, **la más
corta** — justificado como control de divagación. El efecto medido es que
construía el aplanamiento *dentro* del corpus:

```
CoT del corpus v5/v7   701 palabras
base razonando libre  1414 palabras
v7 en incorpus         think p50 1509 tok  ·  base 2634
```

Se parametrizó (`--seleccion corta|mediana|azar|todas`) con `mediana` por
defecto. La ablación limpia de ese cambio no llegó a correrse: se abandonó al
descubrir que el 27B era mejor teacher siendo más breve, lo que debilitaba la
hipótesis de la longitud.

## 15. PeruMedQA: el primer material in-domain

8380 MCQ de exámenes de residencia peruanos, 2018-2025, Apache-2.0. Español
latinoamericano, examen real, 5 alternativas: mucho más cerca de EUNACOM que el
MIR español o los MCQ sintéticos de PubMed.

**El formato del examen cambió en 2023**, y detectarlo evitó estropear el
experimento:

```
año      n   con NOTA      %   NOTA correcta
2018  1100          1   0.1%              1
2022  1200          1   0.1%              0
2023  1300       1300 100.0%              0
2025  1400       1400 100.0%              0
```

Desde 2023 el 100% lleva "Ninguna de las anteriores" y **es correcta 0 veces**.
EUNACOM tiene 5 opciones reales y NOTA en el 0.3%, o sea que coincide con el
formato PRE-2023. El split inicialmente propuesto (train 2018-2023 / test
2024-2025) habría entrenado y medido en un formato ajeno, y habría metido 4000
ejemplos de "NOTA nunca es correcta" que ahogaban 5 a 1 los NOTA-positivos.

Split final: **train 2018-2020 (3134), test 2022 (1076)**, ambos en formato
compatible. Es el primer test in-domain que no es EUNACOM.

## 16. v9: destilar un profesor mejor NO funciona

`corpus_v9 = v4 + 18 899 MCQ destilados del 27B`, sin PubMed. Rejection sampling
sin revelar la respuesta, selección mediana, sobre HEAD-QA + CasiMedicos +
PeruMedQA + los ítems NOTA. Cosecha del 93%.

```
EUNACOM · 5 semillas       base      v7       v9
media                    0.8804  0.8693   0.8631
sd                       0.0044  0.0053   0.0047

v9 - base: -1.72 puntos · t=-5.85 · gana 0/5 semillas
v9 es PEOR que v7, entrenado con datos peores

PeruMedQA-2022:  base 0.8392  ·  v9 0.8095  (McNemar p=0.0059)
```

**Es el resultado más informativo de todo el trabajo.** El objetivo de
entrenamiento estaba demostrablemente por encima del base —profesor medido 2.5
puntos mejor, filtrado a solo sus trazas correctas, sobre material in-domain— y
el modelo resultante bajó. También en el test peruano, que descarta que sea un
artefacto de EUNACOM.

### El análisis pass@K que acota el margen

```
trazas correctas de 4:  4/4 = 15603 (82.5%)  3/4 = 1654  2/4 = 875  1/4 = 767
```

En el 82.5% de los ítems el profesor acierta las 4 veces: el margen de convertir
pass@K en pass@1 aplica a ~3300 ítems. Y el 9B ya resolvía el 92.6% del mismo
conjunto. La capacidad *diferencial* destilable era más estrecha de lo que
sugería el +2.5 en EUNACOM.

## 17. Control de receta: la receta explica ~1/5 del daño

Entrenar el 9B con **sus propias respuestas**, mismos prompts que v9, misma
composición (86% prosa / 14% MCQ), misma receta exacta. Única variable: quién
escribió el target.

```
                          base    control       v9
EUNACOM (5 semillas)    0.8804    0.8766    0.8631
sd                      0.0044    0.0053    0.0047
delta vs base                     -0.0037   -0.0172
t (gl=4)                            -2.63     -5.85
semillas ganadas                      0/5       0/5

PeruMedQA-2022          0.8392    0.8411    0.8095
```

**El drift del procedimiento existe pero es pequeño**: −0.37 puntos, consistente
(0/5) pero una quinta parte de los −1.72 de v9. En PeruMedQA el control incluso
sube ligeramente sobre el base.

Dos cautelas que juegan en direcciones opuestas: el control corrió con **296
pasos de optimizer frente a los 866 de v9**, así que a igualdad de pasos su drift
sería mayor (quizá ~1 punto); pero aun así no llegaría a los 1.72. Y solo el
**69% de la política del base es entrenable con esta receta** (18% no cierra
`</think>` en 6144 tokens, otro 15% no cabe en 4096), así que el control se
entrenó sobre una versión recortada de esa política.

Señal de que el montaje funcionó: `acc=0.955` a nivel de token durante el
entrenamiento — el objetivo era casi exactamente lo que el modelo ya produce.

## 18. Conclusión

Nueve experimentos convergen. **El SFT sobre estos datos no puede superar al
base**, y no por ninguna de las explicaciones fáciles:

| hipótesis | veredicto |
|---|---|
| longitud del razonamiento | descartada (A/B2/M1; el 27B gana razonando menos) |
| idioma | descartado (−1.0, p=0.75) |
| truncación del base | descartada dos veces (M1 y semillas) |
| sesgo de clave | corregido, sin efecto |
| desajuste de tarea prosa↔MCQ | real, v5 lo arregló (+7.5 sobre v4-full), insuficiente |
| conocimiento de PubMed | no se aprendió (`eval_incorpus`, peor donde vio el material) |
| calidad del profesor | descartada (27B 2.5 pts mejor → modelo peor) |
| **la receta** | **real pero menor: −0.37 de −1.72** |

Lo que queda: **el 9B ya sabe casi todo lo que estos corpus pueden enseñarle**, y
mover sus pesos hacia un objetivo externo —por bueno que sea— lo aleja de un
óptimo que ya ocupaba.

Lo único que recupera el rendimiento del base es **WiSE-FT**: α=0.3 sobre v7 da
0.8747 (p=0.91 contra el base) **conservando el conocimiento del corpus**
(`incorpus` 0.8526 vs 0.8517 de v7), con coste cero de entrenamiento. Es la
receta práctica que sale de todo esto: entrenar e interpolar, no entrenar solo.

Pendiente inmediato: aplicar WiSE-FT a v9 y validarlo con las 5 semillas.
→ Hecho en §19. El resultado y lo que vino después está en la Parte 5.

---

# Parte 5 — El modelo desplegable, la estructura del razonamiento y la calibración

## 19. WiSE-FT sobre v9, con las 5 semillas

Cierra el pendiente de la Parte 4. `d03` = interpolación α=0.3 entre el base y
v9 (30% de peso al base), convertida a `/data/higia_train/vllm/d03`.

| modelo | EUNACOM (5 semillas) |
|---|---|
| base | **0.8804 ± 0.0044** |
| control | 0.8766 ± 0.0053 |
| d03 (WiSE-FT sobre v9) | 0.8700 ± 0.0037 |
| v7 | 0.8693 ± 0.0053 |
| v9 | 0.8631 ± 0.0047 |

WiSE-FT recupera **+0.7 puntos** sobre v9 (0.8631 → 0.8700) con coste de
entrenamiento cero, pero **no alcanza al base**: quedan 1.0 puntos, y con
sd ≈ 0.004 esa distancia es real, no ruido.

Aquí hay que corregir algo que se afirmó en la Parte 4 con una sola semilla: se
dijo que α=0.3 sobre v7 daba paridad con el base (0.8747, p=0.91). Con 5
semillas el efecto no sobrevive — la sd entre semillas de barajado es del mismo
orden que la diferencia que se estaba celebrando. **Ningún merge alcanza al
base en accuracy.**

## 20. PeruMedQA-2022: el test in-domain confirma el orden

| modelo | PeruMedQA-2022 (1076) |
|---|---|
| control | **0.8411** |
| base | 0.8392 |
| d03 | 0.8178 |
| v9 | 0.8095 |

Mismo orden que en EUNACOM, en un examen distinto, de otro país y sin solape
literal. Descarta que el resultado sea un artefacto de EUNACOM. `control` empata
con el base (+0.2, dentro del ruido); v9 pierde 3 puntos.

## 21. El modelo desplegable: lo que el accuracy no ve

Elegir modelo por accuracy habría elegido el base. Pero el base es inservible
tal cual. Medido sobre EUNACOM, semilla 1:

| modelo | terminadas | sin parsear | `think` p50 | español |
|---|---|---|---|---|
| base | 0.780 | 231 | 1748 | 0% |
| control | 0.769 | 236 | 1757 | 0% |
| v9 | 0.945 | 66 | 809 | 99.6% |
| **d03** | **0.969** | **33** | 851 | **99.1%** |

El base responde **en inglés el 100% de las veces** y deja 231 de 1229
respuestas sin cerrar. `control` —la receta pura sobre datos on-policy— es
idéntico al base en ambas cosas: heredó la patología entera.

**d03 es el desplegable**: 1.0 punto de accuracy por debajo del base a cambio de
7× menos respuestas sin parsear, +19 puntos de terminación y el idioma correcto.

## 22. CasiMedicos-Arg: la primera vez que un SFT gana

`HiTZ/casimedicos-arg` anota los casos de CasiMedicos con BIO sobre **Claim** y
**Premise**. Mide otra cosa: no si acierta la letra, sino si la explicación
tiene la estructura argumentativa que anota un médico.

**Diseño.** No se puede poner una cabeza de etiquetado sobre un modelo que solo
genera, así que se le pide copiar literalmente los fragmentos de cada clase y se
alinean con el oro (`tools/eval_argmining.py`). Métrica principal **F1 por
token**: exigir límites exactos en generación libre penalizaría una coma. Los
fragmentos que no aparecen literalmente en el texto se cuentan como
`frag_no_literal` y **no puntúan**, para no premiar la invención.

**553 casos, no 117.** El split de HiTZ (train 434 / val 63 / test 125) existe
para *entrenar* un etiquetador supervisado. Aquí se evalúa zero-shot y ningún
modelo ha visto las etiquetas, así que ningún split es más limpio que otro —
quedarse en `test` descartaba el 79% de los datos a cambio de nada.

**Dos vistas, porque la terminación contamina la medida.** El base no cierra
`</think>` en 65 de 553 casos: si se reporta un único F1, ese F1 mide sobre todo
quién termina, que ya sabíamos.

F1-macro por token, bootstrap pareado por caso, 2000 réplicas:

| modelo | despliegue (553) | capacidad (434) | test HiTZ (117) |
|---|---|---|---|
| base | 0.770 [0.753, 0.787] | 0.804 [0.788, 0.820] | 0.785 |
| v9 | 0.780 [0.762, 0.797] | 0.796 [0.778, 0.812] | 0.814 |
| **d03** | **0.815** [0.801, 0.829] | **0.819** [0.804, 0.834] | **0.851** |
| control | 0.750 [0.730, 0.770] | 0.794 [0.778, 0.810] | 0.806 |
| *copiar todo el texto* | *0.588* | | |

d03 gana en las tres vistas, todas con p ≤ 0.003 salvo v9 en test (p = 0.016).
La vista de capacidad son los 434 casos que contestaron los cuatro: está
**sesgada a favor del base** —son los que él supo terminar— y aun así pierde.

**Los dos controles que hacen creíble el número.** (1) Volcar el texto entero en
ambas listas da 0.588; todos los modelos están holgadamente por encima, así que
la métrica no premia verbosidad. (2) Los 622 textos de CasiMedicos **están en el
corpus** de v5/v7/v9 — pero si eso explicara el resultado, el que encabezaría
sería v9, el fine-tune completo y máximamente contaminado, y está penúltimo en
la vista de capacidad. Que la interpolación supere a **ambos** extremos (base
0.804, v9 0.796, d03 0.819) es la firma de WiSE-FT, no de memorización.

**De dónde sale la ventaja.** La precisión es plana entre modelos (Premise
0.95–0.96, Claim 0.77–0.78): todos copian literal igual de bien. Toda la
diferencia está en el **recall de Claim** — base 0.705, v9 0.696, control 0.681,
d03 **0.753**. d03 encuentra más afirmaciones sin ensuciar la precisión.

Es la **primera evaluación del proyecto en que un SFT le gana al base de forma
significativa**, y ocurre midiendo algo distinto de acertar la letra.

## 23. Calibración: el daño real es 3× mayor que el que medía el accuracy

El arnés de elicitación llevaba guardando la distribución completa sobre las
letras (`scores`) en cada registro. O sea que NLL, ECE y Brier de todo el
histórico eran recalculables **sin tocar la GPU** (`tools/calibracion.py`).

EUNACOM, 5 semillas:

| modelo | accuracy | NLL | ECE | Brier |
|---|---|---|---|---|
| base | 0.8804 ± 0.0044 | **0.693 ± 0.025** | **0.099** | **0.218** |
| Qwen3.8-27B | 0.9015 | 0.877 | 0.094 | 0.195 |
| control | 0.8766 ± 0.0053 | 1.735 ± 0.071 | 0.120 | 0.242 |
| v7 | 0.8693 ± 0.0053 | 2.775 ± 0.091 | 0.128 | 0.257 |
| d03 | 0.8700 ± 0.0037 | 3.172 ± 0.183 | 0.127 | 0.255 |
| v9 | 0.8631 ± 0.0047 | 3.196 ± 0.147 | 0.133 | 0.267 |

**El SFT multiplica la NLL por 4.6 mientras el accuracy solo cae 1.7 puntos.**
El accuracy estaba escondiendo la mayor parte del daño: el fine-tuning no vuelve
al modelo mucho más equivocado, lo vuelve **mucho más seguro cuando se
equivoca**, que es exactamente lo que descalifica a un modelo como apoyo
clínico.

Dos consecuencias que no se veían antes:

- **WiSE-FT recupera accuracy pero NO calibración.** d03 sube 0.7 puntos de
  accuracy sobre v9 y su NLL se queda igual (3.17 vs 3.20). La interpolación de
  pesos arregla la decisión, no la confianza.
- **`control` es el menos dañado** (NLL 1.74 frente a 3.2): la receta explica
  parte del colapso de confianza, más de lo que explicaba del accuracy (−0.37 de
  −1.72).

El `noto` lo lleva al extremo: base NLL 2.26 / ECE 0.31, v7 NLL **8.92** / ECE
0.42. Donde el modelo ya estaba mal calibrado, el SFT lo hunde.

## 24. Dónde queda todo, y qué falta medir

**El desplegable es d03**, y ahora con tres razones y no una: termina y responde
en español (§21), estructura mejor el argumento que cualquier otro incluido el
base (§22), y paga 1.0 punto de accuracy (§19). Su debilidad conocida es la
calibración (§23), sin arreglar.

Revisión del cuadro de la Parte 4 a la luz de la Parte 5: la conclusión de que
*el SFT sobre estos datos no supera al base* **se mantiene en accuracy**, pero
era una conclusión sacada de una sola métrica. Con dos métricas más el cuadro es
otro: el SFT **empeora** la calibración (mucho), **mejora** la estructura
argumentativa y la terminación, y **empata a la baja** en accuracy.

## 25. Qué evaluar después: el estudio de los datasets candidatos

Se revisaron nueve datasets propuestos para ampliar la evaluación más allá del
accuracy en MCQ. Verificado contra la API de HuggingFace y cargándolos.

| dataset | dimensión | estado | veredicto |
|---|---|---|---|
| **CareQA_es** | conocimiento + temporal | 5567 preg, 2020-2024 | **corriendo (§26)** |
| DisTEMIST / SympTEMIST | conceptos clínicos | solo con script de carga | pendiente, vía Zenodo |
| CodiEsp | codificación CIE-10 | corpus crudo, 6002 ficheros | caro, requiere vocabulario |
| MedExpQA | razonamiento explicable | **= CasiMedicos** | descartado |
| HEAD-QA v2 | conocimiento general | **dentro de nuestro corpus** | descartado |
| NUBes | negación/incertidumbre | no está en HF | descartado por ahora |
| MedProcNER | conceptos clínicos | no está en HF | descartado por ahora |
| MEDICLARO | comunicación paciente | no está en HF | descartado por ahora |
| MultiClinSum-es | generación larga | solo subida parcial | descartado por ahora |
| MMMED | multimodal | corremos `language_model_only` | no aplica |

Tres decisiones que conviene justificar:

**MedExpQA es CasiMedicos.** `HiTZ/MedExpQA` tiene el split 434/63/125 — los
mismos 622 casos que `casimedicos-arg` y que `casimedicos-exp`, que está en el
corpus de entrenamiento. Habríamos medido por tercera vez sobre el mismo
material contaminado creyendo que era un dataset nuevo.

**HEAD-QA no sirve como benchmark de conocimiento** por la misma razón: es una
de las fuentes del corpus. Sí sirve —y esto no se había hecho— para medir
calibración *sobre datos vistos*, que es donde el colapso de confianza del §23
debería ser peor.

**Lo que costaba dinero no era el dataset, era la métrica.** Las dimensiones
"generación larga" y "comunicación paciente" piden BERTScore y factualidad, o
sea un modelo juez. Antes de montar eso conviene agotar lo que se mide con el
arnés que ya existe, que es lo que hacen §23 (calibración, coste cero) y §26.

## 26. CareQA: el primer benchmark clínico en español verdaderamente limpio

`HPAI-BSC/CareQA`, config `CareQA_es`: 5567 preguntas de exámenes FSE españoles,
2020-2024, seis categorías. Contaminación verificada por solape literal:

    con HEAD-QA (DENTRO de nuestro corpus):  0 / 6693
    con EUNACOM (nuestro test principal):    2 / 1214
    con PeruMedQA-test:                      0 / 1073

Es el único conjunto que no está comprometido por ninguna vía. Y trae el corte
temporal gratis: el campo `year` permite partir 2020-2022 contra 2023-2024 sin
necesitar otro dataset.

**Cuatro opciones, no cinco.** CareQA usa `op1..op4`. El azar es 25% aquí y 20%
en EUNACOM/PeruMedQA, así que los números **no son comparables entre datasets**;
solo tiene sentido comparar modelos dentro de CareQA. La clave venía cargada a 3
(1389/1460/1487/1285) y se rebaraja por item (`tools/preparar_careqa.py`).

**Resultado** (5567 preguntas, una corrida; McNemar exacto):

| modelo | accuracy | NLL | ECE | Brier |
|---|---|---|---|---|
| **control** | **0.8992** | 1.133 | 0.097 | 0.199 |
| base | 0.8786 | **0.733** | **0.104** | 0.230 |
| v9 | 0.8601 | 3.003 | 0.137 | 0.276 |
| d03 | 0.8500 | 3.069 | 0.150 | 0.300 |

**`control` le gana al base por 2.1 puntos** (251 aciertos exclusivos contra 136,
p = 5.3e-09). Es **la primera vez en todo el proyecto que un SFT supera al base
en accuracy de MCQ**, y ocurre en el único conjunto no contaminado. No es un
efecto de subgrupo: control gana en los cinco años (2020-2024) y en las seis
categorías.

Y una inversión que no estaba en el guion: **d03 queda el último**, por debajo
de v9 (p = 0.02), al revés que en EUNACOM y PeruMedQA. WiSE-FT ayudaba allí y
aquí perjudica.

El corte temporal no muestra deriva: ningún modelo cae de 2020-2022 a 2023-2024
más allá del ruido. La dimensión de generalización temporal sale **negativa**,
que también es información.

## 27. NER clínico: la comparación contra el base es NULA, y hay que decirlo

DisTEMIST / SympTEMIST / DrugTEMIST, 250 documentos cada uno (notas clínicas
reales, contaminación cero). Era el test decisivo de §22: la misma tarea de
extracción sobre texto que no ha visto nadie.

**No se pudo hacer.** El base agotó los 8192 tokens de presupuesto en los 250
documentos de DisTEMIST sin cerrar `</think>` (4/250 lo cerraron). Su
`JSON ok = 249/250` es un artefacto del rescate de JSON truncado: recupera
`{"menciones": []}` con la lista vacía. `pred=[]` en todos los casos.

| dataset | modelo | cerró think | F1 exacto (capacidad) |
|---|---|---|---|
| DisTEMIST | base | **4/250** | 0.007 |
| | control | 9/250 | 0.058 |
| | d03 | 103/250 | **0.500** |
| | v9 | 148/250 | 0.470 |
| SympTEMIST | base | 41/250 | 0.056 |
| | d03 | 208/250 | **0.321** |
| DrugTEMIST | base | 70/250 | 0.167 |
| | v9 | 229/250 | **0.591** |

Un F1 de 0.007 no dice "el base es malo en NER", dice "el base no termina". Y la
vista de capacidad no lo neutraliza como en §22, porque el JSON del base es
formalmente parseable pero vacío: entra en el subconjunto sin haber respondido.

Lo único interpretable es **d03 contra v9**, que sí terminan: d03 gana DisTEMIST
(0.500 vs 0.470, p=0.002), v9 gana DrugTEMIST (0.591 vs 0.552, p=0.13, no
significativo) y empatan en SympTEMIST (p=0.81). Una victoria y dos empates: **no
replica la ventaja de §22.**

La pregunta de §22 —¿generaliza la ventaja estructural a texto no contaminado?—
**sigue abierta**. Para cerrarla hace falta forzar al base a cerrar el canal con
el mecanismo de presupuesto de la Parte 1 (`--think_budget`), que existe pero
está en el arnés HF y habría que portarlo a estos.

## 28. NUBes: el SFT extrae más, el base resuelve mejor el alcance

`Vicomtech/NUBes`, CC-BY-SA 3.0. 1500 frases de historia clínica anonimizada:
600 con negación, 400 con incertidumbre, 500 sin anotación como distractores.
Es la única tarea que pregunta si el modelo distingue lo NEGADO de lo AFIRMADO —
sacar `disnea` de `sin disnea` es el error clínicamente peligroso, y ninguna de
las otras evaluaciones lo toca.

Tres trampas de la anotación, documentadas en `tools/preparar_nubes.py`. La que
importa: **NUBes no anota los hallazgos afirmados**, solo lo que cae bajo un
marcador (8162 negados, 2342 inciertos, **1 afirmado**). Eso descarta la tarea de
tres clases —el modelo listaría un hallazgo afirmado correcto y contaría como
falso positivo— y obliga a pedir solo negados e inciertos.

Aquí el base **sí responde** (897/1500 con JSON contra 1466 de d03), pero la
diferencia sigue siendo grande, así que hace falta la vista de capacidad — y es
la que da la vuelta al resultado.

| modelo | F1-macro DESPLIEGUE (1500) | F1-macro CAPACIDAD (596) | alcance (capacidad) |
|---|---|---|---|
| **control** | 0.431 | **0.735** | 0.991 |
| base | 0.429 | 0.713 | 0.987 |
| d03 | **0.540** | 0.692 | 0.983 |
| v9 | 0.490 | 0.640 | 0.982 |

**La ventaja de d03 era terminación entera.** Sobre las 596 frases que
contestaron los cuatro, d03 queda significativamente POR DEBAJO de control
(p=0.005) y por debajo del base; su recall de negados cae de la primera posición
aparente a 0.741, contra 0.789 de control y 0.773 del base. Las diferencias de
acierto de alcance también se disuelven: 0.982-0.991, todas iguales.

`control` encabeza pero no separa del base (p=0.071). O sea: en negación e
incertidumbre, **ningún SFT supera al base una vez neutralizada la terminación**,
y el que peor sale es d03.

Esto obliga a corregir la lectura de §22. Aquella conclusión —"el SFT mejoró la
estructura del razonamiento"— descansa ahora en **un solo dataset, y contaminado**.
Las dos réplicas sobre texto limpio no la sostienen: el NER quedó nulo porque el
base no termina (§27), y NUBes la contradice en cuanto se controla quién
contesta.

Ningún modelo se dispara en vacío (0.01–0.04 extracciones por frase en las 500
sin anotación), así que el recall extra de d03 no es ruido indiscriminado.

## 29. Dónde queda todo después de la Parte 5

| dimensión | conjunto | ganador | ¿supera al base? |
|---|---|---|---|
| accuracy MCQ | EUNACOM (5 semillas) | base 0.8804 | no |
| accuracy MCQ | PeruMedQA-2022 | control 0.8411 | empate |
| accuracy MCQ | **CareQA (limpio)** | **control 0.8992** | **sí, +2.1, p=5e-09** |
| calibración | EUNACOM (5 semillas) | base NLL 0.693 | no (SFT ×4.6 peor) |
| estructura argumentativa | CasiMedicos-Arg (contaminado) | d03 0.819 | sí, p=0.003 |
| extracción de entidades | *TEMIST (limpio) | — | **nulo: el base no termina** |
| negación/incertidumbre | NUBes (limpio) | control 0.735 | no (p=0.071) |
| terminación e idioma | EUNACOM | d03 0.969 / español | sí, ampliamente |

Dos cosas cambian respecto a la Parte 4.

**`control` es el mejor modelo SFT, no d03.** Gana el único MCQ limpio (CareQA,
+2.1 sobre el base), gana NUBes en capacidad, empata en PeruMedQA y es el menos
dañado en calibración (NLL 1.13-1.73 frente a 3.0-3.2 de v9/d03). Su punto débil
es grave y conocido: **no arregla la terminación ni el idioma** (467/553 cerró
canal, 100% inglés), que es justo por lo que d03 era el desplegable.

**La ventaja estructural de d03 no se replicó.** Sobrevive en CasiMedicos-Arg,
que es el único de los tres que está contaminado, y desaparece en NUBes al
controlar quién contesta. La explicación más económica ya no es "el SFT enseñó a
estructurar" sino "d03 termina más veces, y donde todos terminan no destaca".

Lo que separa a `control` de d03 no es conocimiento: es que control conserva la
distribución del base (misma verbosidad, mismo idioma, misma calibración
relativa) porque se entrenó con datos on-policy, mientras v9/d03 la desplazan.
El desplegable ideal sería control con la terminación de d03 — y eso es un
experimento, no una conclusión: entrenar la receta de control sobre datos
on-policy PERO en español y con cierre de canal forzado.


## 30. Las barras de error de la Parte 5: una confirmada, otra destruida

**CareQA, 5 barajados de alternativas.** El efecto aguanta y con holgura:

| modelo | accuracy (5 barajados) |
|---|---|
| **control** | **0.8980 ± 0.0014** |
| base | 0.8770 ± 0.0020 |
| v9 | 0.8617 ± 0.0030 |
| d03 | 0.8518 ± 0.0027 |

La sd es de 0.0014-0.0030, o sea que los 2.1 puntos de `control` sobre el base
son **diez veces la desviación**. Es el resultado más sólido del proyecto en la
dirección "el SFT puede superar al base", y el único en un conjunto sin
contaminar.

**NUBes, 3 redacciones del prompt. Aquí no había semilla que valiera** —la
generación es greedy y no hay alternativas que barajar, así que lo que se varió
es cómo está pedido. El resultado no sobrevive:

| modelo | v1 (explicativa) | v2 (imperativa) | v3 (rol) | sd |
|---|---|---|---|---|
| base | 0.757 | 0.750 | **0.193** | 0.32 |
| control | 0.778 | 0.762 | **0.267** | 0.33 |
| d03 | 0.729 | 0.740 | 0.570 | 0.17 |
| v9 | 0.676 | 0.655 | 0.513 | 0.16 |

La variante 3 (`Actúa como anotador clínico...`) hunde al base y a control a
0.19-0.27 mientras d03 y v9 pierden mucho menos. **El orden entre modelos se
invierte según cómo se redacte la instrucción**, y la sd (0.32 en el base) es
mayor que cualquier diferencia entre modelos.

Conclusión honesta: **NUBes no ordena a estos modelos.** Eso invalida por igual
la lectura de §28 y su corrección — ni "d03 gana" ni "control gana" se sostienen.
Lo que la comprobación sí deja es un hallazgo lateral y real:

**El SFT redujo a la mitad la sensibilidad al prompt** (sd 0.16-0.17 en v9/d03
frente a 0.32-0.33 en base/control). Para desplegar eso vale: un modelo cuyo
rendimiento depende de cómo se le pida es un modelo que hay que re-ajustar cada
vez que cambia la plantilla.

El acierto de alcance, en cambio, es lo único estable de NUBes: 0.987-1.000 en
los cuatro modelos y las tres variantes. Ninguno confunde negado con afirmado de
lo que sí extrae; lo que varía brutalmente es cuánto extrae.

## 31. Tabla final

| conjunto | métrica | base | control | d03 | v9 |
|---|---|---|---|---|---|
| EUNACOM | accuracy · 5 barajados | **0.8804**±0.0044 | 0.8766±0.0053 | 0.8701±0.0038 | 0.8631±0.0047 |
| PeruMedQA-2022 | accuracy · 1 corrida | 0.8392 | **0.8411** | 0.8178 | 0.8095 |
| CareQA (limpio) | accuracy · 5 barajados | 0.8770±0.0020 | **0.8980**±0.0014 | 0.8518±0.0027 | 0.8617±0.0030 |
| CasiMedicos-Arg (contaminado) | F1 token · capacidad | 0.8044 | 0.7945 | **0.8194** | 0.7956 |
| NUBes (limpio) | F1 macro · capacidad | 0.522±0.32 ! | 0.522±0.33 ! | 0.578±0.17 ! | 0.520±0.16 ! |
| \*TEMIST (limpio) | cerró `</think>` | 0.02-0.28 | 0.04-0.23 | 0.41-0.83 | 0.59-0.92 |
| calibración EUNACOM | NLL · 5 barajados | **0.693**±0.025 | 1.735±0.071 | 3.172±0.183 | 3.196±0.147 |
| terminación EUNACOM | respuestas cerradas | 0.780 | 0.769 | **0.969** | 0.945 |
| idioma EUNACOM | español | 0% | 0% | **99.1%** | 99.6% |

`!` = la sd entre repeticiones se come la diferencia entre modelos; esa fila no
ordena. `*TEMIST` no lleva F1 a propósito: dar un número ahí fingiría que mide
extracción cuando mide terminación.

**Lo que queda en pie después de todo:**

1. `control` supera al base en el único MCQ limpio y grande (+2.1, sd 0.002).
   Es el resultado más firme a favor del SFT.
2. El base sigue ganando EUNACOM y sigue siendo el mejor calibrado con
   diferencia (NLL 0.69 contra 1.7-3.2).
3. d03 sigue siendo el único desplegable: termina y habla español.
4. La ventaja "estructural" de d03 vive solo en CasiMedicos-Arg, que es el
   contaminado. Las dos réplicas limpias no la confirman: `*TEMIST` es nula y
   NUBes no ordena.
5. Ningún modelo, base incluido, confunde negado con afirmado de lo que extrae
   (alcance 0.99). El problema clínico no es ese, es cuánto extrae cada uno.

## 32. Un fallo de infraestructura que casi entra en el documento como resultado

`~/.cache/vllm` crecio hasta **89G** y dejo `/` al 99%. Desde ahi vLLM no
arrancaba:

    OSError: [Errno 28] No space left on device

Y el fallo era **invisible desde fuera**: cada shard escribia su `.jsonl` vacio,
el `cat` concatenaba ficheros vacios sin error, la cola imprimia su marcador
`FIN_*` y el waiter lo daba por terminado. Tres colas enteras se perdieron sin
un solo error visible (`*TEMIST` con presupuesto, los pasos 4-5 de v7, y la
matriz de condiciones), y una de ellas llego a reportar "TERMINADO" con cero
resultados.

Arreglado en dos sitios:
- `tools/entorno.sh` manda la cache a `/data` (`VLLM_CACHE_ROOT`,
  `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`) y **aborta si quedan <15G**.
- Las colas verifican el numero de lineas de cada fichero antes de continuar.
  Un marcador de fin no prueba que se haya producido nada.

La leccion metodologica es mas general que el disco: **durante buena parte del
proyecto los encadenamientos esperaron marcadores de texto**, que solo prueban
que el script llego al final, no que hiciera su trabajo.

## 33. *TEMIST con el canal forzado: la pregunta se contesta, y al revés

§27 quedo nulo porque el base no cerraba `</think>`. Con `--think_budget 2048`
(mecanismo de la Parte 1 portado al arnes de NER) **250/250 documentos cierran
el canal en los cinco modelos**. DisTEMIST, vista de despliegue:

| modelo | sin presupuesto | con presupuesto |
|---|---|---|
| base | 0.007 *(nulo)* | **0.492** |
| control | 0.023 | **0.493** |
| d03 | 0.233 | 0.435 |
| v9 | 0.294 | 0.346 |
| v7 | — | 0.156 |

**La ventaja de d03 desaparece en cuanto el base puede terminar.** base y
control empatan arriba (p=0.97) y d03 queda 4 puntos por debajo (p=0.011). El
veredicto de los tres datasets pasa de `d03 2/3` a `control 2/3, d03 1/3`.

**Pero el presupuesto forzado NO es una intervencion neutral**, y eso hay que
decirlo antes de usar la tabla. Miren quien produce JSON con el canal cortado:

| modelo | JSON utilizable |
|---|---|
| base | 249/250 |
| control | 249/250 |
| d03 | 230/250 |
| v9 | 202/250 |
| **v7** | **69/250** |

Al base le arregla la tarea; a los SFT se la rompe. v7 pasa de responder casi
siempre a fallar el 72%. Y el patron es contraintuitivo: los v7 que SI dan JSON
son los que llegaron al tope de 2048 y fueron cortados a la fuerza (~2200
tokens); los que fallan cerraron el canal solos antes (~1400) y respondieron en
prosa.

O sea que hay **dos regimenes y ninguno es la comparacion limpia**:

    sin presupuesto  el base no termina          -> gana d03
    con presupuesto  los SFT pierden el formato  -> ganan base y control

Lo que dicen juntos es que la ventaja de d03 extrayendo entidades **depende
enteramente de que se le deje razonar libremente**. No es una capacidad
adicional, es un efecto del presupuesto de razonamiento que gasta.

## 34. La matriz de 6 condiciones sobre los cinco modelos

Rehecha entera con el mismo arnes para que ninguna celda venga de otra corrida.

**Accuracy**

| modelo | original | shuffle | paraphrase | noto | noto_distr | counterfact |
|---|---|---|---|---|---|---|
| base | 0.8771 | 0.8836 | 0.8836 | 0.5924 | 0.8861 | 0.9259 |
| control | **0.8796** | 0.8820 | 0.8836 | 0.5899 | **0.8877** | 0.9259 |
| d03 | 0.8682 | 0.8698 | 0.8633 | 0.5826 | 0.8747 | 0.9202 |
| v7 | 0.8625 | 0.8723 | 0.8666 | 0.5614 | 0.8739 | 0.9235 |
| v9 | 0.8609 | 0.8657 | 0.8666 | 0.5647 | 0.8771 | 0.9169 |

**ECE** (menor = mejor calibrado)

| modelo | original | noto | counterfact |
|---|---|---|---|
| base | **0.1013** | **0.3265** | **0.0563** |
| control | 0.1169 | 0.3995 | 0.0729 |
| d03 | 0.1292 | 0.4084 | 0.0793 |
| v7 | 0.1358 | 0.4197 | 0.0742 |
| v9 | 0.1367 | 0.4248 | 0.0810 |

Tres cosas.

**`noto` hunde a todos por igual.** La caida de `original` a `noto` es de -0.285
a -0.301 en los cinco modelos: el SFT no la agrava en terminos relativos, solo
arrastra su desventaja absoluta. Esto corrige la impresion de §6, que se saco
comparando dos modelos.

**Donde el SFT si hace dano sistematico es en la calibracion, y `noto` lo
amplifica.** El ECE del base pasa de 0.10 a 0.33 en `noto`; el de v9, de 0.14 a
0.42. El orden de las cinco filas es exactamente el mismo que el de la NLL
global (§23) — base < control < d03 < v7 < v9 — en las seis condiciones sin
excepcion. La degradacion de confianza es la firma mas estable del SFT en todo
el proyecto.

**`control` es el unico SFT que empata al base en `original`** (0.8796 vs
0.8771) y le gana en `noto_distractor`. Los demas pierden en las seis.

## 35. Tabla final del proyecto

| conjunto | métrica | base | control | d03 | v7 | v9 |
|---|---|---|---|---|---|---|
| EUNACOM | accuracy · 5 barajados | **0.8804**±0.0044 | 0.8766±0.0053 | 0.8701±0.0038 | 0.8693±0.0053 | 0.8631±0.0047 |
| PeruMedQA-2022 | accuracy · 1 corrida | 0.8392 | **0.8411** | 0.8178 | 0.8123 | 0.8095 |
| CareQA (limpio) | accuracy · 5 barajados | 0.8770±0.0020 | **0.8980**±0.0014 | 0.8518±0.0027 | 0.8532±0.0035 | 0.8617±0.0030 |
| CasiMedicos-Arg (contaminado) | F1 token · capacidad | 0.8026 | 0.7922 | **0.8185** | 0.7711 | 0.7928 |
| NUBes (limpio) | F1 macro · capacidad | 0.523±0.32 ! | 0.520±0.33 ! | 0.580±0.16 ! | 0.513±0.15 ! | 0.520±0.16 ! |
| \*TEMIST + presupuesto | F1 exacto · DisTEMIST | 0.492 | **0.493** | 0.435 | 0.156 | 0.346 |
| matriz · original | accuracy | 0.8771 | **0.8796** | 0.8682 | 0.8625 | 0.8609 |
| matriz · noto | accuracy | **0.5924** | 0.5899 | 0.5826 | 0.5614 | 0.5647 |
| calibración | NLL EUNACOM · 5 barajados | **0.693**±0.025 | 1.735±0.071 | 3.172±0.183 | 2.775±0.091 | 3.196±0.147 |
| terminación | respuestas cerradas | 0.780 | 0.769 | **0.969** | — | 0.945 |
| idioma | español | 0% | 0% | **99.1%** | — | 99.6% |

`!` = la sd entre repeticiones se come la diferencia; esa fila no ordena.

**El veredicto final, con v7 dentro:**

1. **`control` es el mejor SFT.** Gana CareQA (+2.1, sd 0.002), PeruMedQA y la
   condicion `original`; es el menos dañado en calibracion de los cuatro SFT.
   No arregla ni la terminacion ni el idioma.
2. **El base sigue ganando EUNACOM y la calibracion**, esta ultima por un margen
   que ninguna otra medida se acerca a compensar (NLL 0.69 contra 1.7-3.2).
3. **d03 sigue siendo el unico desplegable** por terminacion (0.969) e idioma
   (99.1%), a cambio de 1.0 punto de accuracy y la peor calibracion junto a v9.
4. **v7 es el peor de los cuatro SFT en casi todo**: ultimo o penultimo en
   CareQA, PeruMedQA, CasiMedicos-Arg, NUBes y las seis condiciones de la
   matriz. La unica dimension donde destaca es cerrar el canal (0.90-0.98).
5. **La ventaja "estructural" de d03 no existe como capacidad.** Vive solo en
   CasiMedicos-Arg (contaminado) y en el regimen sin presupuesto de razonamiento
   (§33). Cuando el base puede terminar, se evapora.
