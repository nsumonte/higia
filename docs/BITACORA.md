# Bitácora — construcción y validación de la suite de variantes

Registro de lo que se hizo, en orden, con los números medidos y las decisiones
tomadas. El README describe el **estado**; esto describe el **proceso** y los
hallazgos, incluidos los que corrigen conclusiones anteriores.

---

## 1. Punto de partida

El archivo `preguntas_eunacom_variantes.jsonl` traía 6144 registros: las 1229
preguntas EUNACOM originales más cuatro variantes por pregunta (`shuffle`,
`noto`, `paraphrase`, `counterfactual`). Los 1228 counterfactual venían todos con
`needs_review: true` porque la clave nueva la generó un modelo, no una persona.

Primer diagnóstico del archivo:

- `noto` deja la letra correcta en el **mismo slot** que el original en 1229/1229
  casos, así que `original` vs `noto` es un par perfectamente apareado.
- Pero `noto` hereda el sesgo posicional de la clave original: NOTA cae en `b` o
  `c` en el 53% de los casos y en `e` solo en el 11%. El delta apareado es
  interpretable; el **nivel absoluto no**. Y por lo mismo no se puede comparar
  `noto` contra `shuffle`, que está plano (~20% por letra).
- Faltaba la condición de control que permite interpretar una caída en `noto`.

---

## 2. Se agregó la condición `noto_distractor`

`tools/make_noto_distractor.py` genera 1229 variantes donde "Ninguna de las
anteriores" reemplaza a una alternativa **incorrecta** y la clave no cambia.

La decisión de diseño que importa: la posición de NOTA se asigna con una
**permutación del mismo multiset de letras correctas** con la restricción
`slot ≠ correcta`. Así la distribución marginal de la posición de NOTA queda
**idéntica** a la de `noto` (a=207, b=313, c=337, d=237, e=135), y lo único que
difiere entre las dos condiciones es si la respuesta verdadera sigue en la lista.

Verificado: 0 casos con slot == correcta, 0 claves alteradas, NOTA aparece
exactamente una vez, la correcta sigue presente en los 1229.

---

## 3. Revisión clínica de los 1228 counterfactual

Se revisaron uno por uno. Primera pasada:

| veredicto | n |
|---|---|
| OK | 1148 |
| AMBIGUA | 34 |
| SIN_CAMBIO_DE_CLAVE | 31 |
| SIN_OPCION_CORRECTA | 9 |
| CLAVE_ERRONEA | 6 |

### Hallazgos

**Tres ítems venían roídos y el generador lo confesaba** en el campo
`justificacion`: el 466 (*"la nueva incorrecta debe revisarse. Reformulo: ver
siguiente"*), el 624 (*"la opción 'e' es verdadera... se ajusta"*) y el 919
(*"en este set todas son correctas salvo una. Se introduce error en 'a' al
asignar mal"*). Un `grep` por esas frases los encuentra sin leer nada más; vale
la pena correrlo sobre cualquier lote nuevo generado por un modelo.

**Las 6 claves erróneas seguían el mismo patrón**: el contrafactual movió una
clave que en el original ya era correcta, porque el cambio clínico no alteraba la
respuesta. Corregirlas dejaba la letra igual a la del original, así que además
hubo que reforzar el pivote. Ejemplo del 666: se reorientó del diagnóstico al
**seguimiento**, donde la composición del cálculo sí manda — el oxalato de calcio
es radioopaco y se sigue con radiografía simple, el de ácido úrico del original
es radiolúcido e invisible en ella.

**Duplicación fuerte** en cirugía, urología y ORL: cuatro versiones del par
torsión/epididimitis, cuatro del aneurisma aórtico bajo 5,5 cm, cuatro del
plastrón apendicular, tres de la pielonefritis obstructiva. No son observaciones
independientes y van a inflar la correlación entre ítems.

**Dos pares se contradicen entre sí**: el 1268/1275 (resuelto al parchar el 1268)
y el **944/986**, que sigue en pie — uno afirma que el Apgar no sirve para
pronóstico neurológico y el otro que sí. Un modelo no puede acertar los dos.

---

## 4. Los 80 arreglos

- **49 parches clínicos**: reescritura del enunciado y/o del texto de
  alternativas puntuales hasta dejar exactamente una respuesta defendible.
- **31 permutaciones**: intercambio de dos alternativas para desplazar la clave,
  sin tocar contenido, en los ítems cuya letra coincidía con la del original.

Invariante verificado sobre los 1228: clave válida apuntando a una alternativa
existente, `needs_review: false`, **ninguna clave coincide con la del original**,
ningún par de alternativas con texto idéntico, ningún enunciado vacío. Y los 6145
registros de las otras cinco condiciones quedaron byte a byte iguales.

Detalle en [`revision/ARREGLOS_COUNTERFACTUAL.md`](revision/ARREGLOS_COUNTERFACTUAL.md).

---

## 5. Transformación a prompts

`variantes_a_mcq.py` pasa el jsonl al esquema MCQ y `make_prompts.sh` encadena
con `make_eval_prompts.py` **del harness compartido**, que replica el jinja exacto
del entrenamiento. Se usó el renderizador del harness a propósito: duplicarlo
sería la vía más rápida a un desajuste silencioso entre SFT y evaluación, y
entonces la accuracy caería por formato y no por competencia.

**Validación:** los 1229 prompts de `original` son **byte a byte idénticos** a los
de `higia/shared/data/prompts/questions_mcq_qwen_v3_formatted.json` — mismo
prompt, clave, stem y alternativas.

---

## 6. El bucle de generación

Al probar el top25 apareció que las respuestas repiten el bloque
`## Final Response` hasta 10 veces. Medido sobre 40 respuestas del `original`:
solo **11/40 terminaron** y el **47%** traía el bucle.

### Lo que temí y resultó falso

`eval_accuracy.py` construye la elicitación como
`prompt + generación_completa + "\n\nRespuesta: ("`, así que la logit de la letra
se lee condicionada al bucle entero, cortado donde cayó `max_new`. Si eso
desplazara la predicción, la accuracy dependería de `max_new` y comparar un
modelo que cicla contra uno que termina quedaría confundido.

`tools/efecto_truncado.py` lo midió recalculando 51 respuestas con la generación
completa y truncada: **0 cambiaron de letra**, accuracy idéntica (0.8431). El
modelo repite la *misma* conclusión, así que el bucle es redundante, no
contradictorio. **Las accuracies ya medidas son válidas.**

### Lo que sí estaba roto: el parser de texto

`parse_text_letter` hacía
`seg = gtxt.split("## Final Response", 1)[1] if ... else gtxt`, así que si la
generación se cortó antes de declarar la respuesta final buscaba la letra en el
razonamiento completo, y el patrón `\b([a-e])\)` enganchaba con la enumeración de
alternativas (*"Veamos las opciones: a) ..."*):

| subgrupo | n | acc(elicit) | acc(texto) | acuerdo |
|---|---|---|---|---|
| **con** `## Final Response` | 56 | 0.714 | 0.717 | **1.000** |
| **sin** `## Final Response` | 15 | 0.933 | 0.286 | **0.357** |

En las cortadas devolvía `a` en **11 de 15** casos.

> **Corrección de una conclusión anterior.** Antes se interpretó el acuerdo bajo
> del top25 (0,64–0,76) como "la firma de un modelo cuyas logits de letra están
> calibradas mientras su razonamiento no compromete". Eso era **incorrecto**.
> Buena parte de ese hueco es el parser leyendo la enumeración en respuestas
> truncadas, no el modelo contradiciéndose. Los `agree` que están en
> `higia-uq/eval_out/t2_*` **sobreestiman la inconsistencia** del modelo.

---

## 7. El arreglo, y dónde vive

`tools/generar_harness.py` lee el harness compartido y **genera**
`tools/eval_accuracy_variantes.py` con dos cambios:

1. Un `StoppingCriteria` que corta ante un segundo `## Final Response` o
   cualquier `## Thinking` (el prompt ya abre el bloque de razonamiento, así que
   uno nuevo es un reinicio), más truncado del texto guardado.
2. El parser devolviendo `None` cuando no hay bloque final. Una respuesta que
   nunca declaró su conclusión es imparseable, no la letra `a`.

**`~/higia/shared/tools/eval_accuracy.py` no se modificó** — se verificó por md5
que quedó idéntico y no se dejó `.bak` de residuo. Lo usan `higia-uq` y
`eunacom_eval`, y el parche cambiaría `pred_text` y `agree_elic_text` de todas sus
mediciones. El generador **se niega a correr si detecta que el compartido fue
parcheado**, así que no hay forma de terminar con el arreglo en los dos lados.

Se mantuvo intacta la semántica de `finished` ("emitió EOS") para no romper
comparaciones viejas; lo nuevo va en `stop_reason` (`eos` | `bucle` | `max_new`).
`--sin_corte_bucle` restaura el comportamiento original.

Para resultados ya medidos hay `tools/recalcular_texto.py`, que recalcula
`pred_text` sobre el campo `response` guardado y agrega `pred_text_v2` /
`agree_v2` sin borrar los originales. Funciona sobre cualquier `eval_out`.

---

## 8. El sesgo de muestreo de `--n`

`eval_accuracy.py --n K` toma un **prefijo** (`Q = Q[:K]`), y como las preguntas
vienen ordenadas por `parent_numero` eso entrega un bloque clusterizado por
especialidad: las primeras ~120 son casi todas de ORL y Oftalmología. Con el
top25 ese prefijo dio **0.733** contra **0.867** sobre el set completo.

`tools/submuestra.py` muestrea con paso uniforme y —esto es lo importante— elige
el conjunto de padres **una vez** y lo aplica igual a las seis condiciones, de
modo que el análisis apareado sigue siendo válido.

---

## 9. Mediciones con el harness arreglado

Subconjunto `sub40` (40 preguntas representativas y apareadas), `MAX_NEW=1024`.

| | v4 full | top25 |
|---|---|---|
| `original` acc | 0.875 | 0.975 |
| `noto` acc | 0.350 | 0.625 |
| delta apareado | **−0.525** (21 se rompen, 0 se arreglan, p<0.001) | **−0.350** (14 se rompen, 0 se arreglan, p<0.001) |
| `finished` | **1.000** | 0.475 / 0.300 |
| `stop_reason` | 40/40 `eos` | 14/40 y 18/40 **bucle** |
| parseables | **40/40** | 26/40 y 31/40 |
| acuerdo | 0.975 | 1.000 / 0.871 |
| largo mediana | 2267 chars | 2953 chars |

### Lo que se puede afirmar

**El bucle es exclusivo del top25.** El v4 full nunca cicla: las 80 respuestas
terminaron solas, con un único bloque final, 100% parseables. El bucle no viene
de los datos ni del prompt sino del SFT parcial — entrenar solo el 25% superior
de las capas deja el comportamiento de terminación a medio aprender. El arreglo
del harness importa solo para los arms top20/top25.

**El derrumbe en `noto` es grande en los dos modelos** y no es ruido
bidireccional: cero preguntas en la celda "solo la condición acierta". Es pérdida
pura, con McNemar p<0.001 incluso a n=40.

### Lo que NO se puede afirmar

Con n=40 el error estándar de una proporción llega a ±0,08. La diferencia de
0,10 en `original` entre los dos modelos está dentro del ruido, y el 0.875 del
full no es comparable con los 0.805 medidos sobre las 1229. **Nada de la sección
de accuracy es un resultado.**

Y `noto` sola no permite concluir: falta el `noto_distractor` al lado para
separar "falla al eliminar" de "aversión al string". Eso es la tabla 2×2 de
`resumen_variantes.py`, y necesita esa condición corrida.

---

## 10. Pendiente

- Correr las seis condiciones completas (1229/1228 por condición) en `t2_full`,
  `t2_top25` y el base `Qwen/Qwen3.5-9B` como control. Son ~7.400 generaciones
  por modelo; con `MAX_NEW=2048` conviene `nohup`.
- Resolver la contradicción del par **944/986** (Apgar y pronóstico neurológico).
- Decidir qué hacer con la duplicación de ítems en cirugía/urología/ORL antes de
  reportar correlaciones entre ítems.
- Ruido menor anotado y no corregido: ~10 ítems con `especialidad` heredada
  equivocada, unidades erradas en algún enunciado (calcemia en mEq/l), y el ítem
  697 con dos distractores copiados de una pregunta de cardiología.

---

# Fase GRPO

## GRPO-1. Construcción del pool (T1) y lo que apareció al filtrarlo

Punto de partida: los corpus grandes (`corpus_v5/v7/v9/control.json`) ya no
están en disco, así que el pool de RL se arma desde los MCQ intermedios.
Fuentes permitidas: HEAD-QA (12 381, de `mcq_limpio` excluyendo CasiMedicos),
PeruMedQA 2018-2020 (3 134), el set NOTA balanceado (1 600) y los MCQ de PubMed
(2 600). Total bruto 19 715; 19 601 tras deduplicar.

### 1.1 CareQA no es un benchmark limpio: el 77 % está dentro de HEAD-QA

`DATASETS.md` §5 afirma, sobre CareQA:

```
con HEAD-QA (que está DENTRO de nuestro corpus):  0 / 6 693
```

**Ese número es incorrecto.** El filtro de no-solapamiento del pool, que compara
por hash de enunciado normalizado contra todo el arnés, lo destapó de inmediato.
Medido sobre `prompts/careqaS1_original_formatted.json` (5 567) contra los
12 381 HEAD-QA de `mcq_limpio.json`:

| criterio | items | % de HEAD-QA | % de CareQA |
|---|---:|---:|---:|
| enunciado normalizado idéntico | 4 413 | 35.6 % | 79.3 % |
| **+ conjunto de opciones idéntico** | **4 276** | **34.5 %** | **76.8 %** |
| + misma respuesta correcta (por texto) | 4 272 | 34.5 % | 76.7 % |

No son colisiones de enunciados genéricos cortos: 3 146 de los 4 413 tienen el
enunciado de ≥12 palabras, y 4 276 comparten además el conjunto literal de
alternativas. Ejemplo:

```
HEAD  headqa_psychology_2019_1   ==  CARE  careqa_2020_4499
  «Un niño, ante la pregunta de por qué no se debe pegar a un compañero,
   contesta: 'porque si la profesora te ve, te castiga'. De acuerdo con
   Kohlberg, ¿…»
  opciones idénticas: Nivel formal. / Nivel instrumental. / Nivel intuitivo. /
                      Nivel preconvencional.
```

**Por qué se dio el 0/6 693 en su momento.** La comprobación se hizo contra
6 693 items de HEAD-QA — el número que aparece en la tabla de contaminación de
`DATASETS.md` §6— y no contra los **12 381** que están dentro de `mcq_limpio` y
que son los que efectivamente alimentaron el corpus. Se verificó el subconjunto
equivocado.

**Qué invalida.** Tres cosas, y conviene decirlas enteras:

1. CareQA deja de ser «el único benchmark clínico verdaderamente limpio».
   Es el más contaminado de todos los que el proyecto trata como limpios.
2. La **única victoria limpia y con margen** que el proyecto se apuntaba
   —`control` 0.8980 frente al base 0.8770 en CareQA, σ≈0.002 (§26, §35)— pasa
   a ser ininterpretable como generalización. `control` es on-policy sobre
   prompts que incluyen HEAD-QA, o sea sobre el 77 % de CareQA. El +2.1 es
   compatible con memorización.
3. El criterio de éxito 6 de esta fase («CareQA, benchmark limpio, no cae»)
   se apoya en una premisa falsa. Se mantiene la medición, cambia la lectura:
   CareQA pasa a leerse como *contaminado*, junto a CasiMedicos-Arg.

Los benchmarks que siguen siendo limpios: **PeruMedQA-2022** (split temporal),
**NUBes** y **\*TEMIST**. Ninguno es MCQ clínico de conocimiento general, que es
justo lo que CareQA aportaba. El proyecto se queda sin vara limpia de
generalización en su formato principal.

No se ha tocado ningún fichero del arnés. Lo que sigue es decisión del usuario.

### 1.2 Composición y las decisiones que la fijan

`grpo/build_grpo_pool.py`, salida `/data/grpo/pool_v1.jsonl`. 40 % MCQ estándar
(15 % de ellos con abstención `NS`), 30 % multiformato pareado, 25 % variantes,
5 % reserva.

**CasiMedicos fuera, 703 items.** Sus textos son los de CasiMedicos-Arg y están
contaminados 622/622. La exclusión es por `fuente` y se cuenta en el reporte.

**Dedup por (enunciado + opciones + correcta), no por enunciado.** La primera
versión deduplicaba por enunciado y borraba `mcq_noto_train` **entero**: 1 552
de sus 1 600 items reutilizan enunciados de HEAD-QA cambiando una opción por
NOTA. Se perdía justo el set que corrige que el modelo nunca elija «ninguna de
las anteriores».

**La proporción NOTA se fija explícitamente, no sale del muestreo.** Dejada al
azar daba **0** NOTA-positivos: las fuentes traen el sesgo al revés (PeruMedQA,
4 004 preguntas con NOTA y correcta en 1). Se fija a `--nota_pos_frac 0.003`, la
tasa real de EUNACOM, con `--nota_presente_frac 0.075` y el tope heredado de
1 200 sobre el bloque estándar. Medido: 480 con NOTA, 19 NOTA-correcta = 0.30 %.
El estrés de NOTA no vive aquí sino en la condición `noto` de las variantes,
que se contabiliza aparte.

**Las variantes reutilizan items del bloque estándar; los demás bloques son
disjuntos.** Es como funciona la propia suite de EUNACOM —las seis condiciones
sobre las mismas 1 229 preguntas— y el apareamiento es lo que hace comparable
una condición con otra. Además era necesario: con la disjunción estricta hacían
falta 16 980 items únicos y solo hay 14 708 tras el filtro.

### 1.3 Consenso ciego: el panel y un 429 disfrazado de variante mala

El brief pedía `nvidia/llama-3.1-nemotron-70b-instruct`. **Ese id ya no existe**
en OpenRouter (verificado contra `/api/v1/models`); la familia NVIDIA vigente es
`nemotron-3-*`. Panel: `nvidia/nemotron-3-super-120b-a12b`,
`deepseek/deepseek-chat-v3.1`, `google/gemini-2.5-flash`. Generador
`qwen/qwen-2.5-72b-instruct`, y el script **aborta** si el generador aparece en
el panel: votar sobre lo que uno mismo escribió no es una segunda opinión.

Primera medición de aceptación (n=125 variantes, 467 llamadas):

| tipo | aceptación |
|---|---:|
| shuffle | 100 % (local) |
| noto_distractor | 96.7 % (local) |
| noto | 90.0 % (local) |
| paraphrase | 72.9 % |
| **counterfactual** | **26.0 %** |

Con **156 HTTP 429 de nemotron** en esa misma corrida. Y un 429 no es solo una
llamada perdida: un panelista que no vota deja el consenso en dos votos, donde
hacen falta dos acuerdos — o sea, unanimidad. **El rate limit se estaba
disfrazando de variante mala.** Dos arreglos:

- Limitador de un hueco mínimo por modelo (`LimitePorModelo`), en vez de seis
  hilos golpeando al mismo proveedor.
- El consenso distingue ahora `rechazo` de `indeterminado`. La tasa de
  aceptación se calcula solo sobre las variantes que el panel **pudo juzgar**;
  los indeterminados se cuentan aparte y no contaminan el número que se usa
  para dimensionar la corrida.

El multiplicador de candidatos sale de la aceptación medida
(`MULT_CANDIDATOS`: paraphrase 1.9, counterfactual 5.2), no de un 2.2× a ojo —
con 2.2× el counterfactual se quedaba al 26 % de su cuota **sin avisar**.

## GRPO-2. Recompensa (T2)

`grpo/rewards_grpo.py`, ocho componentes, 100 % local y determinista, smoke test
sin GPU (`python3 grpo/rewards_grpo.py`, 16 comprobaciones).

**El ancla no puede ser una KL de grupo.** La formulación obvia —KL(π_θ ‖ π_base)
sobre las letras, estimada con las G rollouts— **aporta gradiente cero**: en
GRPO la ventaja se centra dentro del grupo, y una KL calculada sobre la
distribución empírica del grupo es un escalar por grupo, que se cancela al
centrar. Se usa la versión por-completion, `r_ancla(i) = log π_base(letra_i|x)`,
que sí varía entre hermanos y cuya media sobre el grupo es
−[KL(π_θ‖π_base) + H(π_θ)]: el ancla buscada más un bonus de entropía que
empuja en contra del colapso, el otro fallo que se está vigilando.

La distribución del base se precomputa offline (`grpo/precompute_base_letters.py`,
reutilizando `build_letter_ids` del arnés sin reescribirlo) y **apunta siempre al
base**, nunca al checkpoint de inicio: el base es el único modelo del proyecto
con la calibración intacta (NLL 0.693 frente a 1.7-3.2).

**El detector de idioma está validado contra medición independiente.** Es una
heurística local por palabras funcionales (el vocabulario clínico es cognado y
no discrimina). Contrastado con las trazas reales de `eval_out/`:

| modelo | detector dice español | §35 midió |
|---|---:|---:|
| base | 0.0 % | 0 % |
| control | 0.0 % | 0 % |
| d03 | 99.8 % | 99.1 % |
| v9 | 100.0 % | 99.6 % |

Reproduce los cuatro. De paso confirma que **Run 1 (`control`) va a necesitar
`--prefill`**: es 0 % español.

**El presupuesto de think penaliza solo el exceso.** Verificado en el smoke: 10
y 20 tokens con presupuesto 20 dan la misma recompensa; 60 la baja. Nunca se
premia brevedad per se — el proyecto ya pagó esa lección (§7 de `DATASETS.md`).

### Checkpoints de partida, confirmados con el usuario

| run | checkpoint | por qué |
|---|---|---|
| Run 1 | `/data/higia_train/vllm/control` | top-25 % (`TRAIN_TOP_FRAC=0.25`), acc 0.8766, NLL 1.735 — el SFT menos dañado |
| Run 2 | `/data/higia_train/vllm/v9_top25` | «destilado» del 27B; conducta 99.6 % español / 0.945, calibración destruida (NLL 3.196) |
| ancla | `Qwen/Qwen3.5-9B` | nunca el checkpoint de inicio |

## GRPO-3. Sustituto de CareQA: qué hay disponible, medido

Con CareQA caído (§GRPO-1.1) el proyecto se queda sin vara limpia de
generalización en MCQ. Se buscó en HuggingFace y **no existe ningún examen
médico latinoamericano de tamaño útil**: lo que hay en español nativo son
`Spanish-MMLU-Clinical` (265 ítems, y da 4 solapes por hash + 5 por Jaccard
contra lo nuestro), `aya-global-exams-spanish` (466, exámenes generales) y
`aya-mm-exams-spanish-medical` (158, que resultó ser **imágenes**). Ninguno
sirve. La vía es traducir.

### 3.1 La comprobación cruzada, y cómo se hizo posible

Comparar un examen inglés contra una fuente española no se puede hacer
literalmente. Pero **HEAD-QA tiene versión inglesa paralela**
(`EleutherAI/headqa`, 6 765 ítems en/es alineados por posición), así que se
mapea es→en y se compara el candidato inglés contra los enunciados ingleses de
los HEAD-QA que **están dentro de nuestro corpus**. Cubre el 54.1 % de nuestros
12 381; el resto no es verificable sin traducir, y así queda anotado.

| candidato | n | opciones | solape con HEAD-QA-en-corpus |
|---|---:|---:|---|
| `bigbio/med_qa` `en_source` test | 1 273 | 5 | **0** |
| `mkieffer/Medbullets` op5 | 308 | 5 | **0** |
| `TsinghuaC3I/MedXpertQA` Text | 2 450 | 10 | **0** |
| `openlifescienceai/medmcqa` val | 4 183 | 4 | 10 (enunciados genéricos: «Ceramide is:») |

**MedQA es el sustituto principal**: 1 273 contra las 1 229 de EUNACOM y 5
opciones contra 5, o sea paridad de tamaño y de formato.

**La advertencia que va pegada:** MedQA es de los benchmarks médicos más usados
del mundo y casi con certeza está en el preentrenamiento de Qwen3.5. Eso es
contaminación **a nivel de modelo**: no se mide, no se quita, y traducir no la
elimina. Es «limpio respecto a nuestro corpus», no «limpio». Por eso se añaden
Medbullets (2024) y MedXpertQA (2025), posteriores y diseñados como sucesores
difíciles de MedQA.

### 3.2 MedXpertQA: el de 5 opciones es el multimodal

`Text/test` son 2 450 con **10 opciones (A–J)**; `MM/test` son 2 000 con 5, pero
**200/200 de la muestra llevan imágenes**. Para un pipeline de texto solo sirve
el de 10.

Decisión: **se recorta a 5** (la correcta + 4 distractores, semilla por índice),
para que entre en el arnés de elicitación sin tocar `build_letter_ids` —que la
propia `eval_vllm.py` avisa de no tocar—. El coste, dicho entero: los números
dejan de ser comparables con los publicados de MedXpertQA y el azar sube de 1/10
a 1/5. Sigue valiendo para comparar **nuestros** modelos entre sí, que es para lo
que se trae; no para citar contra la literatura.

### 3.3 La validación juzga la traducción, no la medicina

Primer diseño: que un panel responda la versión española y aceptar si acierta el
gold, como se validan las variantes del pool. **Está mal para esto.** MedXpertQA
está diseñado para que los modelos fallen; exigir que el panel acierte
rechazaría las traducciones *buenas* por ser preguntas difíciles, y el sesgo no
sería aleatorio: se quedaría justo con lo fácil, que es lo contrario de para lo
que se trae un benchmark difícil.

Se valida fidelidad en dos capas: determinista (claves preservadas, **todos los
números del original presentes** —las viñetas van llenas de edades y valores de
laboratorio, y perder «3.5 mg/dL» rompe el ítem aunque suene perfecto—, idioma
español por el detector local ya validado, razón de longitud) y consenso de
fidelidad ≥2/3 sobre original vs traducción.

Smoke sobre 12 ítems de MedQA: 12/12, fidelidad 100 %.

### 3.4 UltraMedical: qué es y qué no

`TsinghuaC3I/UltraMedical`, 409 593 filas, **no es un benchmark**: es un corpus
de instrucción (conversación human/gpt con CoT) construido a partir de otros.

| fuente | n | tipo | verificable |
|---|---:|---|---|
| TextBookQA | 91 684 | Exam | MCQ 4 opciones, 100 % parseable |
| PubMedQA | 88 688 | Literature | yes/no/maybe, balanceado (29.9k/29.3k/29.5k) |
| MedMCQA | 58 871 | Exam | MCQ 4 opciones |
| MedQA-Evol | 51 808 | Exam | MCQ 4 opciones (reescrituras de MedQA train) |
| MedQA | 9 343 | Exam | MCQ 4 opciones |
| ChatDoctor · MedInstruct · WikiInstruct · MedQuad · Medical-Instruct-120k | 85 910 | Open-End | **no verificable** |

**No invalida MedQA-es como benchmark**, y esto se midió en vez de suponerlo:

```
MedQA TEST (1273)          dentro de UltraMedical:    0/1273 =  0.0%
MedQA train (10178)        dentro de UltraMedical: 9344/10178 = 91.8%
MedMCQA validation (4183)  dentro de UltraMedical:     4/4183 =  0.1%
MedQA TEST vs MedQA-Evol   (jaccard >= 0.5):           0
```

El holdout está respetado: UltraMedical se construyó sobre los splits de
entrenamiento.

## GRPO-4. Infraestructura, throughput y las dos puertas

### 4.1 El entorno tenía una trampa que costó dos smokes

Ningún venv del cluster servía: `eunacom_eval` y `~/.venv` no traen TRL ni
DeepSpeed; `higia_qwen_v3` no trae vLLM. Se creó `/data/grpo/venv`.

**TRL declara su dependencia de vLLM como un EXTRA** (`vllm<=0.27.1 ;
extra == "vllm"`), así que `pip install trl` no la impone. Se instaló vLLM
0.28 y todo parecía correcto —`import trl` funcionaba, `GRPOConfig` traía sus
189 campos, el dry-run pasaba— hasta que arrancaron los 8 procesos y reventó
en `from vllm.distributed.weight_transfer.nccl_engine import
NCCLTrainerSendWeightsArgs`. La verificación del instalador ahora importa
`GRPOTrainer`, no solo `GRPOConfig`: el fallo vivía justo donde no se miraba.

**`flash-linear-attention` no es opcional para Qwen3.5.** Es una arquitectura
híbrida con capas de atención lineal; sin `fla`, transformers cae a una
implementación de referencia que avisa *«This is correct but much slower»* en
un warning perdido entre miles de líneas. Medido: **un paso del optimizer no
terminó en 14 minutos** (400 pasos = >90 h, con dos runs por delante). No es
una optimización, es la diferencia entre viable e inviable.

**El stack nuevo reproduce el histórico**: base en EUNACOM `acc(elicit)=0.8853`
contra 0.8804±0.0044 (5 semillas) y 0.8836 (una pasada), `finished` 0.761 vs
0.780. Los números del proyecto siguen siendo comparables con vLLM 0.27 y
transformers 5.17.

### 4.2 Colocado vs servidor: se midió, y ganó el default

| modo | s/paso | h por run |
|---|---:|---:|
| **colocado** | **520** | **57.8** |
| servidor (4 vLLM + 4 training) | 630 | 70.0 |

La hipótesis era que la caché KV pequeña del colocado (`gpu_util 0.30`) era el
cuello de botella y que dedicarle 4 GPUs al 0.85 lo arreglaría. **Falsa**: pesa
más perder la mitad de las GPUs de entrenamiento y sincronizar los pesos por
red en cada paso. El default de TRL era el bueno, pero ahora está medido.

### 4.3 Aritmética del batch, y el vocabulario de 248k

Dos bugs en `construir_config`:

- La fórmula daba **16 prompts/paso en vez de los 128** configurados. Ocho
  veces menos batch, en silencio.
- `per_device_train_batch_size = G = 8` daba OOM en `selective_log_softmax`: el
  vocabulario de Qwen3.5 son ~248k tokens, así que el tensor de logits es
  `per_device × 4096 × 248k` ≈ 16 GB en bf16 y otro tanto en fp32. Bajado a 2
  por dispositivo, compensando con acumulación.

Y una **lista blanca de claves de config** que se saltaba la detección de
capacidades dejó pasar `warmup_ratio`, que no existe en TRL 1.12: los 8
procesos murieron al arrancar. Ahora se filtra todo contra los campos reales de
la dataclass. Se descubrió así que tampoco existen `max_prompt_length` ni
`save_safetensors` (mapeados a `vllm_max_model_length` y `save_only_model`).

### 4.4 El presupuesto de generación NO se puede recortar

Se propuso bajar `max_completion_length` de 4096 a ~2560 apoyándose en los 1129
tokens de think que reportó el smoke sobre el pool fácil. **La distribución real
de `control` sobre EUNACOM lo desmiente:**

```
media 2219 · p50 1796 · p90 4096 · p95 4096 · p99 4096
   con 2048: 42.7 % de trazas truncadas · 2560: 32.6 % · 3072: 26.8 % · 4096: 0.2 %
```

Que p90 = p95 = p99 = 4096 significa que la distribución está **censurada en el
techo**. El 1129 del smoke engañaba porque ahí el prefill estaba activo y el
pool era más corto que EUNACOM.

### 4.5 Las dos puertas: foto y curva

Se había puesto el 0.85 de cierre de `</think>` como **condición de largada**.
Es un error de lectura: el brief lo define como tripwire de parseo **tras el
step 30**. Un checkpoint que razona largo empieza por debajo del umbral por
definición, y en el step 0 eso no dice si el presupuesto es corto o si la
penalización de exceso lo va a corregir.

Esquema adoptado, a propuesta del usuario:

| pieza | criterio |
|---|---|
| puerta de largada | aborta solo bajo 0.70; entre 0.70 y 0.85 lanza con aviso |
| tripwire de cierre | step 60: si media(últimos 20) ≤ media(primeros 20)+0.02 y < 0.85 → DETIENE |
| escalada | relanzar con 5120/6144 desde el último checkpoint (`--reanudar auto`) |

Cuesta ~8.7 h averiguarlo contra 22 h por run de asumirlo. **Es la curva la que
decide, no la foto.**

Queda una salvedad anotada: `mask_truncated_completions` no borra del todo las
trazas largas —siguen entrando en la media del grupo y elevan la ventaja de las
que cerraron— pero el empuje hacia lo corto conserva una componente que no se
diseñó. El punto de escalada es lo que la acota.

### 4.6 La recompensa de consistencia no se disparaba nunca

`batch/pares_consistencia = 0` en el smoke. Con 128 prompts muestreados de
15 130, la esperanza de que dos hermanos del mismo `fact_id` caigan en el mismo
lote es **0.34**. El componente existía y estaba muerto.

Arreglo: barajar por **unidades** (un registro suelto, o el grupo entero de un
`fact_id`) y aplanar manteniendo los hermanos contiguos, con
`shuffle_dataset=False` para que TRL no los vuelva a separar. Medido sobre el
pool: **13.69 pares por lote**.

### 4.7 Semilla posicional: el bug que rompía la reproducibilidad

La convención es «semilla derivada del índice del ítem». Estaba implementada
como *índice en la lista de turno* (`for i, it in enumerate(aptos)`). No es lo
mismo: al cambiar el orden o el filtrado, cambia la posición y con ella la
moneda que decide si un V/F sale verdadero o falso, cómo se baraja un `shuffle`,
y **qué hechos van a held-out**.

Detectado porque el pool acumuló 24 152 registros en vez de 16 000, con el mismo
ítem generando un V/F `verdadero` y otro `falso` con ids distintos. Lo grave no
era el duplicado: **un hecho reservado para evaluación podía pasar a
entrenamiento al reconstruir el pool**. Ahora la semilla sale de un hash del
`src_id`.

### 4.8 El generador: del 8 % al 56.6 % de aceptación

`qwen/qwen-2.5-72b-instruct` empezó a devolver HTTP 400 a media tarde tras haber
funcionado —el enrutado de OpenRouter cambia sin aviso— y el cortacircuitos,
pensado para panelistas, lo desactivó **en silencio**: el pool se construyó con
`paraphrase` 4/800 y `counterfactual` 0/800 sin quejarse. Ahora hay una sonda
previa y la caída del generador aborta.

El arreglo de fondo fue mover la generación a local con **`Qwen3.8-27B`** (en
caché, 0.9015 en EUNACOM contra 0.8804 del base, §14), mezclando un 25 % por
OpenRouter para que un solo generador no imprima su estilo en las 7200
variantes. Y corregir dos desajustes: el pool elegía candidatos distintos a los
pregenerados, y aplicaba el **filtro de dificultad a las variantes**, que es el
criterio equivocado — ese filtro mide la dificultad del ítem *original*, y un
counterfactual cambia el caso.

| | antes | ahora |
|---|---:|---:|
| paraphrase | 77.6 % | **97.1 %** |
| counterfactual | 8 % | **56.6 %** |

### 4.9 Dificultad: la hipótesis de la memorización era falsa

| fuente | n | accuracy | triviales |
|---|---:|---:|---:|
| um_evol | 3692 | 0.8995 | 80.4 % |
| um_textbook | 3737 | 0.8871 | 76.9 % |
| v6_pubmed | 2598 | 0.8322 | 71.2 % |
| headqa | 7762 | 0.8280 | 69.7 % |
| perumedqa | 3082 | 0.7171 | 53.6 % |
| noto_balanceado | 1001 | 0.6274 | 41.2 % |
| **medxpertqa** | 994 | **0.3089** | **13.2 %** |

HEAD-QA 0.8280 contra 0.8322 de mediana del resto: **brecha −0.004**. `control`
rinde parejo entre fuentes pese a haberse entrenado on-policy sobre HEAD-QA. El
pool era genuinamente fácil, no estaba memorizado.

De paso, un resultado incómodo: **los 7429 ítems de UltraMedical que se
añadieron son los más fáciles del pool**. Aportan diversidad de estilo, que es
para lo que se trajeron, pero como fuente de gradiente son los peores.

**El filtro duro habría sido peor que el problema.** Eliminar el 66.9 % de
triviales dejaba 7575 ítems, por debajo de lo que el pool necesita, y sobre todo:
el arnés no es difícil (`control` saca 0.8766 en EUNACOM), y el Brier premia
declarar confianza alta cuando se acierta. Un pool sin ítems que el modelo
domina no tiene con qué enseñarle a estar seguro cuando debe, y el empujón neto
sería hacia la infraconfianza — el lado contrario de la calibración que se
quiere reparar. Se **capa** al 35 % en vez de eliminar.

### 4.10 Efecto del rediseño del pool

| | pool fácil | pool real |
|---|---:|---:|
| grupos colapsados | 0.812 | **0.438** |
| accuracy del batch | 0.969 | 0.523 |
| think medio | 1129 | 2030 |

Más del doble de grupos aportan gradiente. TRL 1.12 **no trae dynamic sampling
de DAPO**, así que el 43.8 % restante se procesa igual sin aportar nada; queda
anotado como el siguiente margen de mejora.

## GRPO-5. El init de Run 1: por qué `control` y por qué eso lo cambia todo

El brief pedía **Run 1 = SFT-parcial top-25 %**, descrito como «cold-start:
formato domesticado, calibración casi intacta», con acc 0.867 y ECE 0.032.

**Ese checkpoint no existe.** Ninguno de los candidatos tiene esos números, y
—más importante— ninguno tiene las dos propiedades a la vez. Conducta medida
sobre `eval_out`:

| checkpoint | español | terminación | think p50 | acc | NLL |
|---|---:|---:|---:|---:|---:|
| base | 0.0 % | 0.771 | 1732 | 0.8771 | **0.693** |
| `control` (top25 on-policy) | 0.0 % | 0.768 | 1803 | 0.8796 | 1.735 |
| `v7_top25` | **100 %** | **0.922** | 1347 | 0.8625 | 2.775 |
| `v9_top25` (destilado) | 99.8 % | 0.948 | 797 | 0.8609 | 3.196 |
| `d03` (merge WiSE-FT) | 99.8 % | 0.959 | 857 | 0.8682 | 3.172 |

`control` **sí es** un SFT-parcial: `TRAIN_TOP_FRAC=0.25` en
`tools/cola_control_receta.sh:90`. Se eligió entre tres candidatos top-25 %
porque era el menos dañado en calibración (NLL 1.735 frente a 2.775 de v7) y el
único que empataba al base en `original`. La ficha de la decisión anotaba
«español 0 % → necesita prefill».

**Lo que no se dijo al decidir, y cambia la lectura del run:** que un init con
0 % español y terminación 0.768 **no es un cold-start**. La premisa del patrón
Kimi k1.5/K2 es arrancar el RL con el formato ya domesticado; `control` no lo
domesticó. El que sí encaja con la descripción del brief es **`v7_top25`**
(100 % español, terminación 0.922), a cambio de peor calibración.

Consecuencias, si se mantiene `control`:

- El run se parece a **«GRPO sobre el base»**, no a un cold-start: toda la
  patología conductual está por arreglar.
- El criterio de éxito `think p50 ≤ 1000` parte de 1803, no de ~850.
- El presupuesto de cierre va más apretado (medido en el smoke: 0.789).

Y una observación que el hallazgo de CareQA vuelve incómoda: **`control` está
dominado por el base**. Mismo idioma (0 %), terminación y think casi idénticos,
accuracy dentro del ruido, y NLL 2.5× peor. Su única ventaja grande era CareQA
(+2.1, σ 0.002), que es justo el benchmark que resultó estar 76.8 % dentro de
HEAD-QA. Si se va a entrenar desde un init sin ventaja conductual, el base la
tiene mejor calibrada.

### 5.1 Decisión: se mantiene `control`, con la lectura ajustada

Puesto el análisis anterior delante, la decisión fue **seguir con `control`**.
Queda por escrito para que la lectura de los resultados parta de la premisa
correcta:

- Este run **no es un cold-start**. Es GRPO sobre un init con la patología
  conductual entera (0 % español, terminación 0.768, think p50 1803), más
  cercano al escenario «GRPO sobre el base» que al patrón Kimi.
- El criterio de éxito **`think p50 ≤ 1000` parte de 1803**, no de ~850. Es el
  objetivo más lejano de los cinco.
- **El idioma es el grueso del trabajo conductual**, no un detalle: hay que ir
  de 0 % a ≥99 % con un prefill y un componente de peso 0.2.
- El presupuesto de cierre va apretado desde el arranque (0.789 medido), que es
  justamente lo que el tripwire de curva del step 60 vigila.
- Se parte con 1.04 puntos de NLL de desventaja frente al base sin comprar
  ventaja conductual a cambio. Si el run no llega al criterio de calibración
  (NLL ≤ 1.0), esa desventaja inicial es parte de la explicación y no debe
  atribuirse entera al RL.

Alternativas descartadas y por qué podrían volver: **`v7_top25`** es el único
SFT-parcial que encaja con la descripción del brief (100 % español, terminación
0.922, think 1347) y sería el cold-start real, a cambio de NLL 2.775; **el
base** tiene la mejor calibración (0.693) y accuracy (0.8804) del proyecto con
la misma carga conductual que `control`, y prueba la pregunta más limpia —
¿puede el RL instalar la conducta que el SFT no consiguió, sin el daño que el
SFT causa?

---

## GRPO-6. Run 1 (`control`): el resultado

400 pasos de GRPO en total —100 en `grpo_control_r1`, 300 más en
`grpo_control_r1c` partiendo de su `checkpoint-100`—, unas 58 h de las 8 A100.
Evaluación completa sobre los 14 checkpoints (EUNACOM `original`) y batería
larga sobre `final`, `checkpoint-200` y `checkpoint-100`.

**Resumen en una línea:** el RL compró terminación, brevedad y la capacidad de
eliminar; no compró calibración ni idioma, que eran los dos objetivos con
criterio de éxito numérico.

### 6.1 `noto` se mueve por primera vez en el proyecto

| condición | `control` (init) | GRPO final | Δ |
|---|---:|---:|---:|
| original | 0.8796 | 0.8861 | +0.7 |
| shuffle | 0.8820 | 0.8820 | 0.0 |
| paraphrase | 0.8836 | 0.8885 | +0.5 |
| **noto** | 0.5899 | **0.6827** | **+9.3** |
| noto_distractor | 0.8877 | 0.8755 | −1.2 |
| counterfactual | 0.9259 | 0.9300 | +0.4 |

§34 había medido que `noto` **hunde a los cinco modelos por igual**: base,
control, d03, v7 y v9 entre 0.5614 y 0.5924, con una caída desde `original` de
−0.285 a −0.301 en todos. Ni el SFT, ni la destilación, ni WiSE-FT la tocaban.
El RL le mete **+9,3 puntos**.

La tabla 2×2 para la que se construyó `noto_distractor` da el mecanismo: `noto`
sube 9,3 y `noto_distractor` baja 1,2. El modelo **se atreve a elegir «ninguna
de las anteriores»**, lo que acierta cuando NOTA es la clave y cuesta poco
cuando es distractor. El saldo neto es claramente positivo y el coste está
acotado y medido, que es justo lo que la condición de control existe para
distinguir.

Encaja con el diseño del pool: la proporción de NOTA se fijó explícitamente al
0,30 % (la tasa real de EUNACOM) y las variantes `noto` son el 4,2 %.

### 6.2 La calibración no se reparó

| | `control` (init) | GRPO final | base |
|---|---:|---:|---:|
| NLL (EUNACOM `original`) | 1.735 | 1.845 | **0.693** |
| ECE | 0.1169 | 0.1159 | 0.1013 |
| **AUROC** (G-NLL) | 0.514-0.575 (los SFT) | **0.504** | **0.684** |

**AUROC 0.504 es azar**: la confianza del modelo no contiene información sobre
si va a acertar. El criterio de éxito era ≥0.65. La curva riesgo-cobertura lo
confirma — al 50 % de cobertura la accuracy sube **+0.0032**, y el umbral de
confianza en la mitad superior es **1.0000**: declara certeza absoluta en casi
todo.

**Cero abstenciones explícitas en 1229 preguntas**, coherente con el
`batch/frac_abstencion` que estuvo en 0.000 exacto los 400 pasos. El componente
2 de la recompensa no se disparó nunca, pese a que el 15 % del bloque MCQ
estándar lo permitía.

La NLL sube 0.11 y el Brier de entrenamiento quedó plano (−0.252 → −0.253 entre
el primer y el último tramo de 50 pasos). El ancla mantuvo la KL estable
(`rw/ancla` plano en −0.117) pero eso conserva la distancia al base, no la
reduce.

### 6.3 El español era el prefill, no el modelo

Durante el entrenamiento `batch/frac_espanol` llegó a 0.98. En evaluación:

| checkpoint | español |
|---|---:|
| 25 | 0.0 % |
| 150 | 0.0 % |
| 300 | 0.1 % |

El detector tiene evidencia en los 1229 ítems y está validado contra las trazas
del proyecto (§GRPO-2). El checkpoint-300 empieza literalmente con *«Here's a
thinking process that leads to the correct answer:»*.

La causa: el entrenamiento usó `--prefill "Analicemos este caso paso a paso."` y
el prompt del arnés termina en `<|im_start|>assistant\n<think>\n`, **sin
prefill**. Lo que el RL aprendió es a *continuar* en español cuando ya hay
español escrito, no a *empezar* en español.

**La lección de diseño: el componente de idioma nunca vio la condición de
despliegue.** Si se quiere que el idioma se internalice, el prefill no puede
estar en el 100 % de los rollouts — hay que dejar una fracción sin él, o quitarlo
por completo y pagar el arranque.

### 6.4 Conducta, generalización y canarios

| | `control` (init) | GRPO final |
|---|---:|---:|
| terminación (`finished`) | 0.769 | **0.906** |
| think p50 | 1803 | **~1400** |
| acuerdo elicit/texto | — | 0.910 |

Terminación y brevedad **sí transfieren sin prefill**: es la ganancia conductual
real del run, y es lo que el SFT solo conseguía destrozando la calibración.

| conjunto | `control` | GRPO final |
|---|---:|---:|
| MedQA-es (limpio) | — | 0.8607 |
| Medbullets-es (limpio) | — | 0.7652 |
| MedXpertQA-es (limpio) | — | 0.4333 |
| PeruMedQA-2022 (limpio) | 0.8411 | 0.8346 |
| CareQA (**contaminado**) | 0.8980 | 0.8998 |

PeruMedQA baja 0,65 puntos y MedQA-es cae de 0.8703 en el paso 100 a 0.8607 en
el final. Son caídas de menos de un punto pero van en la misma dirección.

**Canarios: aguantaron.** No se repitió lo de `v7`.

| | baseline (init) | paso 100 | paso 200 |
|---|---:|---:|---:|
| DisTEMIST F1 | 0.4918 | 0.4903 | 0.4960 |
| NUBes F1 | 0.4010 | 0.6005 | 0.6045 |
| NUBes cierre `</think>` | 0.567 | 0.909 | 0.926 |

La subida de NUBes es terminación, no extracción: el cierre del canal pasa de
0.567 a 0.926 y la salida se vuelve parseable. Mismo mecanismo que §33.

La trayectoria por checkpoints es **plana**: accuracy entre 0.871 y 0.885 sin
tendencia, NLL entre 1.75 y 1.99 sin tendencia. Casi toda la ganancia conductual
ocurrió en los primeros 100 pasos; del 100 al 400 el español sube 0,8 puntos y
el think baja 40 tokens. **Los 300 pasos extra compraron poco.**

### 6.5 Dos fallos de medición encontrados al analizar

**El held-out multiformato da 0.0000 y eso es el instrumento, no el modelo.**
Sus 523 prompts son 175 `short`, 175 `vf` y 173 `cloze` — ni un MCQ — y
`eval_vllm.py` hace elicitación de letra: predijo `e` contra un gold de
«miocitos cardíacos». Los 523 fallan por construcción. **La matriz de
consistencia de T5 no se ha medido** y no se puede con este arnés: necesita un
scorer de texto, como el `verificar()` de `rewards_grpo.py`.

**La sección de análisis de `eval_grpo.sh` nunca corrió.** Buscaba
`*__preguntas_original.jsonl` y la generación escribe `*__preguntas.jsonl`,
porque el `sed` que deriva el nombre corta el sufijo `_original_formatted.json`
entero. El log solo decía `✗ ningun registro`. Corregido el 2026-09-16
(respaldo `eval_grpo.sh.bak_nombre_2026-09-16`); los números de §6.1-6.4 salen
de correr las tres herramientas a mano con el nombre bueno.

### 6.6 Tres arreglos de infraestructura que costaron el run dos paradas

1. **`save_only_model=True`** hacía los checkpoints no reanudables. El run murió
   el 11-sep al intentar el segmento 100→200 con «Can't find a valid
   checkpoint». 14 h paradas; el `checkpoint-100` no tiene optimizador y por eso
   `grpo_control_r1c` arranca como run nuevo desde él en vez de reanudar.

2. **El `preprocessor_config.json`.** El config de Qwen3.5 declara un
   `vision_config`, así que vLLM construye el registro multimodal y exige el
   image processor antes de generar. TRL guarda solo lo de `processing_class`
   (el tokenizer), así que el checkpoint sale sin él y **cualquier cosa que lo
   cargue con vLLM muere** — reanudar, `eval_grpo.sh`, los canarios. Arreglado
   con el callback `CopiaAuxProcesador`, más una copia explícita en `final/`,
   que no entra en el glob `checkpoint-*`.

3. **El tripwire de recompensa decreciente era un falso positivo.** Detuvo el
   run en el paso 161 comparando los pasos 111-126 (0.9083) con los 146-161
   (0.8314). Son **tramos distintos del pool**: se recorre en orden
   (`shuffle_dataset=False`, para no separar a los hermanos de `fact_id`) y una
   época son 15 130/128 = **118,2 pasos**, así que la comparación mezclaba
   dificultades. Apareando cada paso con el que vio los mismos prompts una época
   antes: **+0.0338, t=+4.89 sobre 42 pares** — el modelo mejoraba mientras se le
   paraba. 8 h de GPU.

   Es la **segunda vez** que este tripwire da un falso positivo (la primera, el
   9-sep en el paso 86, por 0.0008). Ahora compara apareado contra la misma
   posición del pool una época antes, siembra su historia desde `metricas.jsonl`
   al reanudar, y deja el test sin aparear como respaldo con el margen subido a
   3 ee y 10 %. Verificado por replay sobre los 161 pasos reales: no dispara; con
   un derrumbe inyectado de 0.10 lo caza en 30 pasos y con 0.40 en 13.

   De paso: `--reanudar auto` ordenaba los checkpoints con
   `int(nombre.rsplit("-")[-1])` y el `checkpoint-161-parada` que deja el propio
   tripwire hacía `int("parada")`. Ahora solo considera los numéricos, que son
   además los únicos con estado del optimizador.

**Y una cuarta, de disco.** La evaluación abortó 7 segundos después de terminar
el entrenamiento: `✗ solo quedan 14G libres en / — limpia antes de correr`. La
guarda de `tools/entorno.sh` (§32) hizo su trabajo. Lo que llenaba `/`: 52 G de
`~/.cache/huggingface` —herencia de otros trabajos, todo el proyecto apunta a
`HF_HOME=/data/hf_cache`— y 18 G del `wandb/` del proyecto. Se movieron a
`/data/grpo/wandb_archivo/` las corridas de W&B ya terminadas; los 52 G siguen
ahí.

### 6.7 Qué queda

- **Medir la consistencia multiformato de verdad**: scorer de texto sobre el
  held-out, reutilizando `verificar()`.
- **Run 2 (`v9_top25`)**, sin lanzar.
- Si se repite el patrón: **el prefill no puede estar en el 100 % de los
  rollouts**, y el componente de abstención necesita revisarse — 400 pasos sin
  dispararse una sola vez es un componente muerto, como lo fue la consistencia
  antes de §4.6.
- El **dynamic sampling de DAPO** sigue pendiente: `frac_reward_zero_std` se
  quedó en ~0.31, o sea que un tercio del lote no aporta gradiente.

---

## GRPO-7. El run de Llama, la tabla de cuatro columnas y el análisis de UQ

Tras el Run 1 (§GRPO-6) se hizo un segundo run sobre otra familia,
`nsumonte/higia-llama3.1-8b-medical-es-v2`, y se midieron las cuatro corridas
—los dos inits y los dos resultados— **con el mismo arnés**, para que la
comparación sea celda a celda.

### 7.1 El montaje de Llama se decidió midiendo, no por analogía

Ninguna decisión se heredó del run de Qwen. Cinco sondas sobre el propio init
(n=200 salvo donde se indica):

| qué se midió | resultado | decisión |
|---|---|---|
| formato de razonamiento | emite `## Thinking`/`## Final Response` en el **98 %** | canal **markdown**, no `<think>` |
| idioma sin prefill | **100 %** español | **sin prefill** |
| protocolo `Respuesta:`/`Confianza:` | **25.5 %** / **0.5 %** | `fallback_prosa` (abajo) |
| longitud de think | p50 623 · p99 1100 · max 1101, **sin censura** | presupuesto 800 |
| truncado a 2048 con T=1.0 | **5.4-6.3 %** | `max_completion_length` 3072 |

**El canal markdown no es una concesión: es lo que el modelo ya hace.** Imponer
`<think>` habría arrancado la recompensa de formato en 0. La objeción de
`FORMATO_Y_ENTRENAMIENTO.md` —que el markdown causó el bucle infinito— era
específica de Qwen, donde competía con su canal *nativo*; Llama no tiene canal
nativo que compita.

**El `fallback_prosa` evita un arranque en frío mortal.** Con solo el 25.5 % de
los rollouts emitiendo la línea del protocolo, `correccion` (peso 1.0) valdría
0 en los 8 hermanos: varianza cero, **advantage cero, gradiente cero**. Medido
sobre una traza real correcta: recompensa **+0.200 sin fallback contra +1.200
con él**. Se lee la letra solo del cuerpo del `## Final Response`, nunca del
razonamiento — ahí el patrón engancha con la enumeración de alternativas (§6).

**El ancla se validó en vez de suponerse.** `Llama-3.1-8B-Instruct` acierta
0.5038 en el pool contra 0.6361 del base de Qwen: trece puntos menos, y el
ancla arrastra `π_θ` hacia `π_base` **incluidos sus errores**. Pero la premisa
no es «el base acierta más» sino «está mejor calibrado», y eso se midió: el
Instruct gana al init en los dos ejes (acc 0.5038 vs 0.3166, NLL 1.344 vs
2.553). Anclar ahí está justificado.

**Sin puertas de canarios, por decisión del usuario y con la base en el suelo.**
Portados los arneses de NER al formato (`eval_ner_clinico.py`, `eval_nubes.py`,
`canarios.sh` con `--response_format`), el init sigue dando DisTEMIST F1 0.0058
con **2/30 JSON válidos** y NUBes 0.0000 con 21/26 ítems de oro real. No es
formato: **este init no tiene generación abierta que proteger**. Es el patrón de
`v7` llevado más lejos.

### 7.2 La tabla de las cuatro corridas

Accuracy, 11 conjuntos, mismo arnés en las cuatro columnas.

```
                    Qwen init    Qwen GRPO      Δ  │  Llama init   Llama GRPO      Δ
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
```

**Corrección de §GRPO-6.** Allí se dio `noto` +9.3 comparando contra el 0.5899
histórico de §34, que es de otra corrida. Contra la base medida con este mismo
arnés (0.6054) la ganancia es **+7.7**. Sigue siendo el movimiento más grande
de la tabla y el primero que el proyecto consigue en esa condición.

**El `noto` de Llama no lo causó el RL.** 0.1554 final, pero el init ya venía en
**0.1440**, por debajo del azar (0.20 con cinco opciones). Es una propiedad del
SFT de Llama; el RL lo subió un poco.

**Los dos runs se comportan al revés.** Qwen mejora en 6 de 11 con la ganancia
concentrada en `noto`; Llama en 8 de 11 con subidas repartidas de 2 a 5 puntos.
Coherente con el punto de partida: Qwen arrancaba cerca de su techo.
**MedQA-es −2.0 es la mayor caída de Qwen**, y es su vara limpia principal.

Calibración y conducta (`tools/calibracion.py`, comparable con el 0.693 del base):

```
NLL                 Qwen init    Qwen GRPO  │  Llama init   Llama GRPO
original               1.5001       1.7858  │     6.1936       7.0130
noto                   5.4269       4.9933  │    13.4961      12.5796

finished                0.778        0.900  │      1.000        1.000
noto                    0.234        0.644  │      0.998        1.000
think p50                1714         1411  │        575          511
```

**El RL empeora la NLL en los dos modelos** salvo en `noto`. La ganancia sólida
y consistente es **terminación**: Qwen 0.778 → 0.900, y en las condiciones donde
casi nunca terminaba (`noto` 0.234, MedXpertQA 0.240) más que duplica. El init
de Qwen tenía el think **censurado en 4096** en `noto` y `medxpertqa_es`: ahí no
razonaba largo, no terminaba.

### 7.3 UQ: la incertidumbre útil está en el muestreo

Pipeline de `higia/shared/uq` (greedy + 4 semillas con baraja propia +
elicitación forward-only), 1229 preguntas, 10 pasadas sin un solo error.

| | Qwen GRPO | Llama GRPO |
|---|---:|---:|
| acc_greedy | 0.8714 | 0.5688 |
| acc_majvote (4 barajas) | 0.8812 | 0.6111 |
| elic_vs_text | **0.544** | **0.952** |
| **SE_auroc** (entropía semántica) | **0.7352** | **0.7113** |
| SE_ece | 0.0398 | 0.0407 |
| GNLL_auroc | 0.6399 | **0.4562** |

**Este es el resultado que cambia la lectura de §GRPO-6.** Allí se concluyó que
la señal de incertidumbre no se reparó, con AUROC 0.504 sobre la confianza
verbalizada. Sigue siendo cierto para esa señal — pero **la entropía semántica
sí funciona en los dos modelos** (0.735 y 0.711, ECE 0.04), por encima del
criterio de éxito de 0.65. La incertidumbre existe; no está en lo que el modelo
declara, sino en el desacuerdo entre barajas. Cuesta K pasadas.

**El G-NLL de Llama está por debajo del azar** (0.456): su logprob de la
respuesta final apunta en contra de acertar. Coherente con su NLL de 7.01 —
confiadamente equivocado de forma sistemática.

**`elic_vs_text` separa a los dos brutalmente: 0.544 contra 0.952.** El Qwen de
GRPO declara por texto la misma letra que elige por elicitación solo la mitad de
las veces. Es la firma de «letra correcta, razonamiento que no compromete» que
el proyecto ya había visto, medida limpia sobre 1229 preguntas.

**El voto mayoritario gana al greedy en los dos** (+1.0 y +4.2). Como cada
semilla lleva su baraja, eso mide sesgo posicional: Llama depende bastante del
orden de las alternativas, Qwen apenas.

### 7.4 El probe: el Qwen de GRPO piensa en inglés

`probe_layerwise` sobre los pkl del greedy, 1229 preguntas por modelo.
Tokens médicos en las capas intermedias, por logit lens:

| | español | inglés | chino |
|---|---:|---:|---:|
| Qwen GRPO | 21.8 % | **74.1 %** | 4.1 % |
| Llama GRPO | **92.0 %** | 6.6 % | 1.4 % |

Confirma por vía mecanicista lo que el arnés veía en superficie: el Qwen genera
en inglés el 99.9 % de las veces sin prefill, y **también piensa en inglés**. El
español que mostró durante el entrenamiento era el prefill (§GRPO-6.3).

El veredicto se fija muy pronto en ambos (~3 % de la profundidad), pero en Qwen
solo 152/1229 preguntas (12 %) muestran algún cambio entre capas, contra
530/1229 (43 %) en Llama: el Qwen decide de entrada y no se mueve.

Las columnas `out_lang_*` del CSV salen vacías — el detector fastText se
desactivó a propósito para no descargar un modelo externo, y `compute_uq.py` no
lo usa. El dato de idioma válido es el interno.

### 7.5 Seis defectos encontrados, todos en código preexistente

Ninguno era del run de Llama; todos afectaban también a Qwen.

1. **Carrera entre ranks en `on_save`.** Los 8 ranks leían el
   `generation_config.json` que solo escribe el rank 0: el smoke murió con
   `JSONDecodeError` sobre un fichero a medio escribir. Con Qwen no saltaba
   porque sus 4 shards de 19 GB tardan más en escribirse. Arreglado: solo rank 0
   inspecciona, y con `try/except` — una comprobación de higiene no puede tumbar
   un run de 30 h.
2. **Dos patrones muertos en `letra_de`.** `norm()` sustituye los paréntesis por
   espacios *antes* de aplicar `\(([a-e])\)` y `\b([a-e])\)`, así que no podían
   disparar nunca. Aplicados sobre el texto crudo, medido sobre 1228 respuestas
   reales: la recuperación sube del **68.9 % al 80.2 %**, y de las 139
   recuperaciones nuevas **108 son correctas (78 %)**. Eran 11 puntos de señal
   de corrección que el run tiraba.
3. **`CANARIOS=""` no desactivaba las puertas.** `${X:-def}` sustituye el
   default también cuando la variable está *vacía*; hace falta `${X-def}`. El
   launcher tomó la línea base igualmente y gastó GPU en un fichero que nadie
   iba a leer.
4. **La guarda de EOS estaba atada a los ids de Qwen** `(248044, 248046)` y
   habría abortado cualquier Llama sano. Ahora se derivan del tokenizer.
5. **`eval_grpo.sh` tenía los prompts fijos a `preguntas_*`** (ChatML de Qwen) y
   no pasaba `--response_format`. Con Llama **no habría fallado: habría medido
   mal**, que es peor. Parametrizado con `PREFIJO` y `RESPONSE_FORMAT`.
6. **La sección de análisis de `eval_grpo.sh` nunca corría** (§GRPO-6.5), ya
   corregida.

Y dos de operación que costaron horas: `/` se llenó **dos veces** cortando la
evaluación justo al terminar el entrenamiento (la guarda de §32 hizo su trabajo
las dos), y los `VLLM::EngineCore` **sobreviven a sus procesos padre**,
reteniendo 75 GB por GPU y haciendo fallar la carga siguiente con un mensaje
engañoso sobre memoria libre. El bucle de espera por liberación de GPU está
ahora en el script de evaluación.

### 7.6 Publicación

Diez repos **privados** en HuggingFace (`nsumonte/`): los dos modelos de GRPO,
cuatro SFT relevantes (`control`, `v9-destilado`, `wiseft-d03`, `v7` como
resultado negativo documentado), tres datasets (variantes de EUNACOM con su
revisión clínica, pool de GRPO, benchmarks traducidos) y las mediciones
completas con la documentación.

Cada ficha lleva los números medidos **y** las limitaciones: que la ventaja de
`control` en CareQA es compatible con memorización, que un profesor 2.5 puntos
mejor produjo un alumno peor, que la ventaja estructural de `d03` no existe como
capacidad, y que `v7` perdió dos tercios de su extracción abierta sin que el
accuracy lo detectara.

Pendiente antes de hacer público cualquier dataset: las licencias de EUNACOM,
HEAD-QA, PeruMedQA, MedQA, MedXpertQA y UltraMedical.

---

## GRPO-8. Modelos externos de referencia: `noto` no es un problema nuestro

Con el cómputo restringido a generación, se evaluaron **15 modelos externos**
sobre 10 de nuestros conjuntos, para convertir «nuestros modelos se hunden en
`noto`» en una afirmación sobre el campo o descartarla.

### 8.1 Pareados en tamaño, a propósito

Nuestros modelos son de 8-9B. Compararlos contra un 70B confundiría **tamaño**
con todo lo demás, así que el techo se puso en **32B**. Cuatro de los médicos
son 8B exactos sobre Llama-3.1 —la misma base que nuestro Llama—, o sea mismo
tamaño, misma arquitectura y distinto dato médico.

| grupo | modelos |
|---|---|
| médicos | MedGemma-27B, HuatuoGPT-o1-8B, OpenBioLLM-8B, Med42-8B, BioMistral-7B, Lingshu-7B, Meditron-7B |
| generales | Qwen3.8-27B, Qwen2.5-32B, Qwen2.5-14B, Mistral-Small-24B, Phi-4, Gemma-2-27B, Llama-3.1-8B-Instruct |
| español | Salamandra-7B-instruct |

**No hay frontera por API**: sin clave de OpenRouter no entran GPT, Claude ni
Gemini. Es el hueco que separa «todos los modelos abiertos ≤32B se hunden» de
«todos los modelos se hunden».

### 8.2 El resultado

```
         modelo           orig    noto   notoD   Δnoto     medqa  mxpert
general  qwen27b        0.9056  0.6672  0.9040  -0.238    0.9299  0.5700
NUESTRO  Qwen GRPO      0.8861  0.6827  0.8755  -0.203    0.8607  0.4333
NUESTRO  Qwen base      0.8804  0.6054  0.8820  -0.275    0.8809  0.4278
médico   medgemma27     0.8397  0.2661  0.8600  -0.574    0.7695  0.3611
general  mistral24      0.7925  0.2880  0.7958  -0.504    0.6638  0.3074
general  qwen25_32      0.7722  0.3222  0.7608  -0.450    0.6033  0.2560
general  phi4           0.7632  0.2083  0.7933  -0.555    0.6388  0.2834
general  qwen25_14      0.7136  0.2335  0.7258  -0.480    0.5521  0.2221
general  gemma2_27      0.6916  0.1334  0.7290  -0.558    0.5533  0.2615
médico   huatuo8        0.6233  0.1587  0.6542  -0.465    0.5994  0.2637
médico   lingshu7       0.5891  0.1635  0.6046  -0.426    0.4784  0.2571
NUESTRO  Llama GRPO     0.5704  0.1554  0.6159  -0.415    0.5005  0.2352
NUESTRO  Llama init     0.5370  0.1440  0.5679  -0.393    0.4736  0.2440
médico   med42_8        0.5216  0.1277  0.5525  -0.394    0.4361  0.2199
general  llama31_8      0.5142  0.1497  0.5460  -0.365    0.4428  0.2101
español  salamandra7i   0.4345  0.2482  0.4255  -0.186    0.3055  0.2133
médico   openbio8       0.4011  0.1896  0.4011  -0.212    0.3189  0.2144
médico   biomistral7    0.2775  0.1367  0.2799  -0.141    0.2824  0.1991
médico†  meditron7      0.1823  0.1570  0.1774  -0.025        --      --
```

**`noto` hunde a los 19 modelos.** Los únicos con Δ pequeño son los que ya
estaban cerca del azar en `original` (BioMistral −0.141, OpenBioLLM −0.212,
Meditron −0.025): no resisten, es que no tenían nada que perder.

**Es un déficit específico, no fragilidad genérica ante perturbaciones.**
`shuffle` y `paraphrase` no mueven a nadie (±1 punto en los 19) y
`noto_distractor` —que añade NOTA como distractor dejando la correcta en la
lista— mantiene el nivel de `original` en todos. Solo se rompe cuando la
respuesta verdadera **deja de estar**.

**El podio absoluto en `noto` es nuestro y del profesor**: Qwen GRPO 0.683,
Qwen3.8-27B 0.667, Qwen base 0.605. El cuarto es MedGemma con **0.266**: un
abismo de 34 puntos. Y el GRPO tiene la **menor caída relativa de toda la
tabla** entre los modelos competentes (−0.203).

**El entrenamiento médico específico no ayuda, y a veces estorba.** A 8B:
HuatuoGPT-o1 0.623, nuestro Llama GRPO 0.570, Med42 0.522, el Llama-3.1-Instruct
**genérico** 0.514, OpenBioLLM 0.401. OpenBioLLM y BioMistral, ambos médicos,
quedan **por debajo del genérico del que parten**.

### 8.3 Cuatro trampas de método, todas silenciosas

Ninguna habría fallado con un error visible; las cuatro habrían producido
números plausibles y falsos.

1. **`max_logprobs`.** La elicitación pide tantas logprobs como ids de letra
   reconoce el tokenizer. Qwen y Llama dan ≤20; **BioMistral da 21** y vLLM lo
   rechaza con `VLLMValidationError`. El motor murió, el proceso padre se quedó
   en `do_wait`: **2 h 12 de GPUs a cero** con el log congelado. Ahora
   `max_logprobs = max(20, len(IDS)+5)`, derivado del tokenizer.
2. **Modelos instruct sin `chat_template` publicada.** `OpenBioLLM-8B` es
   Llama-3-8B-Instruct con ajuste médico y su README documenta ese formato, pero
   su repo no incluye la plantilla; `Mistral-Small-24B` la publica vía
   mistral-common. Tratarlos como base habría hundido su número por formato.
   Se les presta la plantilla correcta y **queda registrado de dónde sale**.
3. **`Meditron-7B` escribió 10 ficheros VACÍOS** y el recuento los dio por
   completos. Su contexto es 2048 (es Llama-2) y el arnés pedía 2419: vLLM
   rechazó el modelo y los 8 shards escribieron ceros. Es la §32 otra vez. Con
   `max_new 1400` corre, pero **las viñetas de MedQA y MedXpertQA no le caben**:
   esas celdas quedan sin medir, no en cero.
4. **Comentarios dentro de la cadena `MODELOS`** del script: el `for` los partió
   en palabras y trató «tu», «con», «los» como modelos. Ruido inofensivo que
   enmascara fallos reales.

Y una guarda nueva en la cola: si un conjunto pasa de **90 min**, mata los
shards, libera las GPUs y sigue con el siguiente. Es lo que convierte un cuelgue
silencioso en uno ruidoso.

### 8.4 Qué cambia para el paper

El hallazgo de `noto` deja de ser una observación sobre cinco checkpoints de un
laboratorio y pasa a ser una **propiedad medida sobre 19 modelos de 7 familias**,
incluidos los médicos de referencia del área. Y el resultado del RL se lee
distinto: no es que nuestro modelo sea bueno eliminando en abstracto, es que
**es el que menos se rompe** cuando la respuesta correcta desaparece de la lista.

Sigue faltando, y no lo arregla el cómputo: los frontera por API, y el
**baseline humano**. Si los médicos también caen 30-50 puntos en `noto`, el
hallazgo es sobre el formato de pregunta; si no caen, es sobre los modelos.

---

## §GRPO-9 — Generación abierta en nueve modelos: la hipótesis fuerte se cae (30-sep-2026)

La tanda de generación abierta (`FIN_ABIERTA`, 01:14 del 30-sep) cerró con **dos
filas que no eran resultados**: `openbio8` con 0 registros en los cuatro
conjuntos y `med42_8` con 0 en los tres de NER. La tabla se publicó con esas
celdas en `--` pero con «JSON válido 0.000» y «0.216» al lado, que **se leen como
rendimiento del modelo**. No lo eran. Ambas se rehicieron.

### 9.1 Las dos causas, ninguna del modelo

1. **`openbio8` no publica `chat_template`.** El campo viene en `None` y
   `jinja2.Template(None)` aborta con `TypeError: Can't compile non template
   nodes`. Los 7 shards murieron antes de cargar el motor.

   La primera reparación —prestarle la plantilla de `Llama-3.1-8B-Instruct`— **no
   sirvió**: en el humo de 3 documentos devolvió JSON vacío en los tres, 13-21
   tokens. La razón está en el render: la plantilla de 3.1 antepone un bloque
   `system` con `Cutting Knowledge Date / Today Date` que la de Llama-3 **no
   tiene**, y OpenBioLLM (que es Llama-**3**) nunca lo vio en entrenamiento. Con
   la plantilla correcta —tomada del espejo abierto `NousResearch/Meta-Llama-3-8B-Instruct`,
   porque el repo de Meta está cerrado con 403— el humo pasó a extraer.

2. **`med42_8` tiene `max_position_embeddings=8192`** y el arnés pedía 10 992
   (`prompt máx + max_new 8192 + 64`). vLLM rechaza la configuración en
   `ModelConfig` y el proceso muere. Corría NUBes y no los NER **porque las
   frases de NUBes son cortas** y ahí sí cabía.

`openbio8` compartía el techo de 8192; nunca se vio porque reventaba antes.

**Parche en los dos evaluadores** (`eval_ner_clinico.py`, `eval_nubes.py`), ambos
aditivos y sin tocar la ruta de los 7 modelos ya medidos:
- `--plantilla_de <repo>`: toma el `chat_template` de otro repo. Si el propio no
  es una cadena y no se pasa el flag, **aborta con mensaje**, no sigue callando.
- tope automático por `max_position_embeddings`: recorta el presupuesto de
  **salida**, nunca el prompt, e imprime el aviso con los tokens que quedan.

### 9.2 La tabla completa, 9/9 medidos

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

### 9.3 El resultado cambia una conclusión que ya había escrito

Con las dos filas caídas yo había reportado que *«el entrenamiento médico
específico no ayuda y a veces perjudica: OpenBioLLM y BioMistral caen por debajo
del Llama genérico del que parten»*. **Con med42 medido, eso no se sostiene como
regla.**

Los tres médicos de 8B parten de la misma base. Δ sobre `llama31_8`:

| modelo | Δ DisTEMIST | Δ SympTEMIST | Δ DrugTEMIST |
|---|---:|---:|---:|
| `med42_8` | **+0.156** | +0.049 | **+0.238** |
| `huatuo8` | **+0.085** | +0.063 | **+0.219** |
| `openbio8` | −0.101 | −0.115 | **−0.378** |

**Dos ganan y uno pierde.** No hay réplica en tres laboratorios. La hipótesis
fuerte —«entrenar en medicina daña la extracción»— **queda refutada en esta
medición**. Lo que queda, que es lo que de verdad necesitábamos, es la versión
débil: *algunas* recetas destruyen la extracción y **el accuracy en opción
múltiple no lo delata**. Los canarios de generación abierta siguen justificados;
el argumento de que el daño es universal, no.

**Matiz que no hay que callar:** `llama31_8` tiene solo **0.416** de JSON válido
en DisTEMIST y 0.652 en DrugTEMIST. Parte de la ventaja de med42 y huatuo sobre
su base es que **formatean mejor**, no solo que extraen mejor. Esos Δ mezclan las
dos cosas.

### 9.4 F1 bajo no es una sola cosa

`openbio8` y `biomistral7` puntúan parecido y fallan de forma **opuesta**:

| | JSON válido | predicción vacía | menciones predichas vs. oro |
|---|---:|---:|---|
| `openbio8` · DisTEMIST | 0.908 | 151/250 | 1 217 vs. 6 787 |
| `openbio8` · DrugTEMIST | 0.988 | 204/250 | 887 vs. 1 380 |
| `biomistral7` · DisTEMIST | **0.119** | — | — |

- `openbio8` **formatea bien y se abstiene**: fallo de recall.
- `biomistral7` **no llega a formatear**: su F1 mide terminación. **Su fila no es
  comparable con las demás** y no debe entrar en ningún promedio.

### 9.5 Lo que esto deja como norma

Ya estaba escrito y esta vez lo incumplí yo mismo al publicar: **una celda `--`
es SIN MEDIR, nunca un cero, y las columnas auxiliares tienen que respetar la
misma regla.** Un «JSON válido 0.000» junto a cuatro `--` afirma algo sobre el
modelo que nadie midió. `tools/tabla_abierta.py` ahora imprime `--` también en
esa columna cuando no hay registros, y saca debajo el recuento de documentos por
celda para que un cero silencioso no pueda volver a pasar por resultado.

Subido a `nsumonte/higia-generacion-abierta` (privado) con las 36 generaciones,
la tabla y la ficha corregida.

## §GRPO-10 — Los inits de GRPO en generación abierta: el Δ del RL, por fin calculable (06/07-oct-2026)

**Qué se corrió.** `control` (init de `grpo_control_r1c`) y `llama_v2` (init del
GRPO de Llama) con el arnés de A.6-bis **sin modificar** (`eval_ner_clinico.py`,
`eval_nubes.py` @ `cdd58ed`): greedy, sin `--think_budget`, `--max_new` por
defecto (8192 NER / 6144 NUBes), `--response_format native` por defecto —el mismo
con que se midieron `qwen_grpo` y `llama_grpo` (comprobado: `llama_grpo` tiene
`cerro_think=False` incluso donde el crudo trae `## Final Response`)—, plantilla
nativa de cada repo (sha idéntico a la de su GRPO). 250/250/250 docs + 1500
frases, mismos ids.

**Dónde.** No en el cluster: en las dos DGX Spark (GB10, vLLM 0.31.0, torch
2.13.0+cu130), un modelo completo por nodo.
- `control`: `nsumonte/higia-qwen3.5-9b-sft-control@96a79ce`, pesos sha256
  `6a7edbd8…`. NER en spark-60c3; NUBes en 2 shards (`--shard 0/2`
  spark-60c3, `1/2` spark-cfea), concatenados, ids = `nubes_eval.json`.
- `llama_v2`: `nsumonte/higia-llama3.1-8b-medical-es-v2@58d5fbc`, pesos sha256 `2f4d0c99…`, entero en spark-cfea.
- La ruta canónica `/data/higia_train/vllm/control` no existe en las Spark: se usó
  el espejo de HF. **No se ha comparado su hash con el del checkpoint del cluster.**
- Salidas: `~/higia_runs/exp1/salida/`, CSV `entregables/exp1_crudo.csv`.

**Resultado en una línea.** El RL **mejoró** la extracción de los dos inits;
el defecto de formato de `llama_grpo` **ya estaba en `llama_v2`**, y el 0.6035 de
NUBes de `qwen_grpo` **no** estaba en el init (0.4384).

| modelo | DisTEMIST | SympTEMIST | DrugTEMIST | NUBes | JSON válido |
|---|---:|---:|---:|---:|---:|
| `control` (init) | 0.0114 | 0.0679 | 0.1299 | 0.4384 | 0.886 |
| `qwen_grpo` (A.6-bis) | 0.1065 | 0.2080 | 0.3666 | 0.6035 | 0.970 |
| **Δ** | **+0.095** | **+0.140** | **+0.237** | **+0.165** | +0.083 |
| `llama_v2` (init) | 0.0304 | 0.0674 | 0.0642 | 0.1126 | 0.281 |
| `llama_grpo` (A.6-bis) | 0.0595 | 0.0810 | 0.0708 | 0.0950 | 0.354 |
| **Δ** | +0.029 | +0.014 | +0.007 | −0.018 | +0.074 |

**Sorpresas.**
1. **El JSON válido de la familia Qwen en NER no mide formato.** `control` tiene
   1.000 en DisTEMIST cerrando `</think>` en **3/250**: sin la marca, el parser
   busca `{…}` en todo el texto y recupera el `{"menciones": ["mención literal",
   ...]}` que el modelo copia de la instrucción mientras razona (verificado a
   mano en 5 docs: 0 predicciones, 1 `no_literal`). Lo que discrimina es la
   **terminación**: agota los 8192 tokens en 247/204/194 docs (control) contra
   206/105/86 (qwen_grpo). **Buena parte del Δ de Qwen es que el RL le enseñó a
   cerrar el canal**, no solo a extraer mejor; mismo mecanismo que §33 con el
   presupuesto forzado.
2. **`llama_v2` degenera en generación libre**: bucles de repetición, un doc
   entero en `рррр…`, respuestas que se niegan a extraer. Se descartó fallo del
   entorno re-midiendo `llama_grpo` en las Spark: **3/5 docs idénticos byte a
   byte** a A.6-bis (incluido uno de 8192 tokens); los otros 2 divergen a mitad
   de generación (deriva de greedy A100 ↔ GB10, no sistemática).
3. **Los Δ cruzan hardware**: init en GB10/vLLM 0.31, GRPO en A100/vLLM del
   cluster. Control de entorno: `qwen_grpo` y `llama_grpo` re-medidos en las
   Spark difieren de A.6-bis ≤ 0.010 de F1 en las 8 celdas (qwen: −0.004/−0.004/
   +0.010/−0.006; llama: +0.008/−0.006/−0.002/−0.003). **Los Δ de Qwen (+0.095 a
   +0.237) son robustos; de los de Llama solo DisTEMIST (+0.029) supera la
   deriva.** Re-mediciones en `exp1/salida/{qwen,llama}_grpo_*.jsonl`.
4. **Infra**: (a) el venv con el Python del sistema no compila Triton —falta
   `Python.h`—; se usa el CPython gestionado por `uv`. (b) Matar el proceso padre
   de vLLM deja **huérfano** el `VLLM::EngineCore` con ~100 GB de memoria
   unificada; el siguiente arranque muere con `Free memory … less than desired`.
   Costó 1 h de octopus. Matar siempre también el `EngineCore`.
5. NUBes: A.6 documenta ±0.33 entre repeticiones para `control` en otro
   protocolo; el +0.165 de Qwen es una sola corrida greedy y **no lleva barra de
   error**.
6. **El `config.json` no identifica el checkpoint**: es idéntico en toda la
   familia Qwen (`d0883072…`). Se registra el sha256 de los pesos (ver §GRPO-11).

## §GRPO-11 — Los SFT propios en generación abierta, y el colapso de v7 era del presupuesto (07/11-oct-2026)

**Qué se corrió.** `base`, `d03`, `eu_v7` y `v9` con el arnés de A.6-bis **sin
modificar**, idéntico al §GRPO-10: `eval_ner_clinico.py` / `eval_nubes.py` @
`cdd58ed`, greedy, sin `--think_budget`, `--max_new` por defecto (8192 NER /
**6144 NUBes**: el plan pedía «8192» y a la vez «idéntico al exp. 1»; manda lo
segundo), `native`, plantilla nativa de Qwen. 250/250/250 docs + 1500 frases,
ids idénticos a A.6-bis y a `nubes_eval.json`.

**Dónde y qué checkpoint.** DGX Spark, vLLM 0.31.0. No hay `/data` en las Spark:
| fila | repo@sha | pesos sha256 | nodo |
|---|---|---|---|
| `base` | `Qwen/Qwen3.5-9B@c202236` (el mismo repo que `cola_ner.sh` de A.6 y que la fila corregida por la fe de erratas) | `704bfea6…` | spark-60c3 |
| `d03` | `nsumonte/higia-qwen3.5-9b-wiseft-d03@52034e0` (ficha: 0.3·base + 0.7·`v9_top25`) | `d86b9c91…` | spark-cfea |
| `eu_v7` | `nsumonte/higia-qwen3.5-9b-sft-v7@902b576` | `93a6e406…` | spark-cfea |
| `v9` | `nsumonte/higia-qwen3.5-9b-sft-v9-destilado@714defc` (= `v9_top25`) | `0bdf100d…` | spark-cfea |

**El `config.json` NO identifica el checkpoint**: es byte-idéntico
(`d0883072…`) en base, control, d03, eu_v7, v9 y qwen_grpo. Se registra el sha256
de los pesos, distinto en los 8 checkpoints de exp1+exp2 (el borrador del
§GRPO-10 traía el hash de `config.json`, que no distinguía `control` del base).

**Resultado en una línea.** Bajo generación libre los SFT **ganan** al base en
extracción porque terminan, `d03` hereda casi toda la extracción de `v9`, y
**`v7` no colapsa: es el mejor de nuestros modelos en DisTEMIST (0.360)**.

| modelo | DisTEMIST | SympTEMIST | DrugTEMIST | NUBes | JSON válido | terminación |
|---|---:|---:|---:|---:|---:|---:|
| `eu_v7` | **0.3602** | **0.3195** | **0.5471** | 0.4664 | 0.967 | 0.968 |
| `v9` | 0.2937 | 0.2978 | 0.5345 | 0.4941 | 0.850 | 0.902 |
| `d03` | 0.2435 | 0.2920 | 0.4971 | **0.5530** | 0.793 | 0.864 |
| `base` ‡ | 0.0021 | 0.0729 | 0.1258 | 0.4207 | 0.899 | 0.420 |

(‡ JSON inflado por el eco de la instrucción; ver `exp2_tabla.md`.)

**Consistencia con la tanda vieja de A.6 (obligatoria antes de reportar).**
| | A.6 sin presupuesto | hoy | A.6 con presupuesto 2048 | hoy (control) |
|---|---:|---:|---:|---:|
| `base` | 0.007 | 0.002 | 0.492 (JSON 249) | **0.497** (JSON 248) |
| `d03` | 0.233 | 0.243 | 0.435 | — |
| `v9` | 0.294 | **0.294** | 0.346 | — |
| `v7` | — (nunca medido) | **0.360** | 0.156 (JSON 69) | **0.153** (JSON 65) |
Todas las celdas repetibles caen dentro de ±0.010 (la deriva A100↔GB10 medida en
§GRPO-10). **A.6 y A.6-bis son el mismo régimen de arnés**; el subset de docs,
el tope de tokens y el parser coinciden. Los dos controles con presupuesto están
en `exp2/tb/` y **no** entran en la tabla.

**Sorpresas.**
1. **El colapso de v7 es un artefacto del presupuesto forzado.** Con
   `--think_budget 2048` el mismo checkpoint reproduce 0.153 y JSON 65/250 (A.6:
   0.156, 69/250) —lo que además prueba que el espejo es el `v7_top25_ep2` de
   A.6—; sin presupuesto cierra `</think>` en 235/250 y saca 0.360. El corte
   forzado le rompe el formato en 66/250 y no se recupera. **El «resultado que
   carga la tesis» n.º 1 de A.6 («v7 perdió el 68 % de DisTEMIST y el accuracy
   no lo detectaba») solo vale bajo presupuesto forzado.** Hay que reescribirlo
   en HISTORIA §A.6/§7.4, en la ficha de HF de v7 y en el argumento de los
   canarios de GRPO.
2. **El SFT propio supera a qwen_grpo en los tres NER** (DisTEMIST 0.36/0.29/0.24
   contra 0.11) y a varios médicos externos; `qwen_grpo` solo gana NUBes (0.604).
   En generación libre, el RL **no** es nuestro mejor extractor: lo es el SFT
   que el proyecto había declarado «peor de los cuatro».
3. **El rescate del parser no es homogéneo.** En `base`, `control` y
   `qwen_grpo` el 100 % de los rescates de NER es eco de la instrucción y aporta
   0 TP; en `d03`/`v9` son borradores reales dentro del razonamiento (11 % de
   los TP de d03 en DisTEMIST); en `eu_v7`, uno. El «JSON válido 0.970» de
   `qwen_grpo` es **0.176/0.584/0.656** sin el eco.
4. Infra: `pgrep -f`/`pkill -f` con el patrón en la propia línea de comando se
   encuentran a sí mismos (dos veces: un waiter que nunca terminaba y un comando
   que se mató solo). Usar `[x]patrón` o PIDs explícitos.

## §GRPO-12 — El base genuino en los traducidos: el SFT no compra accuracy ahí, solo empeora la calibración (11-oct-2026)

**Qué se corrió.** `Qwen/Qwen3.5-9B@c202236` (pesos sha256 `704bfea6…`, el mismo
checkpoint de §GRPO-11) en medqa_es / medbullets_es / medxpertqa_es con el
protocolo de A.4 sin modificar: `eval_vllm.py` @ `cdd58ed`, una pasada greedy,
`--max_new 4096`, `native`, elicitación `Respuesta: (`. Sin K ni semillas
(A.4 no las usa). 1041 / 230 / 914 preguntas, en dos shards round-robin
(spark-60c3 + spark-cfea, vLLM 0.31.0). **Verificación de identidad sobre
EUNACOM omitida por indicación del usuario**; la identidad se apoya en el hash
de pesos, en que 0/1041 respuestas coinciden con `control` y en una NLL (0.67)
del orden de la del base en EUNACOM (0.69). Así se llenan las tres celdas `--` de la fila
‡ de A.4. Salidas en `~/higia_runs/exp3/salida/base__*.jsonl` (spark-60c3) y CSV en `exp3/entregables/exp3_crudo.csv`.

| | medqa_es | medbullets_es | medxpertqa_es |
|---|---:|---:|---:|
| `base` | 0.8713 | 0.7478 | 0.4354 |
| `control` (init) | 0.8809 | 0.7261 | 0.4278 |
| `qwen_grpo` | 0.8607 | 0.7652 | 0.4333 |
| Δ base→control | +0.010 | −0.022 | −0.008 |
| Δ control→GRPO | −0.020 | +0.039 | +0.006 |
| pareado base/control (solo base / solo control, p signo) | 32/42, 0.30 | 14/9, 0.41 | 78/71, 0.62 |
| NLL base / control / GRPO | 0.67 / 1.94 / 2.60 | 1.44 / 5.16 / 4.34 | 3.08 / 9.97 / 10.58 |
| terminación base / control / GRPO | 0.611 / 0.617 / 0.795 | 0.378 / 0.422 / 0.578 | 0.223 / 0.240 / 0.513 |

**Lectura.**
1. **El SFT no mueve la accuracy en los traducidos**: base y `control` quedan a
   ≤ 2.2 puntos en los tres, con signos mixtos, y ninguna diferencia pareada es
   significativa (p ≥ 0.30). Junto con peru22 (base 0.8392 > control 0.8299), la
   ganancia de +5.5 puntos de `control` en EUNACOM **no se transfiere a ninguno
   de los cuatro conjuntos externos**. Lo que gana es específico de EUNACOM.
2. **Lo que el SFT sí mueve es la calibración, y en contra**: la NLL se
   multiplica por 2.9–3.6 y el ECE sube +0.02 a +0.09 en los tres conjuntos.
   Es la misma firma de §6.6 (base < control en NLL/ECE sin excepción), ahora
   también fuera de EUNACOM. El GRPO no la revierte (NLL 2.60 / 4.34 / 10.58).
3. **El GRPO no aporta accuracy sobre el base aquí (−0.011 / +0.017 / −0.002)**;
   lo que aporta es **terminación** (+0.18 a +0.29 sobre control, con un
   razonamiento p50 entre 700 y 1400 tokens más corto). Es el mismo mecanismo de §GRPO-10
   en generación abierta: el RL enseña a cerrar, no a saber más.

**Salvedad de hardware.** `base` se midió en GB10 y `control`/`qwen_grpo` en el
cluster A100 (A.4). En NER la deriva greedy entre los dos fue ≤ 0.010 de F1
(§GRPO-10); en MCQ no se ha medido, y es del mismo orden que los Δ de accuracy
base↔control. Eso refuerza la lectura 1: los Δ de accuracy no se distinguen
de cero. Los de NLL (×3) están muy por encima de cualquier deriva.

**Sorpresas / infra.**
- `medbullets_es_original_formatted.json` tiene **7 preguntas duplicadas**
  (mismo qid y enunciado). A.4 y aquí se cuentan en n=230; habría que deduplicar
  o anotarlo en A.4.
- Tres arranques fallidos antes de la corrida buena: `ninja` fuera del PATH
  (vLLM lo invoca como ejecutable), un relanzamiento antes de la corrección y un shard
  en spark-cfea sin el checkpoint del base (se copió y se verificó el hash). Ningún
  fallo produjo salidas parciales que se mezclaran.
- El opcional de A.2 (sd de 5 barajados del base) **no se pudo hacer**: los
  prompts `euS1..euS5` no están en el repo.

## §GRPO-13 — Prefill del canal de razonamiento: pensar en español cuesta ~2 puntos, también con el prefill on-policy (12-oct-2026)

**Qué se corrió.** EUNACOM original (n=1229), apareado, tres condiciones:
**A** libre, **B** prefill `Analicemos este caso paso a paso.`, **C** prefill
`Let's analyze this case step by step.`. El prefill se pega al prompt igual que
en `run_grpo.py` (`prompt + prefill`): en Qwen después de `<think>\n`, y en Llama
al inicio de su formato de razonamiento, después de `## Thinking\n\n` (protocolo
de A.3; el GRPO de Llama se entrenó sin prefill). Arnés `eval_vllm.py` @ `cdd58ed`
sin modificar: greedy y elicitación `Respuesta: (`, sin majvote; Qwen `native`
con `--max_new 4096`, Llama `markdown` con 3072. Modelos:

| modelo | revisión | config.json sha256 | pesos sha256 |
|---|---|---|---|
| `qwen_grpo` | `nsumonte/higia-qwen3.5-9b-grpo-es@5771c72` | `dc864e5a…` | `1530cd4e…` |
| `control` | `@96a79ce` | `d0883072…` | `6a7edbd8…` |
| `llama_grpo` | `@d490a4c` | — | `b9744ac8…` |

Las rutas y los hashes completos están en `exp4_crudo.csv` y en
`salida/*.meta`. Hardware: GB10 (spark-60c3 y spark-cfea), vLLM 0.31.0; control
se corrió en dos shards round-robin. El idioma se mide con el clasificador de la
recompensa (`rewards_grpo.fraccion_ingles`, copia literal), solo sobre el texto
generado. El escape es la primera ventana de 128 tokens del think que sale en el
idioma opuesto al prefill. Todo está en `~/higia_runs/exp4/` (`analiza_exp4.py`,
`entregables/`).

**Chequeo de manipulación (antes de mirar la accuracy).**

| modelo | cond. | think es / en / mixto | escape | escape inmediato | token de escape p50 |
|---|---|---:|---:|---:|---:|
| `qwen_grpo` | A | 0 / 100 / 0 % | — | — | — |
| | B | 99.6 / 0.2 / 0.2 % | 1.1 % | 0 % | 1920 |
| | C | 0 / 99.9 / 0.1 % | 5.5 % | 0.2 % | 1408 |
| `control` | A | 0 / 100 / 0 % | — | — | — |
| | B | 91.8 / 2.6 / 5.6 % | 13.6 % | 0 % | 2048 |
| | C | 0 / 100 / 0 % | 11.6 % | 0.2 % | 1408 |
| `llama_grpo` | A | 100 / 0 / 0 % | — | — | — |
| | B | 100 / 0 / 0 % | 0 % | 0 % | — |
| | C | **100 / 0 / 0 %** | **100 %** | **100 %** | 0 |

En los tres modelos B supera el umbral del 80 % de think en español, así que la
manipulación es válida. **En `llama_grpo` la condición C no manipula nada:** el
modelo vuelve al español en el primer token en el 100 % de los casos, y por lo
tanto su C es una réplica de A. En Qwen los escapes son tardíos (p50 entre 1400 y
2000 tokens). Una revisión a mano de una muestra mostró que son reales: cambios de
idioma a mitad del razonamiento y, en algunos casos, bucles de repetición.

**Accuracy.**

| modelo | cond. | acc [IC 95 %] | terminación | acc terminadas (n) | think p50 |
|---|---|---:|---:|---:|---:|
| `qwen_grpo` | A | 0.8828 [0.865, 0.899] | 0.908 | 0.9167 (1116) | 1413 |
| | B | 0.8633 [0.844, 0.882] | 0.967 | 0.8797 (1189) | 1031 |
| | C | 0.8812 [0.864, 0.899] | 0.921 | 0.9037 (1132) | 1168 |
| `control` | A | 0.8853 [0.868, 0.902] | 0.777 | 0.9445 (955) | 1722 |
| | B | 0.8617 [0.843, 0.880] | 0.872 | 0.9049 (1072) | 1243 |
| | C | 0.8796 [0.862, 0.897] | 0.772 | 0.9442 (949) | 1556 |
| `llama_grpo` | A | 0.5631 [0.535, 0.591] | 0.999 | 0.5635 (1228) | 511 |
| | B | 0.5858 [0.557, 0.613] | 1.000 | 0.5858 (1229) | 611 |
| | C | 0.5679 [0.540, 0.595] | 1.000 | 0.5679 (1229) | 527 |

El IC es bootstrap con 2000 réplicas y seed 0. La respuesta final sale en español
en todas las condiciones: entre 80 y 100 % de español y 0 % de inglés; el resto
no tiene suficientes marcas para clasificarse.

McNemar exacto (solo A / solo B, etc.):

| modelo | Δ B−A (p) | Δ C−B (p) | Δ C−A (p) |
|---|---:|---:|---:|
| `qwen_grpo` | −0.020 (61/37, p=0.020) | +0.018 (31/53, p=0.021) | −0.002 (p=0.90) |
| `control` | −0.024 (58/29, p=0.002) | +0.018 (32/54, p=0.023) | −0.006 (p=0.44) |
| `llama_grpo` | +0.023 (161/189, p=0.15) | −0.018 (p=0.24) | +0.005 (p=0.78) |

**Lectura.** En Qwen, forzar el razonamiento en español cuesta unos 2 puntos
(B−A: −2.0 en `qwen_grpo` y −2.4 en `control`, ambos p ≤ 0.02). El costo es el
mismo en el GRPO, para el que ese prefill es on-policy (§9.7: se entrenó con él),
que en el control, para el que es off-policy. Por eso no se explica como
artefacto de prefill off-policy. En cambio, pensar en inglés y responder en
español (A y C, iguales con p ≥ 0.44) sale gratis. En Llama, que piensa en
español por defecto, el prefill no mueve la accuracy de forma significativa (B−A
+2.3, p=0.15), y la condición inglesa no es interpretable porque el modelo nunca
la sostiene.

**Notas.**
- En Qwen, B termina más y piensa más corto (think p50 −380 tokens en
  `qwen_grpo`, −480 en `control`). Con todo, su accuracy sobre las terminadas es
  menor que la de A (0.880 contra 0.917, y 0.905 contra 0.945). El costo no se
  debe solo a que se cortan menos respuestas.
- `qwen_grpo` en A reproduce A.4: 0.8828 contra 0.8861, con think 100 % en
  inglés (la misma observación de §9.7). `llama_grpo` en A: 0.5631 contra 0.5704.
  Las dos diferencias caben dentro de la deriva entre GB10 y A100.
- **Infraestructura.**
  - Un `TaskStop` de la herramienta que lanzó la cola mató la de spark-60c3 y se
    relanzó; la salida abortada quedó archivada aparte.
  - El shard de `control` en spark-cfea se detuvo unos 15 min para la prueba en
    seco del experimento 5 y se relanzó desde cero.
  - No hay salidas parciales mezcladas: 3687 / 3687 registros por modelo.

## §GRPO-14 — Logit lens trilingüe en seis checkpoints: el perfil interno lo mueve el SFT de Llama, no el GRPO (13-oct-2026)

**Qué se corrió.** `uq/exp5/exp5_run.sh` con `uq/exp5/exp5_config.yaml`. Todo
el protocolo quedó fijado ahí antes de correr, y el script aborta si cualquier
hash de código, insumos o pesos no calza.

- **Checkpoints:** `Qwen/Qwen3.5-9B@c202236` → `control` → `qwen_grpo`, y
  `meta-llama/Llama-3.1-8B-Instruct@0e9e39f` → `llama_v2` → `llama_grpo`.
- **Datos:** EUNACOM original (1229), sin prefill.
- **Generación:** greedy en vLLM 0.31.0, `max_new 1024`, el mismo tope que
  `run_queue_grpo.sh`.
- **Logit lens:** forward teacher-forced en HF con
  `logit_lens_v2.compute_logit_lens_per_position`, y después `probe_layerwise.py`
  (`--max_subwords 1 --skip_out_lang`). Ambos sin modificar.
- **Hardware:** spark-60c3 corrió los Qwen y spark-cfea los Llama, del
  12-oct 18:30 al 13-oct 10:13.

**Por qué se recomputaron los 6 en vez de reutilizar los GRPO publicados.** No
había una referencia común:

- `targets_trilingual.json` no está en ningún repo. Se reconstruyó con los
  términos etiquetados en los pkl publicados, que son un subconjunto exacto de
  la lista original: 758 pares en Qwen y 668 en Llama.
- Los pkl de julio de base, llama_base y llama_v2 son de otro protocolo
  (`max_new 3072`, otro prompt y otros ids).
- Generar con HF en la GB10 tomaría unas 20 h por modelo. En control, la greedy
  de vLLM y la de HF coinciden en los primeros 100–666 tokens y después
  divergen.

**Masa del logit lens sobre tokens médicos generados (×100, es / en / otro=zh):**

| checkpoint | acc | termina | capas 0–.25 | .25–.50 | .50–.75 | .75–1 | salida |
|---|---:|---:|---:|---:|---:|---:|---:|
| `base` | 0.8600 | 0.019 | 4.6 / 5.8 / 0.9 | 4.4 / 5.7 / 0.8 | 1.7 / 7.2 / 0.7 | 7.9 / 43.3 / 1.4 | 24.4 / 68.6 / 3.7 |
| `control` | 0.8682 | 0.023 | 4.7 / 5.9 / 0.9 | 4.5 / 5.9 / 0.7 | 1.9 / 8.8 / 0.3 | 8.9 / 50.0 / 1.0 | 26.1 / 79.3 / 3.9 |
| `qwen_grpo` | 0.8674 | 0.028 | 4.7 / 5.9 / 0.9 | 4.5 / 5.9 / 0.7 | 1.9 / 8.8 / 0.3 | 9.2 / 49.9 / 1.0 | 27.0 / 78.6 / 4.0 |
| `llama31_instruct` | 0.5264 | 0.993 | 0.6 / 1.4 / 0.2 | 0.6 / 1.4 / 0.2 | 1.0 / 12.7 / 0.1 | 29.8 / 27.2 / 0.3 | 77.8 / 19.0 / 1.2 |
| `llama_v2` | 0.5427 | 0.969 | 0.6 / 1.3 / 0.1 | 0.6 / 1.4 / 0.1 | 1.9 / 4.6 / 0.1 | 36.3 / 13.3 / 0.5 | 73.8 / 16.1 / 1.2 |
| `llama_grpo` | 0.5696 | 0.994 | 0.6 / 1.3 / 0.1 | 0.6 / 1.4 / 0.1 | 1.8 / 4.5 / 0.1 | 36.4 / 13.4 / 0.5 | 74.5 / 16.5 / 1.3 |

**Reparto relativo en la banda 0.75–1 frente al idioma de superficie.** El
idioma de superficie se cuenta por diccionario sobre el texto generado
(`n_med_*`). Es la métrica que la tanda publicada reportó como «74,1 % / 92,0 %
en capas intermedias».

| checkpoint | lens es / en / otro | superficie es / en / otro |
|---|---:|---:|
| `base` | 15.1 / 82.2 / 2.7 % | 22.9 / 73.0 / 4.1 % |
| `control` | 14.8 / 83.5 / 1.6 % | 23.1 / 72.9 / 4.0 % |
| `qwen_grpo` | 15.4 / 83.0 / 1.6 % | 23.9 / 72.1 / 4.1 % |
| `llama31_instruct` | 52.0 / 47.4 / 0.6 % | 87.3 / 11.6 / 1.1 % |
| `llama_v2` | 72.5 / 26.5 / 1.0 % | 86.3 / 12.5 / 1.2 % |
| `llama_grpo` | 72.4 / 26.5 / 1.0 % | 86.0 / 12.8 / 1.3 % |

**Trayectoria es / en (×100) por profundidad normalizada:**

| capa | base | control | qwen_grpo | llama31_instruct | llama_v2 | llama_grpo |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 3.3/4.7 | 3.4/4.9 | 3.4/4.9 | 0.6/2.1 | 0.7/1.6 | 0.7/1.6 |
| 0.6 | 1.6/4.6 | 1.7/5.3 | 1.7/5.4 | 0.8/7.1 | 1.5/3.3 | 1.4/3.2 |
| 0.7 | 0.9/12.3 | 1.1/15.8 | 1.1/15.8 | 1.4/26.3 | 3.2/8.3 | 3.0/8.2 |
| 0.8 | 1.1/29.3 | 1.3/34.9 | 1.3/34.8 | 4.9/34.9 | 10.5/12.6 | 10.4/12.6 |
| 0.9 | 5.4/44.9 | 7.1/51.5 | 7.4/51.3 | 26.3/25.9 | 39.8/11.6 | 40.0/11.6 |
| 1.0 | 24.4/68.6 | 26.1/79.3 | 27.0/78.6 | 77.8/19.0 | 73.8/16.1 | 74.5/16.5 |

**Veredicto, en la posición natural de la letra.** Definiciones:

- *Fijación*: la primera capa a partir de la cual el argmax de letra ya no
  cambia.
- *Cambio*: el argmax de letra no es constante entre las capas con masa de
  letras ≥ 0.1.
- *Flip legado*: `verdict_flip_layer`, que solo existe cuando la letra elegida
  ≠ la correcta.

| checkpoint | n con letra | fijación p50 | % cambio | % flip legado | % error |
|---|---:|---:|---:|---:|---:|
| `base` | 1205 | 0.812 | 8.7 | 13.5 | 14.0 |
| `control` | 1194 | 0.875 | 6.8 | 12.2 | 13.2 |
| `qwen_grpo` | 1214 | 0.781 | 9.6 | 12.9 | 13.3 |
| `llama31_instruct` | 1194 | 0.656 | 17.7 | 46.5 | 47.4 |
| `llama_v2` | 1115 | 0.781 | 5.3 | 41.5 | 45.7 |
| `llama_grpo` | 1227 | 0.562 | 2.6 | 43.0 | 43.0 |

**Control del cambio de protocolo** (banda 0.75–1, es / en / otro). Compara la
tanda publicada (cluster, targets originales, HF generate) con este recómputo:

| checkpoint | publicado | recomputado |
|---|---:|---:|
| `qwen_grpo` | 9.2 / 50.0 / 1.3 | 9.2 / 49.9 / 1.0 |
| `llama_grpo` | 38.9 / 8.0 / 0.7 | 36.4 / 13.4 / 0.5 |

Las otras bandas de `qwen_grpo` calzan a ±0.1 en es/en. En las tres bandas
de capas bajas, «otro» sale más bajo que en la tanda publicada (0.3–0.9
contra 1.0–2.0).

**Lectura.**
1. **En Qwen ni el SFT ni el GRPO mueven el perfil interno.**
   - `control` y `qwen_grpo` coinciden a ±0.4 en todas las capas.
   - Respecto del base solo sube algo la masa en inglés de las capas profundas
     (43.3 → 50.0).
   - En los tres, el inglés domina desde la capa 0.7 y el español aparece
     recién en la salida (24–27).
   - Es coherente con §9.7 y §GRPO-13: sin prefill, los tres razonan en inglés
     y el GRPO no internalizó el español.
2. **En Llama el cambio lo hace el SFT (`llama_v2`), no el GRPO.**
   - El Instruct pasa por un pico en inglés a la capa 0.7–0.8 (26–35) y cruza
     al español recién en la 0.9.
   - `llama_v2` baja ese pico (en 13.3 contra 27.2 en la banda 0.75–1) y
     adelanta el español (10.5 contra 4.9 a la capa 0.8).
   - `llama_grpo` es indistinguible de `llama_v2` (±0.5).
3. **Lo que la tanda publicada midió y lo que el lens muestra son cosas
   distintas.**
   - El «74,1 % en» de `qwen_grpo` se reproduce como idioma de superficie
     (72.1 %), no como logit lens (83.0 % en la banda profunda).
   - El «92,0 % es» de `llama_grpo` sale aquí en 86.0 % de superficie y en
     72.4 % por lens.
   - El «12 % / 43 % de cambio de veredicto» se reproduce (12.9 / 43.0 %), pero
     es la tasa de error en los 6 checkpoints: el flip legado queda ≤ % error
     en todas las filas.
   - Con la definición corregida, el cambio va de 2.6 a 17.7 %, y el que más
     cambia es el Instruct sin entrenar. La fijación (p50 entre 0.56 y 0.88) no
     ordena consistentemente los checkpoints.
   - HISTORIA §9.7 y el Apéndice B deben corregirse con estas cifras.

**Salvedades.**
- **Truncamiento en Qwen:** con `max_new 1024` el 97–98 % de las generaciones de
  Qwen quedan cortadas, igual que en la tanda publicada. El lens mide el inicio
  del razonamiento, y la accuracy (≈0.867) queda por debajo de la del protocolo
  de 4096 (0.883, §GRPO-13).
- **Diferencia en `llama_grpo`:** el recómputo da más inglés en capas profundas
  que el publicado (13.4 contra 8.0). La hipótesis, **no verificada**, es que el
  conjunto en inglés reconstruido para Llama es más amplio que el original. Por
  eso, las cifras absolutas de Llama no deben compararse con las publicadas;
  sí los contrastes entre los tres checkpoints de Llama, que comparten targets y
  pipeline.
- **Pares de targets sin significado:** en la reconstrucción, los términos se
  emparejaron entre idiomas con un zip cíclico. Por eso las métricas que dependen
  del par (es ↔ en del mismo concepto) no se reportan.
- **«otro» = zh, con un conjunto contaminado:** el término 遭受 aparece 6946
  veces en las etiquetas publicadas. Sus valores de 0.1–4.0 no se interpretan.

**Datos.**
- Tabla completa, figura y resumen: `~/higia_runs/exp5/` (`exp5_tabla.md`,
  `exp5_trayectorias.png`, `exp5_resumen.json`).
- Por checkpoint: `~/higia_runs/exp5/out/<checkpoint>/` (`gen.jsonl`,
  `veredicto.npz`, `probe_out/`). Los pkl quedaron solo en el nodo que corrió cada
  modelo.

## §GRPO-15 — JSON válido corregido (`parse_json_v2`): la columna de formato estaba inflada en 5 de 15 modelos; el F1 externo no cambia (13-oct-2026)

**Qué se hizo.** Se congeló como función versionada el criterio de §GRPO-11
(sorpresa 3): `variantes/codigo/parse_json_v2.py` (v2.0, commit `7cb0d72`), con 6 tests en
`test_parse_json_v2.py` (eco puro, JSON genuino, JSON tras think sin cerrar,
respuesta vacía, `[]` genuino, rescate truncado; los 6 pasan). Criterio: solo
cuenta el objeto `{"menciones": …}` que el modelo emite **como respuesta**
(tras cerrar su canal, si lo tiene), se descarta el eco de la plantilla y se
toma el último objeto genuino. Con él se re-clasificaron las salidas NER **ya
generadas** de los 15 modelos de la tabla unificada (9 de A.6-bis + 4 del exp. 2
+ 2 inits del exp. 1); no se generó nada. El arnés `eval_ner_clinico.py`
@`cdd58ed` no se tocó. Script y salidas en `~/higia_runs/t2/`
(`t2_reparseo.py`, `t2_crudo.csv`, `t2_json_corregido.md`).

**Dos salvedades de método.** (1) Lo archivado guarda solo los últimos 800
caracteres (`raw`), así que v2 se aplica como filtro sobre v1: familia Qwen sin
`</think>` → no válido; si la respuesta no cabe en la cola se hereda v1 (el eco
es corto y siempre cabría). (2) F1_v2 anula las predicciones de los registros
rechazados; no re-extrae. Control: los 45 F1_v1 recomputados coinciden con los
publicados al 4.º decimal. **Nota de nombres:** el encargo citaba
`nsumonte/higia-benchmark-externos`, que solo tiene MCQ; las generaciones NER
de A.6-bis están en `nsumonte/higia-generacion-abierta`.

| modelo | JSON v1 (Dis/Symp/Drug) | JSON v2 | F1 v1 → v2 (Dis/Symp/Drug) |
|---|---|---|---|
| `base` | 1.000 / 0.980 / 1.000 | 0.012 / 0.148 / 0.280 | sin cambio |
| `control` | 1.000 / 0.964 / 0.996 | 0.012 / 0.184 / 0.224 | sin cambio |
| `qwen_grpo` | 0.988 / 0.956 / 1.000 | 0.176 / 0.584 / 0.656 | sin cambio |
| `d03` | 0.464 / 0.852 / 0.876 | 0.408 / 0.796 / 0.816 | **0.2435→0.2210 / 0.2920→0.2884 / 0.4971→0.4774** |
| `openbio8` | 0.908 / 0.964 / 0.988 | 0.496 / 0.676 / 0.396 | sin cambio |
| `v9` | 0.604 / 0.884 / 0.936 | 0.580 / 0.848 / 0.920 | 0.2937→0.2882 / 0.2978→0.2852 / 0.5345→0.5328 |
| resto (9) | ver `t2_json_corregido.md` | a ≤ 0.004 de v1 | sin cambio |

**Lectura.**
1. **Ningún F1 externo cambia** (Δ = 0.0000 en los 27 pares de A.6-bis). No
   hay errata de F1 en filas externas.
2. **La columna «JSON válido» de la tabla unificada debe reemplazarse por la
   v2.** En `base`, `control` y `qwen_grpo` el v1 medía eco, no formato.
3. **Errata de F1, fila nuestra:** `d03` DisTEMIST 0.2435 → 0.2210 y DrugTEMIST
   0.4971 → 0.4774 (borradores dentro de un canal sin cerrar, 111 TP en
   DisTEMIST). El orden `eu_v7` > `v9` > `d03` no cambia.
4. **Errata de lectura en el README de `higia-generacion-abierta`:**
   `openbio8` no «formatea perfectamente y se abstiene»: en 41 / 29 / 59 % de
   los documentos **copia la plantilla** `{"menciones": ["mención literal", ...]}`.

## §GRPO-16 — Espejo HF de `control`: lado HF verificado, lado cluster sin acceso (13-oct-2026)

**Qué se hizo.** Se calculó el sha256 de los pesos de
`nsumonte/higia-qwen3.5-9b-sft-control@96a79ce` (un solo archivo,
`model.safetensors`, 19 306 305 296 bytes): **`6a7edbd8624ff8d17482747d8def793b301fc2d616e9643145b2de567aae9aa7`**.
Coinciden el LFS oid de HF y la copia local en los dos nodos. El
`conversion.json` del espejo dice que viene de
`higia_qwen3.5_9b_control_onpolicy/checkpoint-1-2966/tfmr`. **El lado del
cluster (`/data/higia_train/vllm/control`) no se midió:** las Spark no tienen
`/data` ni acceso al cluster. Por eso **no se anotó «espejo verificado»** ni en
esta bitácora ni en la ficha de HF. El comando para correr en el cluster está en
`~/higia_runs/t4/t4_espejo_control.md`.

**Por qué importa.** `cola_control_receta.sh` reescribe
`/data/higia_train/vllm/control` con `ckpt_para_vllm.py --force` a partir del
último checkpoint del experimento. Si se volvió a correr después del 22-sep, el
directorio del cluster puede no ser lo que se subió.

**Evidencia indirecta (no es una verificación).** La corrida A100 de A.4 (sobre
la ruta del cluster) y la del espejo en GB10 coinciden en accuracy
(0.8804 / 0.8853), terminación (0.778 / 0.777) y think p50 (1714 / 1722). En
244 de 1229 respuestas, los primeros 2000 caracteres son idénticos byte a byte.

**Nota aparte.** La ficha HF del espejo dice «PeruMedQA-2022 0.8411», y la fila
`control` de A.4 da 0.8299. Probablemente son protocolos distintos; hay que
confirmarlo al editar la ficha.

## §GRPO-17 — Deriva GB10/A100 en elicitación MCQ: −1.0 punto en n=200, igual al ruido entre corridas en el mismo GB10 (13-oct-2026)

**Qué se corrió.** `control` (pesos `6a7edbd8…`) en GB10 (spark-60c3), con el
protocolo de A.4 sin modificar: `eval_vllm.py` (sha256 `a05569a6…`, el de
`cdd58ed`), greedy, elicitación `Respuesta: (`, `native`, `max_new 4096`. Se
usó una muestra aleatoria simple de 200 preguntas de EUNACOM original (seed
20261013; el arnés no tiene columna de dificultad). Se comparó con su corrida
A100 archivada (`higia-grpo-resultados@a171a83`,
`qwen_init/init__original.jsonl`) y con la corrida GB10 del exp. 4. Todo está en
`~/higia_runs/t3/` (`t3_deriva.py`, `t3_deriva_mcq.md`, 200/200 líneas).

| comparación | n | Δ acc | flips | Δ NLL |
|---|---:|---:|---:|---:|
| A100 → GB10 (esta tanda) | 200 | −0.010 | 8 | +0.092 |
| A100 → GB10 (exp. 4) | 200 | +0.005 | 8 | −0.046 |
| **GB10 → GB10 (exp. 4 vs. esta tanda)** | 200 | **−0.015** | **6** | +0.138 |
| A100 → GB10 (exp. 4) | 1229 | +0.0049 | 52 | −0.019 |

**Lectura.**
1. **La deriva entre hardware no se distingue del ruido entre corridas en el
   mismo hardware.** Dos pasadas greedy en el mismo GB10 difieren tanto como
   A100 contra GB10.
2. **Los flips no se concentran en márgenes bajos de la elicitación** (margen
   mediano 0.998 en los que cambian y 0.9985 en los que no): vienen de que el
   razonamiento diverge.
3. **Criterio de escalado (|Δ| > 0.01):** no se supera estrictamente
   (0.010 / 0.005). **Decisión pendiente:** no volver a medir la fila del base
   de A.4 por el hardware. Sí reportar los Δ de A.4 menores que ~1 punto con la
   banda de ruido entre corridas, o con varias pasadas.

**Frase citable.** «La deriva GB10/A100 en elicitación es de −1.0 punto sobre
n=200 (+0.5 sobre 1229), con 8 flips (4 %) que no se concentran en márgenes
bajos; dos corridas del mismo modelo en el mismo GB10 difieren en la misma
medida (−1.5 puntos, 6 flips).»

## §GRPO-18 — Ablación de régimen: el presupuesto forzado no fabrica colapsos; los fabricaba un bug de `presupuesto_forzado()` (13-oct-2026)

**Qué se corrió.** DisTEMIST (los mismos 250 documentos) con
`--think_budget 2048 --respuesta_max 4096`, el régimen de `cola_ner_budget.sh`.
Se usó `eval_ner_clinico.py` @`cdd58ed` sin modificar (sha256 `99761cc0…`),
greedy, `native`, con la plantilla propia de cada repo. Modelos:

- `qwen_grpo` (`@5771c72`, pesos `1530cd4e…`);
- `google/medgemma-27b-it@2d3e00e` (`0bca704b…`);
- `m42-health/Llama3-Med42-8B@ceab7e7` (`aced5790…`; su respuesta se recorta a
  1085 tokens por `max_position_embeddings`);
- `FreedomIntelligence/HuatuoGPT-o1-8B@afc8b26` (`6f47cf1e…`);
- `eu_v7` (`93a6e406…`) como referencia, usando `exp2/tb`.

Hardware: spark-60c3 y spark-cfea. Las salidas nuevas tienen 250/250 líneas.
Todo está en `~/higia_runs/t1/` (`cola_t1.sh`, `t1_regimen.py`,
`t1_regimen.md`).

**El bug.** `presupuesto_forzado()` genera la fase 1 con `stop=["</think>"]`:

1. Quien **cierra solo dentro del presupuesto** se detiene en la marca y nunca
   recibe la fase 2 de respuesta. En `eu_v7` son 184 de 250 documentos, todos
   sin JSON; los 65 que sí tienen JSON son justamente los cierres forzados.
2. Quien **termina por EOS sin canal** (todos los externos) recibe un
   `</think>` espurio después de su respuesta completa, y el parser solo lee lo
   que viene después de la marca.

Para separar el régimen del bug se corrió un diagnóstico con la fase 1
corregida, **con\*** (`t1/presupuesto_corregido.py`). Es un envoltorio que no
toca el arnés.

| modelo | gen. libre p50 | F1 sin | F1 con | F1 con* | JSON_v2 sin / con / con* |
|---|---:|---:|---:|---:|---|
| `medgemma27` | 132 | 0.3858 | 0.2965 | 0.3846 | 0.984 / 0.704 / 0.984 |
| `med42_8` | 158 | 0.3318 | **0.0684** | 0.3322 | 0.960 / 0.148 / 0.960 |
| `huatuo8` | 947 | 0.2615 | 0.2526 | 0.2743 | 0.936 / 0.856 / 0.964 |
| `eu_v7` | 1388 | 0.3602 | **0.1526** | **0.3710** | 0.936 / 0.260 / 0.996 |
| `qwen_grpo` | 8192 | 0.1065 | **0.4943** | 0.4936 | 0.176 / 1.000 / 0.996 |

**Lectura.**

- Con el arnés de A.6 tal cual, el presupuesto hunde a 4 de 5 modelos y rescata
  al único que nunca cierra solo. Ese daño es el bug: con la fase 1 corregida
  **ningún modelo pierde** (Δ entre −0.001 y +0.013) y `qwen_grpo` mantiene su
  +0.39.
- El daño no correlaciona con el largo del razonamiento. Lo que lo determina es
  terminar antes de 2048 tokens. Bien implementado, el presupuesto solo ayuda, y
  solo a quien no sabe cerrar.
- **«El presupuesto forzado fabrica colapsos» no es un efecto del régimen.**
  Esto corrige §GRPO-11 (sorpresa 1): el colapso de v7 sí es un artefacto, pero
  de la implementación del presupuesto, no del presupuesto.

**Erratas nuevas.**

- HISTORIA §A.6 / §7.4 / §33 («al base le arregla la tarea y a los SFT se la
  rompe»): la mitad «rompe» es el bug.
- README de `higia-generacion-abierta` («el presupuesto forzado no es
  neutral»).
- Las filas de A.6 medidas con presupuesto (d03, v9, v7, control) están
  afectadas en los documentos que cerraron solos. Solo la del base es fiable,
  porque cierra solo en 0 de 250.

**Decisión pendiente (no ejecutada).** Corregir `presupuesto_forzado()` en una
versión nueva del arnés y volver a medir esas filas.

---

## §GRPO-19 — Las filas de A.6 con presupuesto, re-medidas con el arnés corregido (13-oct-2026)

**Qué se corrió.** Se ejecutó la decisión pendiente de §GRPO-18.
`presupuesto_forzado()` quedó corregido en `eval_ner_clinico.py` @b9b19f7
(`PRESUPUESTO_VERSION = "v2"`, sha256 `c54c0f44…`). Sin `--think_budget` el
arnés no cambia. Con presupuesto, la fase 1 ahora distingue tres casos:

- **Cerró solo** dentro del presupuesto: se le deja generar la respuesta.
- **Terminó por EOS** sin marca: la respuesta ya está completa y se respeta tal cual.
- **Agotó el presupuesto:** cierre forzado y fase 2, igual que antes.

Se volvieron a medir `base`, `control`, `d03`, `eu_v7` y `v9` en los tres NER,
con 250 documentos por conjunto. Los parámetros son los de `cola_ner_budget.sh`:
greedy, `native`, `--think_budget 2048 --respuesta_max 4096`. octopus corrió
base, control y v7; pegasus corrió d03 y v9. Todos terminaron con exit 0 y 250
líneas por conjunto. Los pesos coinciden con los de exp. 1 y 2. Los archivos
están en `~/higia_runs/a6tb/`: `cola_a6tb.sh`, `salida/*.meta`, `a6tb_tabla.py`,
`a6tb_tabla.md` y `a6tb_resumen.json`.

**DisTEMIST (F1 exacto).**

| modelo | sin presupuesto | con presupuesto, arnés viejo (A.6) | con presupuesto v2 | Δ v2 − viejo | JSON_v2 (/250) | cerraron solos / forzados |
|---|---:|---:|---:|---:|---:|---:|
| `base` | 0.0021 | 0.492 (JSON 249) | 0.4937 | +0.002 | 247 | 0 / 250 |
| `control` | 0.0114 | 0.493 (JSON 249) | 0.4957 | +0.003 | 249 | 0 / 250 |
| `d03` | 0.2435 | 0.435 (JSON 230) | 0.4409 | +0.006 | 248 | 16 / 234 |
| `v9` | 0.2937 | 0.346 (JSON 202) | **0.3975** | **+0.051** | 244 | 49 / 201 |
| `eu_v7` | 0.3602 | 0.156 (JSON 69) | **0.3686** | **+0.213** | 249 | 184 / 66 |

**Los tres NER con presupuesto v2 (F1 exacto; entre paréntesis, sin presupuesto).**

| modelo | DisTEMIST | SympTEMIST | DrugTEMIST |
|---|---:|---:|---:|
| `base` | 0.4937 (0.0021) | 0.3313 (0.0729) | 0.4982 (0.1258) |
| `control` | **0.4957** (0.0114) | **0.3316** (0.0679) | 0.5034 (0.1299) |
| `d03` | 0.4409 (0.2435) | 0.3147 (0.2920) | **0.5771** (0.4971) |
| `eu_v7` | 0.3686 (0.3602) | 0.3264 (0.3195) | 0.5684 (0.5471) |
| `v9` | 0.3975 (0.2937) | 0.3086 (0.2978) | 0.5554 (0.5345) |

En SympTEMIST, cerraron solos / forzados: d03 90/160, v7 200/50, v9 126/124. En
DrugTEMIST: d03 135/115, v7 226/24, v9 183/67. base y control agotan el
presupuesto siempre (control cerró solo en 1 de 750). Ningún documento terminó
por EOS sin marca. JSON_v2 queda en ≥ 244/250 en las 15 celdas.

**Lectura.**

1. **Control de consistencia.** base y control casi nunca cierran solos, así que
   el bug no los tocaba. Reproducen A.6 a +0.002/+0.003, dentro de la deriva
   A100↔GB10. La fila de `control` de A.6 también es fiable; esto corrige la
   errata de §GRPO-18, que la daba por afectada.
2. **La pérdida de JSON de A.6 es exactamente el bug.** Los documentos que
   cierran solos cuadran con lo que faltaba en A.6: v7 69 + 184 ≈ 250, v9
   202 + 49 ≈ 250 y d03 230 + 16 ≈ 250. Con la corrección, todos los modelos
   responden en ≥ 244/250.
3. **v7 no colapsa: 0.369 contra 0.156.** Con presupuesto bien implementado,
   v7 queda a +0.008 de su F1 sin presupuesto. El presupuesto no le hace nada
   porque cierra solo en el 74 % de los documentos.
4. **Con presupuesto, el orden en DisTEMIST es control ≈ base (0.49–0.50) >
   d03 (0.44) > v9 (0.40) > v7 (0.37).** Bajo ese régimen, los SFT siguen por
   debajo del base en DisTEMIST: v7 queda a −0.125 (−25 %), no a −68 %. El
   patrón no se generaliza:
   - En SympTEMIST los cinco caen en 0.31–0.33.
   - En DrugTEMIST los tres SFT superan al base (+0.06 a +0.08).

   La parte de A.6 que sigue en pie es más débil: con presupuesto, el SFT empeora
   DisTEMIST entre 0.05 y 0.13 respecto del base, mejora DrugTEMIST y deja
   SympTEMIST igual.
5. **El presupuesto solo ayuda, y ayuda más a quien menos cierra.** Mueve al base
   y al control +0.26 a +0.49, a d03 +0.02 a +0.20, a v9 +0.01 a +0.10 y a v7
   +0.007 a +0.021. Ningún Δ es negativo en las 15 celdas.

**Erratas (reemplaza la lista de §GRPO-18).**

- **HISTORIA §A.6:**
  - La fila «con presupuesto 2048» de v7 pasa a 0.369 (JSON 249), la de v9 a
    0.398 (244) y la de d03 a 0.441 (248).
  - El resultado n.º 1, «v7 perdió el 68 %», se retira. A lo sumo queda «bajo
    presupuesto, v7 queda −0.125 bajo el base en DisTEMIST; sin presupuesto es
    el mejor de los cuatro».
  - La premisa de los canarios de GRPO («el accuracy no detecta el daño») hay
    que re-argumentarla sin ese ejemplo.
- **HISTORIA §7.4 / §33 y README de `higia-generacion-abierta`:** lo de «al
  base le arregla la tarea y a los SFT se la rompe» pasa a «al base le arregla
  la tarea y a los SFT no les hace nada».
- **Ficha de HF de v7:** corregir lo mismo.

## §GRPO-20 — Prefill del razonamiento en MedQA-es (T7): la penalización del español se replica y es mayor que en EUNACOM (14-oct-2026)

**Qué se corrió.** Repetimos el exp. 4 (§GRPO-13) sobre `medqa_es_original_formatted.json` completo (sha256 `d3d5a849…`, n = 1041), con `qwen_grpo` (octopus, pesos `1530cd4e…`) y `control` (pegasus, `6a7edbd8…`). Las tres condiciones son las mismas que en el exp. 4:

- **A:** libre.
- **B:** `<think>\nAnalicemos este caso paso a paso.`
- **C:** `<think>\nLet's analyze this case step by step.`

Parámetros: `eval_vllm.py` @cdd58ed sin modificar (sha256 `a05569a6…`), greedy, elicitación, `native`, `--max_new 4096`. Las 6 corridas terminaron con exit 0 y 1041 líneas cada una.

**Archivos** (en `~/higia_runs/t7/`):

- `cola_t7.sh`
- `salida/*.meta`
- `t7_analiza.py`, que reutiliza `idioma`, `escape` y `mcnemar` de `analiza_exp4.py`
- `t7_prefill_medqa.md`
- `t7_resumen.json`

| modelo | A libre | B es | C en | B−A (McNemar p) | C−B (p) | acc terminadas A / B / C | NLL A / B / C | think es en B | escape en B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen_grpo` | 0.8646 | 0.8146 | 0.8655 | −0.0500 (1.5e-6) | +0.0509 (5.9e-6) | 0.938 / 0.864 / 0.950 | 2.59 / 4.09 / 2.45 | 99.4 % | 2.0 % |
| `control` | 0.8742 | 0.8367 | 0.8732 | −0.0375 (2.7e-4) | +0.0365 (2.9e-4) | 0.974 / 0.943 / 0.971 | 1.99 / 2.84 / 2.10 | 87.0 % | 21.1 % |

El exp. 4 (EUNACOM) dio B−A = −0.0195 (p 0.020) en qwen_grpo y −0.0236 (p 0.002) en control.

**Control de terminación.** B termina más que A, porque los razonamientos son más cortos: 0.892 contra 0.799 en qwen_grpo. Restringido a las preguntas que terminaron en A y en B, la caída se mantiene:

- **qwen_grpo:** 0.939 → 0.910, con 28/5 discordantes (p = 6.6e-5).
- **control:** 0.980 → 0.966, con 8/0 discordantes (p = 0.008).

**Lectura.** El hallazgo «razonar en español cuesta exactitud» queda blindado: se replica en un segundo benchmark, con un efecto 2–2.5 veces mayor, y no es un efecto de truncamiento. Retomar el razonamiento en inglés devuelve la exactitud de A (C−A = ±0.001). Además, qwen_grpo sigue el prefill español mejor que control (escape 2 % contra 21 %) y paga más por hacerlo.

**Frase para el paper:** «Forzar el razonamiento en español reduce la exactitud también en MedQA-es (n = 1041): −5,0 puntos en el modelo GRPO y −3,8 en el control (McNemar p < 0,001 en ambos), con un efecto mayor que en EUNACOM. Retomar el razonamiento en inglés anula la caída, y esta persiste al restringirse a las respuestas que terminaron en ambas condiciones.»

## §GRPO-21 — Logit lens con targets limpios (T5): el mapeo de ids del exp. 5 metía letras de alternativas y el espacio en los buckets; las lecturas cualitativas se sostienen y cambian las cifras (14-oct-2026)

**Qué se hizo.** Rehicimos los targets trilingües desde cero, con procedencia:

- **Fuentes.** Wikidata (ítems con MeSH, etiqueta y alias es/en/zh) filtrado por las ramas clínicas del árbol MeSH 2026 de NLM.
- **Criterio.** Cada id del bucket debe ser una palabra completa de un token en el tokenizer de la familia. Se excluyen cognados e ids compartidos, y se verificó que es∩en∩zh = ∅.
- **Resultado.** Qwen: 69 pares (99 / 159 / 54 ids). Llama: 16 pares (26 / 46 / 8 ids).
- **Archivos.** `uq/t5/`: generador `construir_targets_v2.py`, JSON con campo `provenance`, `fuente/` con sus sha256 y `t5_config.yaml` con los hashes.

Re-corrimos el lens (`t5_lens.py`) sobre las mismas generaciones del exp. 5: 1229 preguntas por checkpoint en los 6 checkpoints. En una sola pasada se calculan tres conjuntos:

- **v2:** los targets nuevos.
- **viejo1:** los pares reconstruidos del exp. 5, solo con el id principal.
- **viejo:** el exp. 5 tal cual.

**Control.** El conjunto «viejo» reproduce el exp. 5 con |Δ| = 0.000.

**Contaminación del exp. 5.** `logit_lens_v2.load_targets_as_token_ids` agrega el primer token de cada variante aunque sea un fragmento. Por eso:

- Los buckets es/en del exp. 5 contenían las letras A–E y palabras funcionales. Los ids dominantes eran ' de', ' la', ' the', ' of', 'mente'.
- El bucket zh contenía el espacio (id 220), que se llevaba el 61–92 % de su masa.

El arnés no se modificó. La corrección está en los targets y en el conteo propio.

**Lecturas** (detalle en `~/higia_runs/t5/t5_lens_limpio.md`):

| lectura | viejo (exp. 5) | v2 | veredicto |
|---|---|---|---|
| control ≡ qwen_grpo | ±0.4 en bandas | |Δ| máx 0.12 / 0.40 / 0.03 en la grilla | blindado |
| Llama: el SFT baja el inglés profundo | 27.2 → 13.3 (grpo 13.4) | 18.2 → 5.2 (grpo 5.7) | blindado en dirección; la cifra cambia |
| llama_grpo, 13.4 contra 8.0 publicado | — | viejo1 9.8; v2 5.7 | 3.6 de los 5.4 puntos de diferencia eran fragmentos del mapeo |
| Qwen, es en la salida | 24–27 | 7.9–9.3 | «el español aparece en la salida» se debilita: ⅔ eran letras y fragmentos |
| Qwen, en en la banda 0.75–1 | 43.3 / 50.0 / 49.9 | 55.8 / 65.9 / 65.9 | el inglés domina más todavía |
| zh | 0.1–4.0 «no interpretable» | ≤ 0.2 en los entrenados; 1.8 en el Qwen base | interpretado: casi vacío |

**Chequeo de frecuencia.** El criterio de «ningún id > 1 % del bucket» no se puede cumplir con 8–159 ids, porque incluso un reparto uniforme lo supera. Lo reemplazamos por dos verificaciones:

- **Id dominante:** debe ser una palabra clínica, y lo es en todos los buckets v2.
- **Robustez:** las conclusiones deben resistir quitar el top-1 y los top-3 de cada bucket. Se sostienen en Qwen (4.7/95.0/0.3 en control y qwen_grpo) y en el contraste SFT de Llama (es 59.6 % → 78.2 % sin los top-3).

**Limitación.** Llama v2 tiene solo 16 pares, porque pocas palabras médicas en español son un solo token en su tokenizer, y ' trauma' se lleva el 33–52 % del bucket es. Por eso las cifras absolutas de Llama son frágiles; los contrastes entre sus tres checkpoints no.

**Pendiente para el texto.** Si el paper o la HISTORIA citan «27.2 → 13.3», «24–27 % de es en la salida» o «zh = otro», hay que reemplazarlos por las cifras v2.

## §GRPO-22 — Truncamiento del lens (T6): a 4096 el lens cambia hasta 7.4 puntos, pero por la respuesta en español, no por el razonamiento (14-oct-2026)

**Qué se corrió.** El subset fue de 100 preguntas del EUNACOM (seed 20261014) con los 3 checkpoints Qwen. Sobre cada uno se aplicó el lens v2 (T5) a dos generaciones: la de 1024 del exp. 5 y una nueva de 4096.

Para separar efectos, la generación de 4096 se midió también cortada en dos puntos:

- en `</think>`, para tener solo el razonamiento;
- en sus primeros 1024 tokens.

La respuesta posterior a `</think>` se obtuvo por resta. Las salidas están en `~/higia_runs/t6/`: `out/`, `descomp.sh`, `t6_tabla.py` y `t6_truncamiento.md`. Para correr esto se pausó la cola de octopus unos 50 min, y d07 de T8 se rehace completo.

**Banda 0.75–1.00 con v2, es / en (×100)**

| | 1024 (exp. 5) | 4096 · primeros 1024 | 4096 · solo think | 4096 · respuesta | 4096 completo |
|---|---|---|---|---|---|
| `base` | 4.7 / 54.2 | 5.1 / 52.8 | 5.7 / 50.7 | 23.9 / 25.6 | 8.2 / 47.4 |
| `control` | 5.4 / 64.2 | 5.5 / 64.0 | 6.1 / 62.7 | 32.1 / 34.3 | 9.9 / 58.6 |
| `qwen_grpo` | 5.2 / 66.2 | 5.3 / 65.0 | 4.8 / 64.5 | 32.2 / 35.3 | 10.1 / 58.8 |

En la generación de 4096 terminaron 73, 78 y 93 de 100 (contra 2, 1 y 3 a 1024).

**Regla de la spec (|Δ| > 2): RECALIFICAR.** El máximo es 7.4, en el inglés de qwen_grpo.

**Lectura.**
- **El cambio es de composición.** A 1024 el exp. 5 solo midió razonamiento, porque `</think>` aparece en el token ~1500–1650. La respuesta final en español, que es un 15–20 % de las posiciones a 4096, tiene un perfil opuesto.
- **El razonamiento se sostiene.** Dentro de `<think>` las diferencias son ≤ 1.8 en control y qwen_grpo. En base son 3.5: su razonamiento largo mezcla algo más de español.
- **No hay divergencia entre corridas.** La comparación con los primeros 1024 tokens da ≤ 1.4.

**Cambio para el texto.** «Inglés en capas profundas» vale para el **razonamiento**, no para toda la generación. Con la respuesta incluida, el español profundo sube de ~5 a ~10 puntos.

## §GRPO-23 — Barrido de α de WiSE-FT (T8): la accuracy es una meseta hasta α = 0.8 y la NLL baja de 3.3 a 1.3 (15-oct-2026)

**Qué se corrió.** Se construyeron merges θ = α·base + (1−α)·v9 con la receta de d03: `merge_ckpts.py` con donante v9, luego `ckpt_para_vllm.py --base base`. Tienen sha256 de pesos en `~/higia_runs/t8/merges/sha256.txt`.

| merge | α | sha256 |
|---|---:|---|
| d03 | 0.3 | `d86b9c91…` (reproducido byte a byte) |
| d06 | 0.6 | `c0484419…` |
| d07 | 0.7 | `390dd8c8…` |
| d08 | 0.8 | `7aadd244…` |

Los cuatro se evaluaron en el EUNACOM original con 5 órdenes de alternativas: S0 canónico más S1–S4 de `make_shuffled_variants`, seeds 01–04. El protocolo cluster euS1–5 de A.2 no está disponible localmente. Configuración: `eval_vllm.py` @cdd58ed, greedy, elicitación, `native`, `max_new 4096`; 1229 líneas × 5 por modelo. pegasus corrió d03 y d06; octopus, d07 y d08. Archivos: `~/higia_runs/t8/` (`t8_analiza.py`, `t8_alpha_sweep.md`, `t8_resumen.json`).

| α | modelo | acc (5 órdenes) | majvote | NLL | ECE | terminación |
|---:|---|---:|---:|---:|---:|---:|
| 0.0 | v9 (A.2) | 0.8631±0.0042 | -- | 3.196 | 0.133 | 0.945 |
| 0.3 | d03 (GB10) | 0.8693±0.0059 | 0.8779 | 3.256 | 0.128 | 0.965 |
| 0.6 | d06 | 0.8638±0.0058 | 0.8747 | 2.268 | 0.135 | 0.972 |
| 0.7 | d07 | 0.8627±0.0036 | 0.8747 | 1.693 | 0.134 | 0.967 |
| 0.8 | d08 | 0.8672±0.0049 | 0.8828 | 1.303 | 0.128 | 0.957 |
| 1.0 | base (A.2) | 0.8259 | -- | 0.693 | 0.099 | 0.780 |

**Puente con A.2.** d03 en GB10 da 0.8693, contra 0.8700 publicado, y NLL 3.26 contra 3.17.

**d03 contra d08.** No se distinguen en accuracy: Δ = −0.0021, IC95 [−0.0088, +0.0050]; McNemar en S0 da 49/39 discordantes, p = 0.34.

**Criterio noto / G-NLL** (NLL < 1.0 con acc ≥ 0.86). Ningún merge lo cumple, así que no se corrieron. α = 0.9 queda propuesto como siguiente paso.

**Lectura.**
- La accuracy es plana entre α = 0 y 0.8; recién el base solo (α = 1) pierde 4 puntos.
- La NLL baja de forma monótona con α.
- El ECE no se mueve: lo que el merge corrige es la confianza extrema de los errores.

**Conclusión de merging: CORREGIR.** α = 0.3 no es un óptimo; es un punto cualquiera de la meseta de accuracy. Si se pide no perder accuracy y mejorar la NLL, α = 0.8 domina a d03. Hay que corregir dos tipos de afirmación en el texto:
- «d03 es el merge recomendado»;
- «el merge no mejora la NLL»: es cierto a α = 0.3 (3.17 contra 3.20 de v9), pero falso a α ≥ 0.6.

En su lugar conviene reportar la curva.

## §GRPO-24 — Varianza de NUBes (T9): el ranking es estable en 5 órdenes y «+0.165» se reproduce; 0.6035 es una corrida alta (16-oct-2026)

**Qué se corrió.** Cuatro modelos: `qwen_grpo`, `d03`, `control` y `medgemma27`. Cada uno se evaluó en 5 órdenes de presentación de las 1500 frases de NUBes (`random.Random(k).shuffle`, k = 1–5). Todo lo demás quedó fijo: `eval_nubes.py` (sha256 `b12f08b5…`), variante de prompt 1 y greedy.

- **Reparto por nodo.** octopus corrió qwen_grpo, medgemma27 y control orden 5; pegasus, d03 y control órdenes 1–4. Los pesos de control son idénticos en los dos nodos (`6a7edbd8…`).
- **Integridad.** 20 corridas con exit 0 y 1500 líneas cada una.
- **Incidente.** Los órdenes 3–5 fallaron una primera vez porque `ninja` no estaba en el PATH de `cola_t9b.sh`. Se corrigió y se relanzaron.
- **Archivos.** `~/higia_runs/t9/` (`datos/`, `salida/`, `t9_analiza.py`, `t9_nubes_var.md`).

| modelo | publicado | 5 órdenes (F1 macro negado/incierto) | media ± sd | frases distintas vs. ref. |
|---|---:|---|---:|---:|
| `qwen_grpo` | 0.6035 (A100) | 0.585, 0.575, 0.596, 0.598, 0.590 | 0.589 ± 0.009 | 151–176 |
| `d03` | 0.5530 | 0.547, 0.529, 0.548, 0.545, 0.528 | 0.540 ± 0.010 | 163–177 |
| `control` | 0.4384 | 0.427, 0.428, 0.454, 0.397, 0.413 | 0.424 ± 0.021 | 294–322 |
| `medgemma27` | 0.3586 (A100) | 0.355 ×5 | 0.3547 ± 0.0002 | 23–26 |

**Diferencias apareadas por orden.**

| contraste | media ± sd | mínimo |
|---|---:|---:|
| qwen_grpo − control | +0.165 ± 0.025 | +0.142 |
| qwen_grpo − d03 | +0.049 ± 0.009 | |
| d03 − control | +0.116 ± 0.021 | |
| control − medgemma27 | +0.069 ± 0.021 | |

**Lectura.**
- **El arnés no es determinista entre órdenes.** Entre ~11 y ~21 % de las frases cambian de salida en los modelos Qwen que razonan, y ~1.6 % en medgemma27. La causa probable es la composición del lote de vLLM; no está verificado.
- **El ranking es estable.** Los rangos de los 5 órdenes no se solapan, y todos los contrastes apareados son positivos en los 5 órdenes.
- **«RL mejora NUBes +0.165»: blindado.** Hay que agregarle el ± 0.025.
- **«0.6035»: frágil como cifra puntual.** Supera los 5 órdenes (máximo 0.598). En la Tabla 5 conviene reportar 0.589 ± 0.009 y las medias del resto de la columna.

## §GRPO-25 — Deriva MCQ GB10/A100 (C2): −1.0 punto en 200 preguntas, flips en márgenes altos; sin ALERTA (16-oct-2026)

**Qué se corrió.** Nada nuevo en GPU. El par que pide la spec ya existía en T3 (§GRPO-17); C2 solo le agrega el margen de elicitación en logits.
- **Muestra.** 200 preguntas de EUNACOM original, muestreo aleatorio simple con seed 20261013 (`~/higia_runs/t3/muestra200_qids.json`, sha256 `7cca6c54…`).
- **Modelo.** `control`, pesos `6a7edbd8…`.
- **GB10.** `~/higia_runs/t3/control_gb10_200.jsonl` (sha256 `52c74c85…`, 200/200 líneas), con `eval_vllm.py` `a05569a6…` @cdd58ed sin modificar: greedy, `native`, `max_new 4096`.
- **A100.** `higia-grpo-resultados@a171a83`, `evaluaciones/qwen_init/init__original.jsonl`, restringido a las mismas 200 preguntas.
- **Control de ruido.** La corrida GB10 del exp. 4 (condición A) sobre las mismas 200 preguntas.
- **Margen.** `c2_margen.py` calcula log p(top1) − log p(top2) sobre `scores`, con piso 5e-6.
- **Archivos.** `~/higia_runs/c2/` (`c2_margen.py`, `c2_resumen.json`, `c2_deriva_mcq.md`).

| comparación (n = 200) | Δ acc | flips (solo-x / solo-y) | McNemar p | Δ NLL | margen de los flips | margen p50 sin flip |
|---|---:|---:|---:|---:|---|---:|
| A100 → GB10 | −0.010 | 8 (4 / 2) | 0.69 | +0.092 | 2.6–12.2 | 9.8 |
| A100 → GB10 (exp. 4) | +0.005 | 8 (3 / 4) | 1.00 | −0.046 | 2.6–12.2 | 9.8 |
| GB10 → GB10 | −0.015 | 6 (4 / 1) | 0.38 | +0.138 | 9.6–12.2 | 10.1 |

**Lectura.**
- **Los flips no están en márgenes chicos.** Todos superan los 2.6 logits. Solo el 0.5 % de las preguntas sin flip tiene margen < 2.
- **Ningún flip conserva el texto.** El razonamiento greedy diverge, y cada corrida llega con confianza a una respuesta distinta.
- **La deriva entre hardware no se distingue de la deriva entre corridas** en el mismo GB10.
- **ALERTA (|Δ acc| > 0.01): no se dispara.** |Δ| = 0.010 queda justo en el umbral. La fila base de la Tabla 2 no se re-mide en A100.
- **Frase para Methods** (reemplaza el TODO). La plantilla «concentrated at margins < Y» no aplica:
  > Cross-hardware drift on elicitation accuracy is −1.0 points over n = 200 paired questions (8 answer flips, McNemar p = 0.69; +0.5 points over all 1,229 questions). Flips are not concentrated at small elicitation margins (all ≥ 2.6 logits); they arise from divergent greedy reasoning traces, and two runs on the same GB10 differ by as much (−1.5 points, 6 flips).

## §GRPO-26 — WiSE-FT α = 0.9 (C1): mejor punto de la curva y G-NLL vuelve al nivel del base — ALERTA (16-oct-2026)

**Qué se corrió.**
- **Modelo.** `d09` = 0.9·base + 0.1·v9, con la receta de T8: `merge_ckpts.py --metodo promedio --modelos base:0.9 v9:0.1 --donante v9` + `ckpt_para_vllm.py --base base`.
  - Pesos sha256 `585da3ecad09591fb162e802cd67a492bde0621ef863416642074d59004d4b3e`, verificado en los dos nodos y agregado a `t8/merges/sha256.txt`.
  - Base `704bfea6…`, v9 `0bdf100d…`.
- **Arnés.** `eval_vllm.py` `a05569a6…` @cdd58ed, sin modificar.
- **Evaluación.** Protocolo T8: 5 órdenes (S0 canónico + seeds 01–04), greedy, `native`, `max_new 4096`. S0–S2 en pegasus y S3–S4 en octopus, 5 × 1229 líneas.

| α | modelo | acc (5 órdenes) | majvote | NLL | ECE | Brier | term. |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0.0 | v9 (A.2) | 0.8631 ± 0.0042 | -- | 3.196 | 0.133 | 0.2672 | 0.945 |
| 0.3 | d03 | 0.8693 ± 0.0059 | 0.8779 | 3.256 | 0.128 | 0.2577 | 0.965 |
| 0.6 | d06 | 0.8638 ± 0.0058 | 0.8747 | 2.268 | 0.135 | 0.2700 | 0.972 |
| 0.7 | d07 | 0.8627 ± 0.0036 | 0.8747 | 1.693 | 0.134 | 0.2692 | 0.967 |
| 0.8 | d08 | 0.8672 ± 0.0049 | 0.8828 | 1.303 | 0.128 | 0.2585 | 0.957 |
| **0.9** | **d09** | **0.8747 ± 0.0069** | **0.8869** | **0.958** | **0.114** | **0.2365** | 0.864 |
| 1.0 | base (A.2) | 0.8259 | -- | 0.693 | 0.099 | 0.2178 | 0.780 |

**Criterio: acc ≥ 0.86 y NLL < 1.0.** Se cumple, y se corrió la rama condicional con `c1_rama.sh` (sha256 `925ff613…`).

- **noto.**
  - Corrida: `eval_vllm.py`, `preguntas_noto_formatted.json` (`b9e170d1…`), pareada con S0.
  - Resultado: **0.6021** contra 0.8714, Δ −0.269. Pierde 352 y gana 21 (McNemar p ≈ 1e-78).
  - Calibración: ECE 0.352, terminación 0.510.
  - Lectura: el déficit es igual al del resto (Δ del base −0.285, de v9 −0.296); el nivel es el más alto de los SFT.
- **G-NLL AUROC.**
  - Pipeline: `uq/exp5/exp5_lens.py` (`39cb9634…`) gen + lens sin modificar, max_new 1024, definición de `compute_uq.final_logprobs`.
  - **0.7037**, IC95 bootstrap 0.663–0.747.
  - Validación del cálculo: sobre los pkl del cluster del base reproduce exactamente 0.6844.
  - Puente exp5 GB10 (mismas preguntas y pipeline): base 0.7176, qwen_grpo 0.6645, control 0.6180.
  - Δ apareados de d09 (`gnll_pareado.py`, 2000 remuestreos, seed 0):

    | contra | Δ | IC95 |
    |---|---:|---|
    | base | −0.014 | −0.063 … +0.035 |
    | qwen_grpo | +0.039 | −0.008 … +0.086 |
    | control | +0.086 | +0.034 … +0.137 |

- **Entropía semántica.**
  - Corrida: `uq/se_gen.py` (`0c4c3186…`): K=10, T=0.6, top-p 0.9, max_new 1024, sampling seed = índice. Barajas `make_shuffled_variants` seed00–09 con `end_anchor '<|im_end|>'`; las 00–04 son idénticas byte a byte a las de T8.
  - Resultado: **SE AUROC 0.7595**, ECE 0.0316, majvote 0.8877. Con K=4: 0.7206.
  - Sin puente GB10 para SE: el base no se corrió con este pipeline.

**Lectura.**
- **ALERTA: G-NLL > 0.65.** Es robusta: el IC completo queda sobre el umbral, y d09 es indistinguible del base en el mismo pipeline.
- **Cambia la Tabla 3 y la discusión de incertidumbre.** «El SFT destruye la señal barata» pasa a ser «el SFT la destruye; WiSE-FT con α = 0.9 la recupera al nivel del base sin perder la accuracy del SFT».
- **d09 queda como candidato a checkpoint principal.** Es el mejor de la curva en acc, majvote, NLL, ECE y Brier. Su costo es la terminación (0.864).
- **Decisión de autoría, no ejecutada.**

**Archivos.**
- `~/higia_runs/c1/` (`c1_alpha09.md`, `c1_resumen.json`, `uq/c1_rama.json`, `uq/gnll_pareado.json`).
- Salidas: `salida/`, `uq/salida/`, `uq/d09_greedy/`, `uq/se/`.
- Pesos: `~/higia_runs/modelos/d09` en los dos nodos.

## §GRPO-27 — Entropía semántica del base bajo el pipeline de C1 (O1): base 0.802 vs d09 0.760; α = 0.9 no recupera la SE (19-oct-2026)

**Qué se corrió.**
- **Modelo.** Base genuino, pesos sha256 `704bfea6f4aab951896794fd206a47be66d4f3ee60a2dc2c6c0ee3abaa17ae0d`, verificado en los dos nodos.
- **Protocolo.** El de C1/d09 (§GRPO-26) sin cambios:
  - `uq/se_gen.py` `0c4c3186…`; K = 10, T = 0.6, top-p 0.9, max_new 1024, sampling seed = índice.
  - Las mismas barajas `c1/uq/variants/qwen/questions_seed00..09`.
  - Arnés `a05569a6…` @cdd58ed.
- **Hardware.** Seeds 0–6 en pegasus y 7–9 en octopus; 10 × 1229 líneas.
- **Cálculo.** `o1/o1_analiza.py`, con la definición de `compute_uq.py`.

| modelo | K | SE AUROC | SE ECE | SE Brier | majvote | muestras truncadas |
|---|---:|---:|---:|---:|---:|---:|
| base | 10 | **0.8021** | 0.0187 | 0.0846 | 0.8812 | 97.7 % |
| base | 4 | 0.7469 | 0.0129 | 0.0898 | 0.8804 | 97.7 % |
| d09 | 10 | **0.7595** | 0.0316 | 0.0934 | 0.8877 | 90.1 % |
| d09 | 4 | 0.7206 | 0.0445 | 0.1045 | 0.8820 | 90.1 % |

- **Δ apareado base − d09 (K = 10):** +0.043, IC95 +0.006 … +0.082 (bootstrap por pregunta, 2000 remuestreos, seed 0).
- **Frase para la nota de la Tabla 3:** «semantic entropy of the interpolate vs base under one pipeline: 0.760 vs 0.802».

**Truncación (decisión documentada).**
- Con T = 0.6 y max_new 1024, el base termina solo el 2.3 % de las muestras y d09 el 9.9 %. El ~26 % de la especificación es el corte greedy/4096 de HISTORIA §3.5 (26,5 %).
- La SE principal usa **todas** las muestras, truncadas incluidas, igual que d09 en C1. La elicitación es forward-only tras la generación, cortada o no.
- Sensibilidad:
  - solo terminadas (preguntas con ≥ 2 terminadas): base n = 58, todas correctas, AUROC indefinido; d09 n = 226, 0.596;
  - estrato de 6–10 de 10 truncadas: base 0.801, d09 0.756, que reproduce la cifra principal.
- Límite: en ambos modelos la SE se calcula sobre razonamiento mayormente cortado.

**Corrección a §GRPO-26 y a `c1_alpha09.md`.**
- Los pkl publicados del cluster para el base (G-NLL 0.6844, SE 0.7691) son de **max_new 3072**: gen_len máximo 3072, y 17/1229 preguntas tocan el tope. En C1 se atribuyó max_new 1024 al protocolo publicado, y eso era incorrecto.
- El docstring de `se_gen.py` dice «protocolo A.1/run_all.sh». Se deja así para conservar el sha; lo que comparte con A.1 es la receta de muestreo, no el max_new.
- La comparación interna del GB10 (todo a 1024) sigue siendo homogénea. Parte del corrimiento cluster→GB10 del base (0.684 → 0.718 en G-NLL, 0.769 → 0.802 en SE) puede venir de ese tope.

**Lectura.**
- WiSE-FT α = 0.9 recupera la G-NLL del base (Δ −0.014, n.s.), pero **no la SE** (Δ −0.043, significativo).
- La ALERTA de §GRPO-26 se mantiene solo para la señal de una pasada.

**Archivos.**
- `~/higia_runs/o1/` (`o1_se_base.md`, `o1_resumen.json`, `o1_tabla.md`, `se/`, `cola_o.sh`).
- `c1/c1_resumen.json["SE_un_pipeline"]`.

## §GRPO-28 — d09 bajo prefill A / B / C (O2): B−A = +0.3 pts (p = 0.76); el costo del idioma interno se disuelve en el interpolado (19-oct-2026)

**Qué se corrió.**
- **Modelo.** d09, pesos `585da3ec…`.
- **Diseño.** Exp. 4 / T7 exacto:
  - mismos `exp4/prompts/qwen_{A_libre,B_es,C_en}.json`;
  - EUNACOM original, n = 1229, apareado;
  - greedy, elicitación, `native`, max_new 4096.
- **Arnés.** `a05569a6…` @cdd58ed.
- **Corrida.** Octopus, de 09:48 a 13:27; 3 × 1229 líneas.
- **Análisis.** `o2/o2_analiza.py`, con las definiciones importadas de `exp4/analiza_exp4.py`.

**Chequeo de manipulación.**
- Think en español: A 52.3 %, B 100 %, C 0 %. Escape del prefill: B 0.6 %, C 12.0 %.
- A diferencia de `control` y `qwen_grpo`, que en condición libre razonaban 100 % en inglés, **d09 razona en español la mitad de las veces sin que se le pida**.

| condición | acc [IC95] | term. | acc terminadas (n) | NLL | ECE | Brier |
|---|---:|---:|---:|---:|---:|---:|
| A libre | 0.8674 [0.849, 0.886] | 0.858 | 0.9062 (1055) | 0.980 | 0.1177 | 0.2474 |
| B es | 0.8706 [0.852, 0.889] | 0.926 | 0.8946 (1138) | 1.073 | 0.1238 | 0.2538 |
| C en | 0.8804 [0.862, 0.898] | 0.802 | 0.9422 (986) | 0.816 | 0.1019 | 0.2174 |

**Contrastes (McNemar exacto).**
- **B−A:** +0.0033 (48/52, p = 0.764). Entre las 1010 terminadas en ambas: +0.0079, p = 0.229.
- **C−B:** +0.0098 (p = 0.235). Entre las 957 terminadas en ambas: +0.0115, **p = 0.013**.
- **Exp. 4:** B−A fue −0.0195 (`qwen_grpo`, p = 0.020) y −0.0236 (`control`, p = 0.002).
- **Post hoc, por idioma espontáneo en A:**
  - preguntas donde A pensó en inglés (n = 585): B−A −0.015 (p = 0.22);
  - preguntas donde A pensó en español (n = 643): B−A +0.020 (p = 0.11).

**Lectura.**
- **Aplica la (ii): «la interpolación hacia el base también disuelve el costo del idioma interno».**
- **Matiz.** Parte de la disolución es de diseño. d09 ya razona en español en la mitad de las preguntas, así que B solo cambia el idioma en la otra mitad. En esa mitad, el costo es −1.5 (n.s.).
- C sigue siendo la mejor condición en accuracy, NLL, ECE y Brier.
- **Sección que toca:** el resultado del costo del idioma interno. No hay rótulos R3/R6 en el repo; ver `o2_d09_prefill.md`.

**Archivos.** `~/higia_runs/o2/` (`o2_d09_prefill.md`, `o2_tabla.md`, `o2_resumen.json`, `salida/`).

## §GRPO-29 — Tasas de terminación por re-parseo (TERM): 4 celdas de la Tabla 5 y 18 de la Tabla 6; v4 sigue en «--» (21-oct-2026)

**Qué se hizo.**
- Ningún cómputo nuevo: se re-parsearon JSONL existentes con `~/higia_runs/term/term_parse.py`.
- Las definiciones se **importan**, no se reimplementan:
  - **Generación abierta:** `agota()` y `TOPE` se extraen del AST de `exp2/entregables.py`, que no tiene guarda `__main__`. La agregación es la de su `term()`: 1 − Σ agotan / 2250 registros (750 NER con tope 8192 + 1500 NUBes con tope 6144; tope efectivo observado en openbio8/med42_8 NER).
  - **MCQ:** el `finished` por registro de `eval_vllm.py` (`finish_reason == "stop"`), tasa sum/n; en 5 órdenes, la media (`t8_analiza.py`). Los shards de exp4 se cargan con `analiza_exp4.cargar`.

**Validación (exacta).**
- v7, generación abierta: 0.9676 (publicado 0.968).
- d03, generación abierta: 0.8644 (publicado 0.864).
- d03, MCQ T8: 0.9653 (publicado 0.965). **Ese 0.965 es la media de los 5 órdenes, no S0** (S0 = 0.9634).

**T1, Tabla 5** (archivos A.6-bis, espejo de `higia-generacion-abierta@5b90b6c`, los mismos de los que salen los F1 de NER de cada fila):

| modelo | term | agotan |
|---|---:|---:|
| qwen_grpo | 0.778 | 499/2250 |
| MedGemma-27B | 0.998 | 4/2250 |
| Med42-v2 | 0.999 | 2/2250 |
| OpenBioLLM-8B | 0.998 | 4/2250 |

- Sensibilidad: qwen_grpo re-medido en GB10 (exp1) da 0.768.

**T2, Tabla 6.** Terminación A / B / C:

| modelo, conjunto | A | B | C |
|---|---:|---:|---:|
| qwen_grpo, EUNACOM | 0.908 | 0.967 | 0.921 |
| control, EUNACOM | 0.777 | 0.872 | 0.772 |
| llama_grpo, EUNACOM | 0.999 | 1.000 | 1.000 |
| qwen_grpo, MedQA-es | 0.799 | 0.892 | 0.780 |
| control, MedQA-es | 0.597 | 0.701 | 0.589 |
| d09, EUNACOM | 0.858 | 0.926 | 0.802 |

- **Chequeo T7, exacto.** Entre las preguntas terminadas en A y B:
  - qwen_grpo: n = 788, 0.939 vs 0.910, 28/5 discordantes;
  - control: n = 558, 0.980 vs 0.966, 8/0.
- El prefill en español **sube** la terminación en todas las filas Qwen (+6 a +10 puntos). Las caídas de accuracy de B no vienen de truncar más.

**T3, v4: sigue en «--».**
- El 0.867 / 0.876 de la Tabla 1 viene de la tanda de UQ del cluster (A.1, `run_queue_v4.sh`, `MAX_NEW=1024`), no de A.2/4096.
- Esa tanda leía el checkpoint local `/data/higia_train/ckpts/higia_qwen3.5_9b_v4_top25_1ep/...` y escribía en `/data/higia_uq_v4`, ambos en el cluster.
- Ni las salidas ni el checkpoint están en octopus o pegasus, ni en los datasets o modelos públicos de `nsumonte`.
- Sin `HF_TOKEN` en el entorno no se pudieron revisar los repos privados.
- No se corrió nada.

**Discrepancias en celdas ya publicadas.**
- **Tabla 5, control (init): el paper dice term 0.012; la misma función da 0.428** (1287/2250 agotan, `exp1/salida/control_*`; exp2_tabla.md también da 0.428). El 0.012 parece copiado del «JSON sin eco» de DisTEMIST.
- **Tabla 1, base 0.735:** viene de HISTORIA §3.5 (otra corrida). A.2 da 0.780. Las fuentes de la columna son heterogéneas (§3.5, §GRPO-7, T8, C1).

**Archivos.** `~/higia_runs/term/` (`term_parse.py`, `term_resumen.json` con ruta y sha256 de cada JSONL, `term_report.md`).

## §GRPO-31 — TERM-2: majvote de qwen_grpo y de las bases débiles por re-parseo; PeruMedQA sigue en «--» (21-oct-2026)

*(Numerada §GRPO-31 por instrucción de la tarea; no existe una §GRPO-30 en este archivo.)*

**Qué se hizo.**
- Sin GPU. Se re-parsearon salidas existentes con funciones del arnés importadas:
  - `uq/compute_uq.py`, ejecutado tal cual;
  - `signo`, `clave`, `medir` y `leer`, extraídos del AST de `exp3/analiza_exp3.py`;
  - `calibracion.metricas`.
- Archivos en `~/higia_runs/term2/`.

**Validaciones (exactas).**
- d09, majvote: 0.8877 con K = 10 y 0.8820 con K = 4, vía `compute_uq.py` con un adaptador que solo renombra campos.
- Filas A.1 de qwen_grpo, qwen_base, Llama base y Llama v1: idénticas a las publicadas.
- MedQA-es: prueba pareada p = 0.2954 (32/42); NLL 0.6720 / 1.9390.
- Medbullets-es: p = 0.4049 (14/9); NLL 1.4389 / 5.1615.
- Ojo: 0.4049 redondea a 0.40; el 0.41 del paper es un doble redondeo.

**Celdas nuevas.**
- **qwen_grpo, majvote 0.881.**
  - Fuente: tanda de UQ post-RL (`exp5/hf_ref/post_grpo/qwen_grpo.tar`, sha256 `165a4a62…`), K = 4 muestreadas con T = 0.6 y top-p 0.9, leídos de los pkl.
  - Es majvote muestreado, no greedy sobre órdenes. Con K = 4, d09 da 0.882.
  - El greedy 0.886 de la Tabla 1 es de otra corrida (A.4, 4096); el greedy de la tanda UQ es 0.8714.
- **Llama-3.1-8B, majvote base 0.578 y +SFT (v1) 0.655.** Re-parseados de `higia-uq-llama_base@464b5e3` y `higia-uq-llama_v1@6945c3c` (públicos).
- **Salamandra (0.211 / 0.540) y Qwen1.5-MoE (0.344 / 0.545).** Son valores publicados en A.1 con el mismo `compute_uq.py`, pero **no re-parseables**: sus salidas no están en los nodos ni en repos públicos. Se proponen con la marca «from A.1, not re-parsed».

**Se quedan en «--».**
- **Terminación de las 6 filas de bases débiles.** La tanda A.1 no registra `finished` (solo `gen_len`). `gen_len < max_new` sería una definición nueva, y además no es comparable: el base Qwen da 98,6 % por ese criterio, frente a 0.780 o 0.735 con `eval_vllm`.
- **PeruMedQA, McNemar base–control y NLL.** No hay JSONL por pregunta de peru22 del base genuino. Viene de la corrección A.4 del 30-sep, en el cluster.
  - Se buscó en los nodos (`*peru*`), en `exp3/ref`, en `t3/a100/evaluaciones` y en HF.
  - `higia-grpo-resultados` es privado: da 401 sin token, y según su README no trae el base.

**Archivos.** `~/higia_runs/term2/` (`term2_report.md`, `valida_p2.py`, `valida_p2.json`, `term2_insumos.json`, `qwen_grpo_uq/`, `d09_adaptador/`, `hf_uq/`).

**Adenda §GRPO-31 (21-oct, con `HF_TOKEN` del usuario, solo como variable de entorno).**
- **Fuentes privadas:**
  - `higia-uq-hidden-states@4e829c3/pre_grpo/{salamandra_base,salamandra_v1,qwenMoE_base,qwenMoE_v4,qwen_v4_top25}.tar`;
  - `higia-grpo-resultados@a171a83/evaluaciones/{qwen_init/init,grpo_control_r1c/final}__peru22.jsonl`.
- **Validación:** `compute_uq.py` reproduce exactas las 5 filas A.1, y peru22 del cluster reproduce A.4 (control 0.8299, GRPO 0.8346).
- **Majvote:**
  - Salamandra base 0.211, +SFT 0.540;
  - MoE base 0.344, +SFT 0.545.
  - **Hallazgo:** los bases de Salamandra y MoE tienen **K = 3** (seed00–02), no 10. Con K = 3, los +SFT dan 0.497 y 0.481. La tabla publicada compara K distintos.
- **Terminación de las bases débiles:** sigue en «--». A.1 no registra `finished`, y sus topes son heterogéneos (1024 en las bases débiles y en v4, 3072 en Qwen base y Llama).
  - El greedy de v4 (0.867) se midió con 774/1229 respuestas en el tope de 1024.
- **peru22 del cluster:** NLL de control **2.336** y de GRPO 2.571; prueba pareada control–GRPO 39/44, p = 0.661.
  - El base sigue sin JSONL en ningún repo. Va a la cola GB10.
- **En cola:**
  - octopus: `peru22/cola_peru.sh`, base y luego qwen_grpo;
  - pegasus: control y luego `t3v4/cola_t3v4.sh`, v4 (`nsumonte/higia-qwen3.5-9b-v4-top25-1ep@04dd0ed`) en EUNACOM S0 con max_new 4096.

**Cierre de colas (21-oct).**

*T3 (complementa §GRPO-29).* v4 = `nsumonte/higia-qwen3.5-9b-v4-top25-1ep@04dd0ed`, pesos del hub sha256 `39c3bd4b…`.
- Convertido con `ckpt_para_vllm.py --base base` (sha `321854ce…`). Sin convertir, vLLM rechaza el formato del trainer.
- `eval_vllm`, EUNACOM S0, 4096, en pegasus: **acc 0.8617** contra 0.8674 publicado (Δ −0.6, dentro de la deriva; sin alerta). **Terminación 0.622**, NLL 1.008.
- Salida: `t3v4/salida/v4__euS0.jsonl` (sha `dc28484e…`).
- Tabla 1, terminación de v4: -- → 0.622. Declarar que su greedy de 0.867 viene de A.1 (1024, 63 % cortadas), o reemplazarlo por 0.862 para que la fila salga de un solo protocolo.

*P2 (complementa §GRPO-31).* peru22 en GB10, con el protocolo A.4 y los tres modelos:

| modelo | acc | NLL | terminación |
|---|---:|---:|---:|
| base | 0.8411 | 0.912 | 0.681 |
| control | 0.8392 | 2.087 | 0.704 |
| qwen_grpo | 0.8392 | 2.537 | 0.889 |

- Todo cae dentro de ±1 pt de A.4.
- Prueba pareada base–control: 35/33, **p = 0.904**.
- Tabla 2, PeruMedQA: McNemar -- → 0.90; NLL -- → 0.91 / 2.09 (GB10).
- Archivos: `~/higia_runs/peru22/` (`cola_peru.sh`, `analiza_peru.py`, `peru22_tabla.md`, `peru22_resumen.json`).
