# Datasets de Higia

Los corpus de entrenamiento y los conjuntos de evaluación que construimos, y la
razón de cada decisión de composición. Casi todas salen de un experimento que
salió mal primero.

Cifras verificadas contra los ficheros en disco el 9 de septiembre de 2026.
Detalle experimental completo en `PRESUPUESTO_Y_MERGING.md`, §1–35.

```
6 corpus de entrenamiento · 9 conjuntos de evaluación · 7 fuentes primarias
```

---

## 1. De dónde sale cada cosa

```
FUENTES                      PROCESOS                      CORPUS
─────────────────────        ─────────────────────         ──────────────────
HEAD-QA        12 381   ──┐  contaminacion.py         ┌──  v5        124 685
CasiMedicos       622 ⚠ ──┤   solape literal con test │    v7        176 418
PubMed          ~46 k   ──┼  generar_cot_mcq.py       ├──  v9        133 470
PeruMedQA       8 380   ──┤   rejection sampling ×4   │    control    41 545
Qwen3.8-27B  (profesor) ──┘  barajado de clave        └──
                             tope de NOTA (1 200)
```

`⚠ CasiMedicos` entra en el entrenamiento **y** se usa para evaluar. Cualquier
número medido sobre él lleva esa advertencia delante.

---

## 2. Corpus de entrenamiento

Cada uno responde a una hipótesis distinta sobre por qué el SFT no superaba al
base. Ninguno lo consiguió en EUNACOM; `control` sí en CareQA.

### `corpus_v5.json` — 124 685 registros

**Composición:** v4 (115 198, prosa PubMed) + 9 487 MCQ con CoT on-policy.

v4 era prosa de abstracts; el test es opción múltiple. El modelo nunca había
visto el formato en el que se le evaluaba.

> **La decisión.** Generar el razonamiento con **el propio modelo base**
> (on-policy), no con un profesor externo. Un CoT ajeno enseña a imitar a otro
> modelo; uno propio refuerza lo que ya sabe hacer. Ganó **+7,5 puntos** sobre
> v4-full — real, pero insuficiente para alcanzar al base.

### `corpus_v6_mas_refuerzo.json` — 48 863 registros

**Composición:** 48 071 trazas PubMed rehechas + 792 de refuerzo.

Las trazas originales de PubMed eran cortas y mecánicas. Este corpus las
regenera y añade preguntas con «ninguna de las anteriores» como correcta.

> **La decisión.** Tope duro de **4 096 tokens** por registro, prompt y
> respuesta incluidos. Los 258 que se pasaban se acortaron con un modelo
> económico vía OpenRouter en vez de truncarlos: **una traza cortada a media
> frase enseña a no terminar**, que es justo la patología que intentábamos
> quitar.

### `corpus_v7.json` — 176 418 registros

**Composición:** v6 + MCQ on-policy + replay + ítems NOTA.

El ensamblado grande. Lo que cambia no es solo qué entra, sino cómo se calcula
la pérdida sobre cada tipo.

> **La decisión — tres tipos de registro, tres tratamientos.**
> - **A y B (instancias y Q&A):** el canal `<think>` vacío va enmascarado en la
>   pérdida. Sin eso el modelo recibía gradiente por producir un bloque de
>   razonamiento vacío.
> - **C (MCQ):** trazas on-policy del propio 9B.
> - **Replay:** el 30 % con el canal de pensamiento activo, para no borrar el
>   comportamiento que ya tenía.

### `corpus_v9.json` — 133 470 registros

**Composición:** v4 (115 198) + 18 272 MCQ destilados del 27B. **Sin PubMed.**

El Qwen3.8-27B saca 0,9015 en EUNACOM frente al 0,8763 del 9B: 2,5 puntos de
margen real sobre el techo del muestreo on-policy. Sus trazas son además más
cortas (p50 649 tokens frente a 1 768) y cierran el canal el 99,8 % de las veces.

> **La decisión — fuera PubMed.** El experimento `eval_incorpus` había mostrado
> que el conocimiento inyectado no se aprendía: el modelo iba *peor* justo donde
> había visto el material. Mantenerlo era gastar el 35 % del corpus en algo
> medido como inútil. Resultado: un profesor 2,5 puntos mejor produjo un alumno
> **peor** (0,8631).

### `corpus_control.json` — 41 545 registros

**Composición:** on-policy puro, sin conocimiento nuevo.

Si el SFT daña al modelo, ¿es por lo que le enseñamos o por cómo se lo
enseñamos? Este corpus quita la primera variable: solo trazas que el propio
modelo ya producía.

> **La decisión.** Ningún dato externo, solo la receta. Respondió la pregunta
> —la receta explica **−0,37 de los −1,72** puntos de daño, un quinto— y de paso
> produjo el mejor modelo SFT del proyecto: **0,8980 en CareQA frente a 0,8770
> del base**, la única victoria limpia y con margen que tenemos.

---

## 3. Los MCQ intermedios

No son corpus de entrenamiento: son la materia prima de la que salen los MCQ con
razonamiento. Aquí es donde se filtró la contaminación y se corrigieron los
sesgos de la fuente.

| Fichero | Ítems | Composición | Para qué |
|---|---:|---|---|
| `mcq_fuentes.json` | 13 011 | HEAD-QA + CasiMedicos, sin filtrar | Volcado bruto |
| `mcq_limpio.json` | 13 003 | HEAD-QA 12 381 · CasiMedicos 622 | Tras el filtro de contaminación · fuente del CoT |
| `mcq_noto_train.json` | 1 600 | 767 NOTA-positivos + 752 negativos (HEAD-QA); 33 + 48 (CasiMedicos) | Corregir que el modelo nunca elige «ninguna de las anteriores» |
| `mcq_v6_limpio.json` | 2 600 | MCQ derivados de abstracts PubMed | Anclar el conocimiento inyectado a formato de examen |
| `mcq_peru_train.json` | 3 134 | PeruMedQA 2018-2020 | Entrenamiento in-domain |
| `mcq_peru_test.json` | 1 076 | PeruMedQA 2022 · 1 solo ítem con NOTA | Test in-domain sin fuga temporal |
| `mcq_todo.json` | 20 331 | Todo lo anterior unificado | Entrada única del generador de CoT |
| `prompts_control.json` | 60 000 | Prompts sin respuesta | Generar el corpus `control` on-policy |

### El sesgo de NOTA, y por qué hay un tope de 1 200

En PeruMedQA, **4 004 preguntas llevan «ninguna de las anteriores» como opción y
es la correcta en exactamente 1**. Meterlas todas habría enseñado cuatro mil
veces que NOTA nunca es la respuesta — justo el sesgo que los 800 ítems
NOTA-positivos intentaban corregir, ahogados 5 a 1.

Por lo mismo se excluyen **2023-2025**: desde 2023 el 100 % de las preguntas
lleva NOTA como quinta opción y nunca es correcta. Antes era el 0,1 %. EUNACOM
está en el 0,3 %, o sea que el formato pre-2023 es el que se parece al test.
Entrenar con el nuevo habría enseñado que una de las cinco opciones está siempre
ocupada y nunca vale.

---

## 4. Las seis condiciones de EUNACOM

1 229 preguntas reescritas de seis formas sobre el mismo caso clínico. Cada
variante aísla una habilidad distinta; comparadas entre sí dicen si el modelo
razona sobre el caso o reconoce el patrón pregunta→respuesta.

| Condición | Qué cambia | Qué aísla |
|---|---|---|
| `original` | nada | línea de base |
| `shuffle` | mismas opciones, otro orden | preferencia por una **letra** en vez de por un contenido |
| `paraphrase` | las opciones se reformulan sin cambiar significado | emparejamiento por **cadena literal** |
| `noto` | la correcta se **sustituye** por «Ninguna de las anteriores» | manejo de NOTA como respuesta |
| `noto_distractor` | se **añade** NOTA pero la correcta sigue siendo la real | separa «no sabe manejar NOTA» de «se distrae con NOTA» |
| `counterfactual` | se modifica **el caso clínico** para que la respuesta cambie | razonamiento real sobre el caso |

`paraphrase`, en concreto: «Amoxicilina más ácido clavulánico» → «Amoxicilina con
ácido clavulánico».

`noto` es la condición que hunde a todos los modelos: caída de **−0,29 puntos**,
prácticamente idéntica en los cinco.

`counterfactual`, ejemplo real:

```
antes:  Niño de 3 años, ha presentado 3 episodios de otitis media en 6 meses…
        correcta: Amoxicilina + ácido clavulánico

ahora:  Niño de 3 años, sin antecedentes ni episodios previos de otitis media…
        correcta: Amoxicilina
```

### `parches_counterfactual.json` — 50 correcciones

Al reescribir casos automáticamente, algunos quedaban sin respuesta correcta o
con dos. Se revisaron uno a uno y se corrigieron a mano, cada uno con su motivo
anotado. Ejemplo real:

> *«Faltaba la causa retrococlear. Una hipoacusia sensorioneural unilateral y
> progresiva obliga a descartar schwannoma vestibular»* — se añadió esa opción y
> se movió la clave.

---

## 5. Conjuntos de evaluación externos

Construidos a partir de corpus públicos que había que adaptar. En cada uno, la
adaptación es donde estaba el trabajo — y donde una decisión mal tomada habría
producido un número plausible pero falso.

### CareQA — 5 567 preguntas × 5 barajados

`HPAI-BSC/CareQA`, exámenes FSE españoles, 2020-2024, seis categorías.
**El único benchmark clínico verdaderamente limpio.** Solape literal verificado:

```
con HEAD-QA (que está DENTRO de nuestro corpus):  0 / 6 693
con EUNACOM (nuestro test principal):             2 / 1 214
con PeruMedQA-test:                               0 / 1 073
```

> **Dos decisiones.**
> - **Rebarajar la clave.** Venía cargada hacia la tercera opción
>   (1 389 / 1 460 / 1 487 / 1 285); se rebaraja por ítem con semilla derivada
>   del índice.
> - **Cinco barajados, no uno.** La generación es *greedy*, así que el orden de
>   las opciones es la única fuente de variación — y basta para mover medio
>   punto. Con σ ≈ 0,002, los 2,1 puntos de `control` sobre el base son diez
>   veces la desviación.

### NUBes — 1 500 frases (600 + 400 + 500)

`Vicomtech/NUBes`, CC-BY-SA 3.0. 29 682 frases de historia clínica anonimizada.
La única tarea que pregunta si el modelo distingue lo **negado** de lo afirmado.
Sacar «disnea» de «sin disnea» es el error clínicamente peligroso, y ninguna
otra evaluación lo toca.

> **Tres trampas de la anotación.**
> 1. **Herencia por `Phrase`.** El alcance apunta al hallazgo directamente solo
>    en 1 404 de 2 948 casos; en 1 122 apunta a una frase que lo contiene. Sin
>    propagarlo se pierde el 38 % de los negados.
> 2. **`NegMorMarker`** (972 casos) es negación morfológica —«afebril»,
>    «asintomático»— y no tiene relación de alcance. Se deja fuera.
> 3. **NUBes no anota los hallazgos afirmados:** 8 162 negados, 2 342 inciertos,
>    **1 afirmado**. Eso descarta la tarea de tres clases — el modelo listaría un
>    hallazgo afirmado correcto y contaría como falso positivo.
>
> **Las 500 frases limpias** son distractores con oro vacío: cualquier
> extracción ahí es un falso positivo, y miden si el modelo se dispara de más.

### CasiMedicos-Arg — 553 casos anotados

`HiTZ`, etiquetado BIO de *Claim* y *Premise* sobre las explicaciones. Mide si la
explicación tiene la estructura argumentativa que anota un médico.
Split original: train 381 + val 55 + test 117.

> **La decisión — 553, no los 117 del split oficial.** El split de HiTZ existe
> para **entrenar** un etiquetador supervisado. Nosotros evaluamos *zero-shot* y
> ningún modelo ha visto las etiquetas, así que ningún split es más limpio que
> otro: los 622 textos están contaminados por igual. Quedarse en `test`
> descartaba el **79 % de los datos** a cambio de nada.

### DisTEMIST · SympTEMIST · DrugTEMIST — 250 documentos cada uno

Notas clínicas reales: enfermedades, síntomas y fármacos. La misma tarea que
CasiMedicos-Arg —copiar literalmente fragmentos de un tipo dado— pero sobre
texto que no ha visto nadie.

> **Un detalle de acceso.** Los repos traen script de carga, que `datasets` ya no
> soporta. Pero los `.conll` están sueltos en el repo: el script era solo un
> cargador. **No hace falta Zenodo** — se bajan con `hf_hub_download` y se
> parsean directamente. Eso abre también CANTEMIST y PharmaCoNER sin trabajo
> extra.

### `incorpus_original_formatted.json` — 5 394 preguntas

Generadas desde los abstracts que entraron en el corpus. Si el SFT enseñó algo,
aquí es donde tendría que notarse.

> **Lo que midió.** No se aprendió. El modelo va **peor** justo donde vio el
> material (v7 0,8517 frente a 0,8602 del base). Es el experimento que justificó
> sacar PubMed de v9.

---

## 6. Qué está contaminado

Sin esta tabla, tres de los resultados del proyecto son ininterpretables. La
contaminación no invalida un número, pero cambia lo que significa: mide
memorización, no generalización.

| Conjunto | Ítems | Estado | Qué significa el número que da |
|---|---:|---|---|
| CareQA | 5 567 | **limpio** | 0 solape con HEAD-QA, 2/1 214 con EUNACOM. Generalización real. |
| PeruMedQA-2022 | 1 076 | **limpio** | Split temporal: una pregunta de 2022 no pudo inspirar una de 2019. |
| NUBes | 1 500 | **limpio** | Historia clínica anonimizada, ajena al corpus. |
| \*TEMIST | 250 ×3 | **limpio** | Notas clínicas reales, ninguna en el entrenamiento. |
| EUNACOM | 1 229 | *ajustado sobre él* | No está en el corpus, pero es donde se tomaron todas las decisiones. |
| CasiMedicos-Arg | 553 | **622/622 en el corpus** | Los textos se entrenaron; las etiquetas argumentativas no las vio nadie. Leer como «¿sabe descomponer lo que quizá memorizó?». |
| HEAD-QA | 6 693 | **es fuente del corpus** | Inservible como benchmark de conocimiento. Solo vale para medir calibración sobre datos vistos. |
| MedExpQA | 622 | **= CasiMedicos** | Mismo split 434/63/125, mismos casos. Habría sido medir por tercera vez el mismo material creyendo que era nuevo. |

---

## 7. Cuatro decisiones de generación que costaron un experimento cada una

### El prefill en español, porque pedirlo no funciona

Pedir «responde en español» en la instrucción: **114 de 128** trazas salieron en
inglés. Empezar la respuesta del modelo con `«Analicemos este caso paso a paso.»`
y dejarle continuar: **0 de 200** en inglés.

> **Por qué.** El idioma se decide en los primeros tokens generados. Una
> instrucción compite con el prior del modelo; un prefill **ya está en el
> contexto** como texto producido, y continuar en otro idioma sería incoherente
> con lo escrito.

### `--max_tokens 6144`, no 2048

Con 2 048 la tasa de aceptación fue **0 de 32**. El desglose: **98 de 128**
muestras no llegaban a cerrar `</think>`.

> **Por qué.** El razonamiento del base promedia 2 758 tokens. Los rechazos no
> eran por razonamiento malo sino por truncación, y una traza cortada no sirve
> como objetivo de entrenamiento. Un presupuesto corto no produce trazas cortas,
> produce trazas rotas.

### `--seleccion mediana` de las 4 muestras válidas

La primera versión se quedaba con la traza correcta más breve. Resultado: **701
palabras de media frente a las 1 414 del base**.

> **Por qué importó.** Estábamos enseñando a razonar menos y luego midiendo si
> razonar menos empeoraba el resultado. La mediana conserva la distribución de
> longitud del modelo en vez de sesgarla.

### Barajado por ítem con semilla derivada del índice

Toda fuente trae la clave cargada. PeruMedQA: la E aparece en el 10,9 % frente
al 20 % de las demás, porque suele ser el hueco de NOTA. CareQA:
1 389 / 1 460 / 1 487 / 1 285.

> **Por qué la semilla es del índice.** Para que el barajado sea **reproducible
> y distinto por ítem**. Una semilla global barajaría todo el conjunto igual y
> trasladaría el sesgo en vez de romperlo.

---

*Los corpus de entrenamiento (`corpus_v5/v7/v9/control.json`) ya no están en el
sistema de ficheros; sus tamaños proceden de los registros de las corridas.*
