# Higia — resumen general del proyecto

Estado al **11 de septiembre de 2026**. Vista de conjunto de todo lo que se ha
hecho: datasets, SFT, merging, la suite de variantes y la fase de GRPO, con los
números medidos y el punto exacto en que está cada cosa.

Documentos fuente, por si hace falta el detalle:

| documento | qué contiene |
|---|---|
| `README.md` | la suite de 6 condiciones de EUNACOM: diseño y cómo correrla |
| `DATASETS.md` | los 6 corpus de entrenamiento y los 9 conjuntos de evaluación |
| `FORMATO_Y_ENTRENAMIENTO.md` | el cambio a canal `<think>` nativo y el run de 3 épocas |
| `PRESUPUESTO_Y_MERGING.md` | §1–35, el registro experimental largo (presupuesto, merging, corpus, calibración) |
| `BITACORA.md` | proceso y hallazgos, incluida la §Fase GRPO (GRPO-1 a GRPO-5) |
| `grpo/README.md`, `grpo/CONSTRUCCION.md` | la fase de RL: estado y narrativa de construcción |
| `revision/ARREGLOS_COUNTERFACTUAL.md` | los 80 ítems counterfactual intervenidos, uno a uno |

---

## 0. Qué se está construyendo, y el hallazgo que domina todo

Un modelo clínico en español sobre **`Qwen/Qwen3.5-9B`**, evaluado
principalmente contra las **1 229 preguntas EUNACOM** de opción múltiple, con
decisión por **elicitación** (se lee la logit de la letra tras el sufijo
`\n\nRespuesta: (`) y el parser de texto en paralelo solo como auditoría.

El resultado que enmarca el proyecto entero, tras nueve experimentos:

> **El SFT sobre estos datos no puede superar al base.** El 9B ya sabe casi todo
> lo que estos corpus pueden enseñarle, y mover sus pesos hacia un objetivo
> externo lo aleja de un óptimo que ya ocupaba.

Y el daño no está donde el accuracy lo mostraba:

| | base | mejor SFT (`control`) | peor (`v9`) |
|---|---:|---:|---:|
| accuracy EUNACOM (5 barajados) | **0.8804**±0.0044 | 0.8766±0.0053 | 0.8631±0.0047 |
| **NLL** (calibración) | **0.693**±0.025 | 1.735±0.071 | 3.196±0.147 |
| terminación | 0.780 | 0.769 | 0.945 |
| español | 0 % | 0 % | 99.6 % |

El accuracy cae ~1–2 puntos; **la calibración se degrada ×2.5 a ×4.6**. Ése es
el daño real, y es la firma más estable del SFT en todo el proyecto: el orden
base < control < d03 < v7 < v9 en NLL se reproduce en el ECE de las seis
condiciones **sin una sola excepción**.

Lo único que el SFT compra sin ambigüedad es **formato**: terminación y
coherencia elicitación/texto. Lo paga con conocimiento y con confianza.

De ahí la fase actual: **GRPO con recompensa verificable**, para instalar la
conducta (español, terminación, brevedad, calibración) sin repetir el daño.

---

## 1. Infraestructura

- 8 × **A100-SXM4-80GB**, host OCI.
- Entorno del RL: `/data/grpo/venv` (TRL 1.12, transformers 5.17.dev, torch 2.13,
  vLLM 0.27.1). Ningún venv previo del cluster servía.
- Artefactos pesados siempre en `/data/`. **`/` está al 82 % y no es escribible**
  — una caché de vLLM ya lo llenó una vez y mató tres colas enteras que
  escribieron ficheros vacíos sin dar un solo error (§32).
- W&B: proyecto `higia-grpo`.

Dos dependencias que no son opcionales y costaron tiempo:

- **`flash-linear-attention`**: Qwen3.5 es híbrida con capas de atención lineal;
  sin `fla`, transformers cae a una implementación de referencia que avisa en un
  warning perdido. Medido: **un paso del optimizer sin terminar en 14 minutos**.
- **vLLM es un `extra` de TRL**, así que `pip install trl` no lo impone. Todo
  parecía correcto (`import trl` OK, `GRPOConfig` con sus 189 campos, dry-run OK)
  hasta que arrancaron los 8 procesos y reventó en un import de NCCL. La
  verificación del instalador ahora importa `GRPOTrainer`, no solo `GRPOConfig`.

---

## 2. Datasets

### 2.1 Fuentes primarias

```
HEAD-QA          12 381      CasiMedicos    622  ⚠ contaminada
PubMed          ~46 000      PeruMedQA    8 380
Qwen3.8-27B (profesor)       UltraMedical (traducido)
```

### 2.2 Corpus de entrenamiento (SFT)

Cada uno responde a una hipótesis distinta sobre por qué el SFT no superaba al
base. Ninguno lo consiguió en EUNACOM.

| corpus | n | composición | qué probó |
|---|---:|---|---|
| `corpus_v4_limpio` | 118 451 | prosa PubMed | el modelo nunca vio el formato MCQ en que se le evalúa |
| `corpus_v5` | 124 685 | v4 + 9 487 MCQ con CoT **on-policy** | el desajuste de tarea era real: **+7,5 pts** sobre v4-full, insuficiente |
| `corpus_v6` | 48 863 | trazas PubMed rehechas + 792 de refuerzo NOTA | tope duro de 4 096 tokens; los 258 que se pasaban se acortaron, no se truncaron |
| `corpus_v7` | 176 418 | v6 + MCQ on-policy + replay + NOTA | tres tipos de registro con tres tratamientos de pérdida |
| `corpus_v9` | 133 470 | v4 + 18 272 MCQ destilados del 27B, **sin PubMed** | un profesor 2,5 pts mejor produjo un alumno **peor** (0.8631) |
| `corpus_control` | 41 545 | on-policy puro, sin conocimiento nuevo | **la receta explica −0,37 de −1,72 puntos de daño**, un quinto |

*(Los ficheros de corpus ya no están en disco; los tamaños vienen de los
registros de las corridas.)*

### 2.3 MCQ intermedios — la materia prima (en `data/`)

| fichero | ítems | para qué |
|---|---:|---|
| `mcq_limpio.json` | 13 003 | HEAD-QA 12 381 + CasiMedicos 622, tras el filtro de contaminación |
| `mcq_noto_train.json` | 1 600 | 800 NOTA-positivos + 800 negativos; corrige que el modelo nunca elija «ninguna de las anteriores» |
| `mcq_v6_limpio.json` | 2 600 | MCQ derivados de abstracts PubMed |
| `mcq_peru_train/test.json` | 3 134 / 1 076 | PeruMedQA 2018-2020 y 2022 (split temporal) |
| `mcq_medxpertqa_es.json` | 999 | mitad de entrenamiento del MedXpertQA traducido |
| `mcq_um_textbook_es` / `mcq_um_evol_es` | 3 738 / 3 696 | UltraMedical traducido |
| `mcq_todo.json` | 20 331 | entrada única del generador de CoT |

**El sesgo de NOTA, y el tope de 1 200.** En PeruMedQA, 4 004 preguntas llevan
«ninguna de las anteriores» y **es la correcta en exactamente 1**. Meterlas todas
habría enseñado cuatro mil veces que NOTA nunca es la respuesta. Por lo mismo se
excluye 2023-2025: desde 2023 el 100 % de las preguntas lleva NOTA como quinta
opción y nunca es correcta; antes era el 0,1 %, y EUNACOM está en el 0,3 %.

### 2.4 Conjuntos de evaluación

| conjunto | n | qué mide |
|---|---:|---|
| **EUNACOM** × 6 condiciones | 7 373 | el test principal (ver §3) |
| CareQA | 5 567 × 5 barajados | MCQ clínico español — **contaminado, ver §2.5** |
| PeruMedQA-2022 | 1 076 | in-domain, split temporal, **limpio** |
| NUBes | 1 500 | negación y alcance en historia clínica, **limpio** |
| DisTEMIST · SympTEMIST · DrugTEMIST | 250 ×3 | NER clínico abierto, **limpio** |
| CasiMedicos-Arg | 553 | estructura argumentativa — textos contaminados 622/622 |
| `incorpus` | 5 394 | ¿se aprendió el conocimiento inyectado? **No** |
| MedQA-es / Medbullets-es / MedXpertQA-es | 1 041 / 230 / 914 | traducidos, reponen la vara de generalización |

### 2.5 Contaminación — la tabla sin la que tres resultados son ininterpretables

| conjunto | estado | qué significa el número |
|---|---|---|
| PeruMedQA-2022, NUBes, \*TEMIST | **limpios** | generalización real |
| **CareQA** | **76,8 % dentro de HEAD-QA** | ya **no** es «el único benchmark limpio» |
| EUNACOM | no está en el corpus, pero es donde se tomaron todas las decisiones | ajustado sobre él |
| CasiMedicos-Arg | 622/622 textos en el corpus | «¿sabe descomponer lo que quizá memorizó?» |
| HEAD-QA | es fuente del corpus | inservible como benchmark de conocimiento |
| MedExpQA | = CasiMedicos | habría sido medir por tercera vez el mismo material |

**La corrección de CareQA (§GRPO-1.1) es el hallazgo que más cosas mueve.**
`DATASETS.md` afirmaba `0 / 6 693` de solape con HEAD-QA. El filtro del pool de
GRPO lo destapó:

```
enunciado normalizado idéntico          4 413   79.3 % de CareQA
+ conjunto de opciones idéntico         4 276   76.8 %
+ misma respuesta correcta              4 272   76.7 %
```

La comprobación original se hizo contra 6 693 ítems de HEAD-QA en vez de los
**12 381** que realmente alimentaron el corpus: se verificó el subconjunto
equivocado. Consecuencia: **la única victoria limpia y con margen del proyecto**
—`control` 0.8980 contra el base 0.8770, σ≈0.002— pasa a ser compatible con
memorización.

El matiz, con el dato delante: `control` acierta 0.8280 en HEAD-QA contra 0.8322
de mediana en el resto de fuentes (brecha **−0,004**), o sea que **no rinde mejor
donde se entrenó**. La memorización literal es débil. Eso acota cuánto de los
+2,1 puntos es memorización, pero no salva a CareQA como vara limpia.

**Propagación pendiente:** mover CareQA a la categoría de HEAD-QA en `DATASETS.md`
§6, reescribir sus §2 y §5, y sustituir la vara de generalización por
PeruMedQA-2022 más la suite traducida. Esos ficheros **no se han tocado**.

### 2.6 Reponer la vara: la suite traducida

No existe ningún examen médico latinoamericano de tamaño útil publicado — se
buscó. Lo que hay en español nativo son 265 y 466 ítems, y un tercer conjunto que
resultó ser imágenes. La vía fue traducir.

El cross-check se pudo hacer porque **HEAD-QA tiene versión inglesa paralela**
(`EleutherAI/headqa`, 6 765 alineados): se mapea es→en y se compara el candidato
inglés contra los HEAD-QA que están dentro del corpus. **Cubre el 54 %** de la
fuente; el resto no es verificable sin traducirla entera, y así queda anotado.

| candidato | n | opciones | solape |
|---|---:|---:|---|
| MedQA `en_source` test | 1 273 | 5 | **0** |
| Medbullets op5 | 308 | 5 | **0** |
| MedXpertQA Text | 2 450 | 10 → 5 recortado | **0** |
| MedMCQA val | 4 183 | 4 | 10 (genéricos) |

- **MedXpertQA lleva split** (`grpo/split_medxpertqa.py`): 999 a entrenamiento,
  914 al arnés, semilla derivada del ítem, **intersección por hash verificada = 0**
  antes de escribir nada. Verificado además que ningún conjunto del arnés tiene un
  solo ítem en el pool: EUNACOM 0/1229, CareQA 0/5567, PeruMedQA-2022 0/1076.
- **La validación juzga la traducción, no la medicina.** Exigir que un panel
  acierte el gold rechazaría las traducciones *buenas* por ser preguntas difíciles
  —MedXpertQA está diseñado para que los modelos fallen— y el sesgo se quedaría con
  lo fácil. Se valida fidelidad en dos capas: determinista (claves preservadas,
  **todos los números del original presentes**, idioma, razón de longitud) y
  consenso de fidelidad ≥2/3.
- **El traductor se eligió por coste por ítem medido**, no por precio de lista:
  `amazon/nova-micro-v1` 10/10 a $0.05/1k ítems y 1,3 s/ítem. `qwen3.7-flash`
  cuesta $0.030/M tokens y sale **8× más caro por ítem** porque razona de más.
- Resultado: **10 618 ítems aceptados de 12 031, ~$2**. Conservan el 82/78/75 %
  del original: eso es un **sesgo de selección** hacia lo que se traduce limpio, y
  los valores absolutos no son comparables con los publicados en inglés.
- La advertencia que va pegada: MedQA casi con certeza está en el preentrenamiento
  de Qwen3.5. Es **contaminación a nivel de modelo**: no se mide, no se quita, y
  traducir no la elimina.

### 2.7 Cuatro decisiones de generación que costaron un experimento cada una

1. **Prefill en español, porque pedirlo no funciona.** Instrucción «responde en
   español»: 114/128 trazas en inglés. Empezar la respuesta con *«Analicemos este
   caso paso a paso.»*: **0/200**. El idioma se decide en los primeros tokens.
2. **`--max_tokens 6144`, no 2048.** Con 2 048 la aceptación fue **0/32**: 98 de
   128 muestras no cerraban `</think>`. Un presupuesto corto no produce trazas
   cortas, produce **trazas rotas**.
3. **`--seleccion mediana`** de las 4 muestras válidas. Quedarse con la correcta
   más breve daba 701 palabras contra 1 414 del base: se estaba enseñando a razonar
   menos y luego midiendo si razonar menos empeoraba el resultado.
4. **Barajado por ítem con semilla derivada del índice.** Toda fuente trae la
   clave cargada. Una semilla global trasladaría el sesgo en vez de romperlo.

---

## 3. La suite de variantes de EUNACOM

Seis condiciones sobre las mismas 1 229 preguntas, para separar **saber medicina**
de **reconocer la alternativa correcta entre distractores**. `parent_numero` une
las seis, lo que permite análisis **apareado**: el delta por pregunta, no la
diferencia de promedios.

| condición | n | qué modifica | qué mide |
|---|---:|---|---|
| `original` | 1 229 | nada | línea base |
| `shuffle` | 1 229 | permuta alternativas | sesgo posicional |
| `paraphrase` | 1 229 | reescribe enunciado y alternativas | memorización de superficie |
| `noto` | 1 229 | la **correcta** pasa a «Ninguna de las anteriores» | capacidad de **eliminar** |
| `noto_distractor` | 1 229 | NOTA reemplaza a una **incorrecta** | control del anterior |
| `counterfactual` | 1 228 | cambia una variable clínica, cambia la respuesta | ¿sigue el modelo el cambio? |

**Por qué `noto` sola no basta.** Una caída en `noto` es ambigua: ¿no supo
eliminar, o evita el string «NOTA»? `noto_distractor` lo separa, y la posición de
NOTA se asigna con una **permutación del mismo multiset de letras correctas** con
`slot ≠ correcta`, de modo que la distribución marginal de la posición de NOTA es
**idéntica** en ambas condiciones (a=207, b=313, c=337, d=237, e=135). Lo único
que difiere es si la respuesta verdadera sigue en la lista. De ahí sale la tabla
2×2 que es el resultado central del diseño (robusto / atracción a la opción rara /
**falla al ELIMINAR** / aversión al string).

Advertencia de lectura: `noto` hereda el sesgo posicional de la clave original, así
que su **nivel absoluto está contaminado**; el delta apareado sigue siendo
interpretable, y **no se compara `noto` contra `shuffle`**, que está plano.

### 3.1 Revisión clínica de los 1 228 counterfactual

Los 1 228 venían con `needs_review: true` porque la clave nueva la generó un
modelo. Se revisaron **uno por uno**:

| veredicto | n |
|---|---:|
| OK | 1 148 |
| AMBIGUA | 34 |
| SIN_CAMBIO_DE_CLAVE | 31 |
| SIN_OPCION_CORRECTA | 9 |
| CLAVE_ERRONEA | 6 |

Los 80 problemáticos se arreglaron con **49 parches clínicos** y **31
permutaciones**. Invariante verificado sobre los 1 228: clave válida,
`needs_review: false`, ninguna clave coincide con la del original, y los 6 145
registros de las otras cinco condiciones **byte a byte iguales**.

Tres hallazgos que conviene conservar:

1. **Tres ítems venían rotos y el generador lo confesaba** en el campo
   `justificacion` (*«la nueva incorrecta debe revisarse»*, *«en este set todas son
   correctas salvo una»*). Un `grep` por esas frases los encuentra sin leer nada
   más — vale la pena correrlo sobre cualquier lote nuevo generado por un modelo.
2. **Las 6 claves erróneas seguían el mismo patrón**: el contrafactual movió una
   clave que ya era correcta porque el cambio clínico no alteraba la respuesta. Hubo
   que **reforzar el pivote** (ej. el 666: reorientado del diagnóstico al
   seguimiento, donde la composición del cálculo sí manda).
3. **Duplicación fuerte** en cirugía, urología y ORL: cuatro versiones del par
   torsión/epididimitis, cuatro del aneurisma bajo 5,5 cm, cuatro del plastrón
   apendicular. **No son observaciones independientes.**

Archivo canónico: **`data/preguntas_eunacom_variantes_v3.jsonl`**, 7 373 registros.

### 3.2 El bucle de generación, y qué estaba realmente roto

Los modelos de SFT parcial (top20/top25) muchas veces **no emiten EOS** y repiten
`## Final Response` hasta 10 veces. Dos daños distintos que conviene no confundir:

- **La elicitación NO está contaminada.** Se midió con `tools/efecto_truncado.py`
  recalculando 51 respuestas con la generación completa y truncada: **0 cambiaron
  de letra**, accuracy idéntica (0.8431). El modelo repite la *misma* conclusión.
  **Las accuracies ya medidas son válidas.**
- **El parser de texto sí estaba roto.** Si la generación se cortó antes del bloque
  final, buscaba la letra en el razonamiento entero y el patrón `\b([a-e])\)`
  enganchaba con la enumeración de alternativas, devolviendo `a` en **11 de 15**
  casos:

| subgrupo | n | acc(elicit) | acc(texto) | acuerdo |
|---|---:|---:|---:|---:|
| **con** `## Final Response` | 56 | 0.714 | 0.717 | **1.000** |
| **sin** `## Final Response` | 15 | 0.933 | 0.286 | **0.357** |

> **Corrige una conclusión anterior.** El acuerdo bajo del top25 (0,64–0,76) se
> había leído como «logits calibradas mientras el razonamiento no compromete». Era
> **incorrecto**: buena parte es el parser leyendo la enumeración.

El arreglo vive **solo en este proyecto**: `tools/eval_accuracy_variantes.py` es
una copia *generada* del harness compartido. `~/higia/shared/tools/eval_accuracy.py`
**no se modificó** (md5 verificado) — lo usan `higia-uq` y `eunacom_eval`, y el
generador **se niega a correr** si detecta que el compartido fue parcheado.

### 3.3 El sesgo de muestreo de `--n`

`eval_accuracy.py --n K` toma un **prefijo**, y como las preguntas vienen ordenadas
por `parent_numero` eso entrega un bloque clusterizado por especialidad: las
primeras ~120 son casi todas de ORL y Oftalmología. Con el top25 ese prefijo dio
**0.733** contra **0.867** sobre el set completo. Para subconjuntos hay que usar
`tools/submuestra.py`, que elige el conjunto de padres **una vez** y lo aplica a
las seis condiciones para que el apareamiento siga siendo válido.

---

## 4. SFT — lo que se entrenó y lo que se aprendió

### 4.1 El formato: de markdown al canal `<think>` nativo

El target histórico dejaba el canal nativo de Qwen **vacío** y reinventaba el
razonamiento como secciones markdown dentro del content: dos estructuras de
razonamiento superpuestas, y la de markdown sin ningún prior en el base. En SFT
parcial (8 de 32 capas) el modelo no puede sobrescribir el comportamiento
preentrenado del canal, **y se le escapa** — de ahí el bucle.

| | markdown (histórico) | native (nuevo) |
|---|---|---|
| target | `<think>\n\n</think>\n\n## Thinking\n\n{cot}\n\n## Final Response\n\n{resp}` | `<think>\n{cot}\n</think>\n\n{resp}` |
| frontera razonamiento→respuesta | la cadena `## Final Response`, carácter a carácter | `</think>`, **token único 248069** |

**El razonamiento no se quitó**: el 83 % de lo que el modelo aprende a emitir sigue
siendo razonamiento. Solo cambió el envoltorio.

**Dos bugs encontrados por el camino:**

1. **La frontera de labels estaba corrida un token.** `labels = [-100]*len(query_ids) + input_ids[len(query_ids):]`
   supone que `encode(full_input)` empieza con `encode(query)`, y **no es cierto**:
   el BPE fusiona `\n` + `\n` en un único `\n\n`, y los prefijos divergen en la
   posición 10 de 11. La frontera caía *dentro* de `</think>`. Se arregló cortando
   por **string** y concatenando ids, y se **verifica**, no se asume.
2. **`GRAD_ACCUM=120` daba 30 pasos del optimizer.** El run de 1 época del top25
   entrenó con **30 pasos en total** — buena parte de su mal comportamiento puede
   ser simplemente que estaba subentrenado.

### 4.2 Tres cambios al trainer

- El canal `<think>` vacío recibía gradiente → enmascarado en la pérdida.
- La loss no se normalizaba a través de la acumulación.
- Agrupado **por longitud**, no packing.

### 4.3 Los tres números que enmarcan el SFT

| modelo | acc(elicit) | finished | acuerdo elic/texto |
|---|---:|---:|---:|
| base `Qwen/Qwen3.5-9B` | **0.8836** | 0.735 | 0.931 |
| `top25_3ep_native` (8 de 32 capas) | 0.8153 | 0.995 | 0.982 |
| `full_3ep_native` (32 capas) | **0.7836** | 1.000 | 0.995 |

**Más SFT, peor.** Y el 0.8836 del base está **subestimado**: el 26,5 % de sus
respuestas se cortó por `max_new=4096`.

### 4.4 Presupuesto de razonamiento y checkpoint merging

- **La asimetría:** darle al base el presupuesto del SFT no lo mejora; el mecanismo
  de piso estilo s1 sí mueve al SFT. La longitud del razonamiento **no es** la
  explicación del daño (el 27B gana razonando menos).
- **WiSE-FT es lo único que recupera el rendimiento del base**: α=0.3 sobre v7 da
  0.8747 (p=0.91 contra el base) **conservando el conocimiento del corpus**, con
  coste cero de entrenamiento. `d03` (α=0.3 sobre v9) es el modelo desplegable.
- **El top25 no está subentrenado, está sobreexcitado.**

### 4.5 Las hipótesis, y su veredicto

| hipótesis | veredicto |
|---|---|
| longitud del razonamiento | descartada (el 27B gana razonando menos) |
| idioma | descartado (−1.0, p=0.75) |
| truncación del base | descartada dos veces |
| sesgo de clave | corregido, sin efecto |
| desajuste de tarea prosa↔MCQ | real; v5 lo arregló (+7,5) pero fue insuficiente |
| conocimiento de PubMed | **no se aprendió** (`eval_incorpus`: peor donde vio el material) |
| calidad del profesor | descartada (27B 2,5 pts mejor → alumno peor) |
| **la receta** | **real pero menor: −0,37 de −1,72** |

### 4.6 Tabla final del proyecto (§35)

| conjunto | métrica | base | control | d03 | v7 | v9 |
|---|---|---|---|---|---|---|
| EUNACOM | acc · 5 barajados | **0.8804**±0.0044 | 0.8766±0.0053 | 0.8701±0.0038 | 0.8693±0.0053 | 0.8631±0.0047 |
| PeruMedQA-2022 | acc | 0.8392 | **0.8411** | 0.8178 | 0.8123 | 0.8095 |
| CareQA *(contaminado)* | acc · 5 barajados | 0.8770±0.0020 | **0.8980**±0.0014 | 0.8518±0.0027 | 0.8532±0.0035 | 0.8617±0.0030 |
| CasiMedicos-Arg *(contaminado)* | F1 token | 0.8026 | 0.7922 | **0.8185** | 0.7711 | 0.7928 |
| NUBes | F1 macro | 0.523±0.32 ! | 0.520±0.33 ! | 0.580±0.16 ! | 0.513±0.15 ! | 0.520±0.16 ! |
| DisTEMIST + presupuesto | F1 exacto | 0.492 | **0.493** | 0.435 | **0.156** | 0.346 |
| matriz · `original` | acc | 0.8771 | **0.8796** | 0.8682 | 0.8625 | 0.8609 |
| matriz · `noto` | acc | **0.5924** | 0.5899 | 0.5826 | 0.5614 | 0.5647 |
| calibración | NLL · 5 barajados | **0.693**±0.025 | 1.735±0.071 | 3.172±0.183 | 2.775±0.091 | 3.196±0.147 |
| terminación | cerradas | 0.780 | 0.769 | **0.969** | — | 0.945 |
| idioma | español | 0 % | 0 % | **99.1 %** | — | 99.6 % |

`!` = la sd entre repeticiones se come la diferencia; esa fila no ordena.

**Veredicto:**

1. **`control` es el mejor SFT** — y su victoria grande (CareQA) está ahora bajo
   la advertencia de contaminación de §2.5.
2. **El base sigue ganando EUNACOM y la calibración**, ésta última por un margen
   que ninguna otra medida se acerca a compensar.
3. **`d03` es el único desplegable** por terminación e idioma, a cambio de 1 punto
   de accuracy y la peor calibración junto a v9.
4. **`v7` es el peor de los cuatro SFT en casi todo.** Su única virtud es cerrar el
   canal.
5. **La ventaja «estructural» de d03 no existe como capacidad**: vive solo en
   CasiMedicos-Arg (contaminado) y en el régimen sin presupuesto de razonamiento.
   Cuando el base puede terminar, se evapora.

### 4.7 `noto` hunde a todos por igual

La caída de `original` a `noto` es de **−0,285 a −0,301 en los cinco modelos**: el
SFT no la agrava en términos relativos. Donde el SFT sí hace daño sistemático es en
la **calibración**, y `noto` lo amplifica (ECE del base 0.10→0.33; el de v9,
0.14→0.42).

---

## 5. Fase GRPO — RL con recompensa verificable

Todo en `grpo/`. Artefactos en `/data/grpo/`. El arnés heredado (`tools/`,
`data/`, `prompts/`) **no se toca**.

### 5.1 El pool (T1)

```
15 913 registros  ·  /data/grpo/pool_v1.jsonl

tipo       mcq 69.8 % · short 10.1 % · vf 10.1 % · cloze 9.9 %
variante   original 75.3 % · shuffle 6.3 % · paraphrase 5.0 %
           counterfactual 5.0 % · noto 4.2 % · noto_distractor 4.2 %
fuente     headqa 38.7 % · perumedqa 16.1 % · um_textbook 13.0 %
           um_evol 12.1 % · v6_pubmed 10.0 % · medxpertqa 7.3 % · noto 2.7 %

abstención permitida  15.0 % del bloque MCQ estándar
NOTA correcta          0.30 %  (la tasa real de EUNACOM)
multiformato           1 615 hechos, todos en ≥2 formatos, con fact_id compartido
```

- **CasiMedicos fuera por `fuente`** (703 ítems): sus textos son los de
  CasiMedicos-Arg, contaminados 622/622.
- **Dedup por (enunciado + opciones + correcta)**, no por enunciado: la primera
  versión borraba `mcq_noto_train` **entero** (1 552 de sus 1 600 reutilizan
  enunciados de HEAD-QA cambiando una opción por NOTA).
- **No-solapamiento verificado dos veces** —al filtrar la entrada y sobre el
  fichero ya escrito— por hash y por Jaccard contra *todo* `prompts/*.json`.
- `pool_v1.heldout.jsonl` y los ítems con `split="reserva"` **nunca** entran a
  entrenamiento.

**Dificultad, medida antes de componer** (con el checkpoint de partida):

| fuente | n | accuracy | triviales |
|---|---:|---:|---:|
| um_evol | 3 692 | 0.8995 | 80.4 % |
| um_textbook | 3 737 | 0.8871 | 76.9 % |
| v6_pubmed | 2 598 | 0.8322 | 71.2 % |
| headqa | 7 762 | 0.8280 | 69.7 % |
| perumedqa | 3 082 | 0.7171 | 53.6 % |
| noto_balanceado | 1 001 | 0.6274 | 41.2 % |
| **medxpertqa** | 994 | **0.3089** | **13.2 %** |

- **HEAD-QA no está memorizada** (−0,004 contra la mediana del resto), lo que
  desmiente la hipótesis fácil.
- **UltraMedical es lo más fácil del pool**: aporta diversidad de estilo, pero como
  fuente de gradiente es la peor.
- **El filtro duro habría sido peor que el problema**: quitar el 66,9 % de triviales
  dejaba 7 575 ítems, y sin ítems que el modelo domina el Brier empujaría hacia la
  **infra**confianza, el lado contrario de la calibración que se quiere reparar. Se
  **capa al 35 %** en vez de eliminar.

**Efecto del rediseño del pool, medido:**

| | pool inicial | pool final |
|---|---:|---:|
| grupos colapsados | 0.812 | **0.438** |
| accuracy del batch | 0.969 | 0.523 |
| pares de consistencia por lote | 0 | **13.69** |
| think medio | 1 129 | 2 030 |

**Consenso ciego y un 429 disfrazado de variante mala.** El panel es
`nemotron-3-super-120b`, `deepseek-chat-v3.1` y `gemini-2.5-flash`; el script
**aborta si el generador aparece en el panel**. En la primera corrida hubo **156
HTTP 429**, y un panelista que no vota deja el consenso en dos votos, o sea
unanimidad: **el rate limit se estaba disfrazando de variante mala**. Se añadió
limitador por modelo y el consenso distingue ahora `rechazo` de `indeterminado`.
Las variantes se generan con **Qwen3.8-27B en local** con un 25 % por OpenRouter
para que un solo generador no imprima su estilo en las 7 200 variantes.
Aceptación: paraphrase 77,6 % → **97,1 %**; counterfactual 8 % → **56,6 %**.

### 5.2 La recompensa (T2) — `rewards_grpo.py`

Ocho componentes, **100 % local y determinista**, sin una llamada de red en el
loop. Smoke sin GPU: `python3 grpo/rewards_grpo.py --verbose` (16 comprobaciones).

| # | componente | qué hace |
|---|---|---|
| 1 | corrección | +1 según el verificador del formato (letra / texto / V-F / cloze) |
| 2 | abstención | +0.4 por `NS`, solo si `allow_abstain` |
| 3 | Brier verbalizado | −(q − 1{correcto})² sobre la confianza declarada |
| 4 | idioma | bonus si la prosa está en español |
| 5 | formato | bonus por cerrar el canal y emitir veredicto parseable |
| 6 | presupuesto | penalización lineal **solo sobre el exceso** |
| 7 | ancla | ver abajo |
| 8 | consistencia | bonus AND cuando dos formatos del mismo `fact_id` aciertan |

Las comprobaciones fijan que `correcta > abstención > error confiado`, que el
Brier es una scoring rule propia (declarar siempre 0.99 no es explotable) y que
el presupuesto **no premia brevedad** (10 y 20 tokens con presupuesto 20 puntúan
igual; 60 puntúa menos).

**El ancla no puede ser una KL de grupo, y la primera versión estaba mal.**

- KL(π_θ‖π_base) estimada sobre las G rollouts **aporta gradiente cero**: en GRPO
  la ventaja se centra dentro del grupo, y eso es un escalar por grupo.
- `r_ancla(i) = log π_base(letra_i|x)` sí varía entre hermanos, pero su media es
  −[KL + H(π_θ)]: **no es un bonus anti-colapso sino una penalización de
  entropía**, cuyo óptimo aislado es una delta sobre el argmax del base. Anclaba a
  la *decisión* del base, no a su *distribución*.
- **Lo que se usa:** `r_ancla(i) = log π_base(a_i) − log π̂_θ(a_i)`, cuya media es
  −KL(π_θ‖π_base) exacta. `π̂_θ` es la distribución empírica de letras dentro de las
  G rollouts (el logprob real no llega a la reward function de TRL). El plug-in con
  G=8 es sesgado, pero el signo y la dirección del gradiente son correctos, y las
  letras raras reciben un `−log π̂` mayor: ése es el empuje anti-colapso. Hay
  **prueba de regresión** en el smoke: un grupo colapsado en el argmax del base
  puntúa por debajo de uno que reproduce su distribución (−0.0149 vs −0.0018).

**El ancla apunta siempre a `Qwen/Qwen3.5-9B`**, nunca al checkpoint de inicio: el
base es el único modelo del proyecto con la calibración intacta. Se precomputa
offline (`precompute_base_letters.py` → `/data/grpo/base_letras.jsonl`).

**El detector de idioma está validado contra terreno independiente:** 0,0 % para
base y control, 99,8 % para d03, 100 % para v9, contra el 0/0/99,1/99,6 % que midió
el proyecto por su cuenta. Reproduce los cuatro.

**La consistencia no se disparaba nunca.** Con 128 prompts muestreados de 15 130, la
esperanza de que dos hermanos del mismo `fact_id` caigan en el mismo lote es
**0,34**: el componente existía y estaba muerto. Arreglo: barajar por **unidades**
manteniendo hermanos contiguos, con `shuffle_dataset=False`. Medido: 13,69 pares.

### 5.3 El trainer (T3) — `run_grpo.py` + `launch_grpo.sh`

TRL `GRPOTrainer`, DeepSpeed ZeRO-2, **full-parameter siempre, incluido el smoke**
(validar con LoRA algo que va a correr full es validar otra cosa).

- **Detección de capacidades, no suposiciones**: el script inspecciona los campos
  reales de `GRPOConfig` y **aborta** si falta alguno crítico. TRL 1.12 trae
  `epsilon_high` (0.28), `beta=0`, `loss_type="dr_grpo"`, `importance_sampling_level="token"`,
  `vllm_importance_sampling_correction`, `mask_truncated_completions`. **No trae
  dynamic sampling de DAPO** — anotado como el siguiente margen.
- **Colocado vs servidor, medido:** colocado **520 s/paso (57,8 h/run)** contra 630
  s/paso (70 h) del servidor. La hipótesis de que la caché KV pequeña era el cuello
  de botella resultó **falsa**: pesa más perder la mitad de las GPUs.
- **El presupuesto de generación no se puede recortar.** La distribución de think
  de `control` sobre EUNACOM está **censurada en el techo** (p90=p95=p99=4096); con
  2 560 se truncaría el 32,6 %.
- **Aritmética del batch:** `per_device_train_batch_size = G = 8` daba OOM — el
  vocabulario de Qwen3.5 son ~248k tokens y el tensor de logits es
  `per_device × 4096 × 248k` ≈ 16 GB en bf16. Bajado a 2, compensando con
  acumulación. Y la fórmula previa daba 16 prompts/paso en vez de los 128.

**Las dos puertas: la foto y la curva.** El 0.85 de cierre se había puesto como
condición de largada; es un error de lectura (el brief lo define como tripwire
**tras el step 30**), y un checkpoint que razona largo empieza por debajo por
definición.

| pieza | criterio |
|---|---|
| puerta de largada | aborta solo bajo 0.70; entre 0.70 y 0.85 lanza con aviso |
| tripwire de cierre | step 60: si media(últimos 20) ≤ media(primeros 20)+0.02 y < 0.85 → **DETIENE** |
| escalada | relanzar con 5120/6144 desde el último checkpoint (`--reanudar auto`) |

### 5.4 Tripwires (T4) y canarios

Tres avisan, dos detienen. **Solo rank 0 los evalúa**: con los 8 ranks escribiendo
el mismo JSONL, una racha de 30 steps se habría disparado a los 4 reales.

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

**Canarios de generación abierta** (`canarios.sh`). El pool es 69,8 % elegir-letra,
y `v7` ya enseñó lo que eso hace: **DisTEMIST 0.492 → 0.156 (−68 %)** mientras el
accuracy en EUNACOM apenas caía 1,1 puntos. **El accuracy no detecta ese daño.** El
run se parte en segmentos —0→100, puerta, 100→200, puerta, 200→400— y entre medias
corren DisTEMIST y NUBes contra un baseline del checkpoint de partida; si la caída
relativa supera el 25 %, el run se detiene. Limitación honesta: los canarios
**detectan, no previenen**.

### 5.5 El init de Run 1: `control`, y por qué eso cambia la lectura

El brief pedía «SFT-parcial top-25 %, formato domesticado, calibración casi
intacta». **Ese checkpoint no existe**: ningún candidato tiene las dos propiedades
a la vez.

| checkpoint | español | terminación | think p50 | acc | NLL |
|---|---:|---:|---:|---:|---:|
| base | 0.0 % | 0.771 | 1 732 | 0.8771 | **0.693** |
| **`control`** (top25 on-policy) | 0.0 % | 0.768 | 1 803 | 0.8796 | 1.735 |
| `v7_top25` | **100 %** | **0.922** | 1 347 | 0.8625 | 2.775 |
| `v9_top25` (destilado) | 99.8 % | 0.948 | 797 | 0.8609 | 3.196 |
| `d03` (merge WiSE-FT) | 99.8 % | 0.959 | 857 | 0.8682 | 3.172 |

**Decisión tomada: se mantiene `control`, con la lectura ajustada.** Queda por
escrito para que los resultados se lean desde la premisa correcta:

- **Este run no es un cold-start.** Es GRPO sobre un init con la patología
  conductual entera (0 % español, terminación 0.768, think p50 1 803), más cercano
  a «GRPO sobre el base» que al patrón Kimi k1.5/K2.
- El criterio `think p50 ≤ 1000` **parte de 1 803**, no de ~850.
- **El idioma es el grueso del trabajo conductual**: de 0 % a ≥99 %.
- Se parte con 1,04 puntos de NLL de desventaja frente al base **sin comprar
  ventaja conductual a cambio**; si el run no llega a NLL ≤ 1.0, esa desventaja
  inicial es parte de la explicación y no debe atribuirse entera al RL.

Los dos runs planificados:

| | Run 1 | Run 2 |
|---|---|---|
| checkpoint | `/data/higia_train/vllm/control` | `/data/higia_train/vllm/v9_top25` |
| qué es | SFT parcial top-25 %, el menos dañado | «destilado» del 27B |
| `prefill` | **sí, obligatorio** | no |
| pregunta | ¿el RL arregla la conducta sin romper la calibración? | ¿el RL repara una calibración ya destruida? |

---

## 6. Estado actual — dónde está exactamente el proyecto

### 6.1 Run 1 (`grpo_control_r1`): primeros 100 pasos completados ✅

Checkpoints en `/data/grpo/ckpts/grpo_control_r1/`: `checkpoint-25/50/75/100` +
`final`. Métricas en `metricas.jsonl` (101 filas). W&B: run `zzcxnm0s`.

**La curva de los 100 pasos** (medias por decena):

| pasos | recompensa | accuracy | español | cierre `</think>` | think medio | colapsados |
|---|---:|---:|---:|---:|---:|---:|
| 0–9 | 0.678 | 0.571 | 0.689 | 0.725 | 2 304 | 0.521 |
| 20–29 | 0.808 | 0.616 | 0.857 | 0.852 | 1 807 | 0.512 |
| 50–59 | 0.924 | 0.676 | 0.915 | 0.887 | 1 565 | 0.588 |
| 80–89 | 0.933 | 0.673 | 0.945 | 0.929 | 1 424 | 0.625 |
| 90–100 | 0.895 | 0.659 | 0.936 | 0.910 | 1 537 | 0.550 |

Desglose de la recompensa, primeras 10 filas → últimas 10:

```
idioma       +0.535 -> +0.920      formato      +0.686 -> +0.907
corrección   +0.555 -> +0.677      presupuesto  -0.384 -> -0.139
brier        -0.121 -> -0.201      ancla        -0.081 -> -0.118
total        +0.650 -> +0.919
```

**Va en la dirección correcta en lo conductual**: idioma, formato, cierre y
longitud mejoran de forma sostenida y la recompensa total sube. **Dos señales que
vigilar**: el Brier empeora (−0.121 → −0.201) y el ancla también (−0.081 → −0.118),
o sea que el modelo se está alejando de la distribución del base a la vez que
declara confianza peor calibrada — exactamente el eje donde el SFT ya hizo daño.
La abstención está en **0.000** en los 100 pasos (el componente nunca se dispara).

**Canarios: pasados.** El step 100 no degradó la generación abierta —al contrario:

| | baseline (init) | step 100 |
|---|---:|---:|
| DisTEMIST F1 | 0.4918 | **0.4925** |
| NUBes F1 | 0.4010 | **0.5745** |
| NUBes cierre `</think>` | 0.567 | **0.863** |

### 6.2 La continuación (`grpo_control_r1c`) falló hoy ❌

El segmento 100→400 desde `checkpoint-100` reventó el **11-sep 18:30** en los 8
ranks:

```
OSError: Can't load image processor for '/data/grpo/ckpts/grpo_control_r1/checkpoint-100'
... make sure ... is the correct path to a directory containing a preprocessor_config.json file
```

La causa es de empaquetado, no de entrenamiento: TRL guardó el checkpoint sin
`preprocessor_config.json`, y al recargarlo el `AutoProcessor` intenta resolver un
image processor y no lo encuentra. El `checkpoint-100` tiene pesos, config,
tokenizer y `trainer_state.json` — no falta nada del modelo. Se arregla copiando el
`preprocessor_config.json` del modelo de partida al checkpoint, o cargando con
`AutoTokenizer` en vez de `AutoProcessor`. El baseline de canarios para r1c ya está
tomado, así que reanudar no cuesta esa medición.

**Las GPUs están libres y no hay ningún proceso corriendo.**

### 6.3 Lo pendiente

**De la fase GRPO:**

- [ ] Arreglar la carga del checkpoint y **reanudar Run 1 de 100 a 400** pasos, con
      las puertas de canarios en 200.
- [ ] **Run 2** (`v9_top25`, `configs/v9.json`) — sin lanzar.
- [ ] **T5, la evaluación** (`eval_grpo.py`): AUROC, riesgo-cobertura, entropía
      semántica sobre la opción **canónica** (sobre la letra estaría midiendo el
      barajado) y matriz de consistencia contra el held-out. No cuesta GPU: sale de
      los JSONL ya escritos. `eval_out/grpo/` está **vacío**.
- [ ] Dynamic sampling de DAPO: el 43,8 % de grupos colapsados se procesa sin
      aportar gradiente. TRL 1.12 no lo trae.

**De la corrección de CareQA, sin propagar:**

- [ ] Mover CareQA a la categoría de HEAD-QA en la tabla de contaminación de
      `DATASETS.md` §6 y reescribir sus §2 y §5.
- [ ] Sustituir la vara de generalización por **PeruMedQA-2022** + la suite
      traducida, en el paper y en la presentación.
- [ ] El **criterio de éxito 6** del brief de GRPO se apoya en una premisa falsa.

**Del dataset de variantes:**

- [ ] Correr las seis condiciones completas con el harness arreglado sobre los
      checkpoints de GRPO.
- [ ] La contradicción del par **944/986** (Apgar y pronóstico neurológico): un
      modelo no puede acertar los dos.
- [ ] Decidir qué hacer con los ítems duplicados en cirugía/urología/ORL antes de
      reportar correlaciones entre ítems.
- [ ] Ruido menor anotado y no corregido: ~10 ítems con `especialidad` heredada
      equivocada, unidades erradas (calcemia en mEq/l), el ítem 697 con dos
      distractores copiados de una pregunta de cardiología.

**Del SFT:**

- [ ] Evaluar los 3 checkpoints del top25_3ep_native en las 6 condiciones.
- [ ] La comparabilidad con los runs anteriores del top25 **se rompió a propósito**
      (formato y `GRAD_ACCUM` cambiaron a la vez); la ablación estricta exigiría
      reentrenar el full con `RESPONSE_FORMAT=native` y `GRAD_ACCUM=30`.
- [ ] `MAX_SAMPLES` / `SMOKE_SAMPLES` **no tienen efecto** en el trainer: hay que
      arreglarlo antes de confiar en otro smoke.

---

## 7. Mapa de ficheros

```
~/eunacom_variantes/
├── README.md  DATASETS.md  FORMATO_Y_ENTRENAMIENTO.md
├── PRESUPUESTO_Y_MERGING.md  BITACORA.md  RESUMEN_PROYECTO.md (este)
├── data/          v3 canónico + los MCQ intermedios y traducidos
├── revision/      los 1228 veredictos y ARREGLOS_COUNTERFACTUAL.md
├── tools/         arnés local (harness generado, submuestra, resumen, canarios)
├── prompts/       prompts renderizados por conjunto y condición
├── eval_out/      resultados (eval_out/grpo/ aún vacío)
├── logs/
└── grpo/
    ├── README.md  CONSTRUCCION.md
    ├── build_grpo_pool.py      T1 · el pool
    ├── rewards_grpo.py         T2 · los 8 componentes
    ├── precompute_base_letters.py   el ancla
    ├── run_grpo.py             T3 + T4 · trainer y tripwires
    ├── launch_grpo.sh          pool → ancla → smoke → run → eval
    ├── canarios.sh             generación abierta, puertas en 100 y 200
    ├── eval_grpo.py/.sh        T5
    ├── translate_bench.py  split_medxpertqa.py  analiza_dificultad.py
    └── configs/*.json          control · control_cont · v9 · smokes · throughput

/data/grpo/
├── pool_v1.jsonl (15 913)  ·  pool_v1.heldout.jsonl  ·  catalogo.jsonl
├── base_letras.jsonl       ·  dificultad_control.jsonl
├── ckpts/grpo_control_r1/{checkpoint-25,50,75,100,final,metricas.jsonl}
├── canarios/{grpo_control_r1_baseline,grpo_control_r1_step100,...}
├── logs/  ·  venv/  ·  wandb/
```

Orden de ejecución del RL, donde **cada paso es una puerta al siguiente**:

```
1. pool       build_grpo_pool.py      → /data/grpo/pool_v1.jsonl
2. ancla      precompute_base_letters → /data/grpo/base_letras.jsonl
3. SMOKE      run_grpo.py --smoke     → fija el presupuesto de generación
4. run        torchrun 8 GPUs
5. evaluación eval_grpo.sh + eval_grpo.py
```

---

## 8. Las lecciones que el proyecto pagó

**El patrón que más costó: casi todos los fallos produjeron resultados plausibles
en vez de errores.**

- El cortacircuitos del generador construyó un pool con `counterfactual` 0/800 sin
  quejarse, porque el generador empezó a dar HTTP 400 a media tarde.
- Una lista blanca de claves de config dejó pasar `warmup_ratio`, que no existe en
  TRL 1.12; los 8 procesos murieron al arrancar.
- La semilla derivada de la **posición en la lista** en vez del ítem hizo que el
  pool acumulara 24 152 registros en vez de 16 000 — y, peor, permitía que **un
  hecho reservado para evaluación pasara a entrenamiento** al reconstruirlo.
- `/` al 99 % dejó a vLLM sin escribir: cada shard producía un `.jsonl` vacío, el
  `cat` concatenaba sin error, la cola imprimía su marcador `FIN_*` y el waiter lo
  daba por terminado. **Tres colas enteras se perdieron sin un solo error visible**,
  y una llegó a reportar «TERMINADO» con cero resultados.
- La recompensa de consistencia estaba escrita, era correcta, y **nunca se
  ejecutaba**.
- El `0/6 693` de CareQA: se verificó el subconjunto equivocado y el número salió
  limpio.

Ninguno era sutil. Todos se vieron tarde porque **algo siguió adelante cuando
debía haberse detenido**. Por eso cada uno terminó convertido en un abort
explícito, y por eso el pipeline prefiere negarse a producir un artefacto antes que
producir uno que parezca correcto. Y por eso **un marcador de fin no prueba que se
haya producido nada**: las colas cuentan líneas.

Las otras cinco, cortas:

1. **Un presupuesto corto no produce trazas cortas, produce trazas rotas.**
2. **El idioma se decide en los primeros tokens**: un prefill gana a una
   instrucción 200/200 contra 14/128.
3. **El accuracy no detecta el daño en generación abierta** (v7: −1,1 pts en
   EUNACOM, −68 % en DisTEMIST).
4. **La calibración es donde el SFT hace el daño real**, y es 3× mayor que el que
   medía el accuracy.
5. **Es la curva la que decide, no la foto**: un umbral tomado en el step 0 mide el
   punto de partida, no la trayectoria.
