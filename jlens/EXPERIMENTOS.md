# EXPERIMENTOS.md — registro paso a paso del trabajo de J-lens

Todo lo que se hizo entre el 2026-08-17 y el 2026-08-19 sobre `Qwen3.5-9B` y sus checkpoints
fineteados, en orden. Cada experimento lleva **pregunta · método · resultado · veredicto**, y los
veredictos negativos están al mismo nivel que los positivos porque fueron la mitad de lo aprendido.

El `README.md` de este directorio es la versión operativa (comandos, rutas, gotchas). Este fichero
es el cuaderno.

Contexto: el J-lens es de Anthropic (paper *Verbalizable Representations Form a Global Workspace in
Language Models*, 2026-07-06). Transporta una activación de la capa `l` a la base de la capa final
con el Jacobiano medio del modelo y la decodifica con su propio unembedding:

```
J_l = E_corpus[ ∂h_final / ∂h_l ]        # una matriz [4096, 4096] por capa
lens_l(h) = unembed( J_l @ h )
```

A diferencia del logit lens, suma sobre **posiciones futuras**: lee qué está dispuesto a decir más
adelante, no qué predeciría ahora.

---

## FASE 0 · Viabilidad (17 ago)

`phase0_smoke.py`, `bench_fitting.py`

### 0.1 · Tres riesgos que podían matar el proyecto

Qwen3.5-9B no es un decoder denso: 32 capas, de las que **24 son atención lineal** (Gated DeltaNet)
y 8 atención plena, envuelto en una clase multimodal. El estimador necesita un forward con
`retain_graph` y 256 backwards sucesivos contra él.

| id | riesgo | resultado |
|---|---|---|
| E1 | el layout multimodal no se detecta / el forward de solo texto falla (mrope) | `AutoModelForCausalLM` devuelve `Qwen3_5ForCausalLM`, variante de solo texto, 427 tensores, sin torre visual. `from_hf` detecta el layout estándar. **Sin adaptador.** |
| E2 | el gradiente no atraviesa las 24 capas GDN | `‖g‖ = 2.52e+03`, finito y no nulo, cruzando las 32 capas |
| E3 | el kernel de GDN libera su estado y `retain_graph` no sobrevive N backwards | repetir el pass 0 tras N backwards da `max|dif| = 0.000e+00` **exacto** |

Causa de fondo de E2/E3: en este venv no están `causal_conv1d` ni `fla`, así que transformers usa
la implementación de GDN en **PyTorch puro** — autograd limpio, sin kernels fusionados. Es el atajo
que no existía en MLX y que obligó al port de Apple Silicon a escribir un backward en Metal.

> **Regla operativa**: no instalar `fla` en el venv que fitea lentes sin re-verificar E3.

### 0.2 · Sanity check estructural

`diag_media` de `J_l` tiende a la identidad al acercarse a la capa objetivo, como debe pasar en un
residual stream: 0.29 (L00) → 0.18 (L06) → 0.99 (L24) → 1.04 (L26–27) → 1.00 (L30).

### 0.3 · El 4× de lentitud, y una hipótesis mía descartada

El primer fiteo real tardó 850–1200 s/prompt cuando el microbenchmark predecía 260.

**Hipótesis 1 (mía, falsa)**: con 31 capas fuente, las ~7.900 transferencias GPU→CPU por prompt
dominan. `bench_fitting.py` la descartó: en una GPU ociosa, 31 capas cuestan 0.82 s/pass y 4 capas
0.77 s. El número de capas casi no influye. Agrupar transferencias (variante B) resultó *más lento*.

**Causa real**: contención de hilos OpenMP. PyTorch abre `num_threads = nproc` (255) **por proceso**,
así que 8 fiteos concurrentes son ~2.000 hilos sobre 255 cores. Load average del host >700, GPUs al
0% sin throttling.

| configuración | 1 proceso | 8 concurrentes | 8 con `OMP_NUM_THREADS=1` |
|---|---|---|---|
| upstream sin modificar | 0.82 s/pass | **1.7–3.6** | **0.65** |
| acumulación en GPU (variante propia) | 0.66 | 0.66–0.97 | 0.65 |

Con la variable, el upstream iguala a la variante optimizada (1.00×) y el tiempo se vuelve uniforme
en las 8 GPUs. **Es una variable de entorno, no un parche a `jlens`.**

### 0.4 · Costo y punto de operación

`dim_batch=16` es el óptimo: con 32 la memoria llega a 80.1 GB (borde del A100) y el throughput por
dimensión no mejora. 0.65 s/pass × 256 passes → **2.8 min/prompt**, 49–51 GB de pico, **39 min por
lente** con 100 prompts en 8 GPUs. Lente de 31 capas en fp16: ~1.0 GB.

Hallazgo operativo: `checkpoint_every=1` (el default) escribiría 215 GB de I/O por GPU en 100
prompts. Subido a 10.

---

## FASE 1 · Lentes del modelo base (17–18 ago)

`make_fit_corpus.py`, `fit_lens.py`, `run_fit_lens.sh`, `run_queue_lenses.sh`, `merge_lens.py`

### 1.1 · Corpus de fiteo

El estimador promedia sobre **texto corrido**, no plantillas de chat (upstream usa WikiText-103; las
primeras 16 posiciones se descartan justamente para no medir artefactos de plantilla). Seis corpus
de 100 pasajes de 128 tokens (111 posiciones válidas cada uno):

| corpus | contenido | rol |
|---|---|---|
| `es_med` | prosa médica en español del corpus v4, estratificada por `Archivo_fuente` | la de trabajo |
| `en_wiki` | WikiText-103 validación | el corpus de todas las lentes publicadas |
| `es_wiki` | Wikipedia en español | cierra el 2×2 |
| `en_med` | contextos de PubMedQA | cierra el 2×2 |
| `chatml_mcq` | 100 prompts MCQ ya formateados | control de plantilla |
| `chatml_mcq_256` | los mismos, `max_seq_len=256` | control de ventana |

`make_fit_corpus.py` es determinista: los primeros 100 pasajes de un run con `--n 300` son idénticos
a los de `--n 100` con la misma semilla, así que **ampliar no solapa**.

### 1.2 · Desarrollo de la métrica — dos artefactos corregidos

**Artefacto 1: el rango crudo mide frecuencia, no conocimiento.** La medida obvia (rango del token
esperado bajo cada lente) daba un empate 45/100 vs 40/100. Está confundida: `ri` (riñón), `pen`
(penicilina), `ins` (insulina), `p` (páncreas) son subpalabras frecuentísimas, así que en capas
tempranas el logit lens las rankea alto por prior unigrama sin leer contenido.

**Solución**: métrica **discriminativa**. Entre las N respuestas candidatas de todas las sondas,
¿gana la correcta? Una lente que solo tenga el prior de frecuencia acierta 1/N. Se añade **MRR**,
que distingue "casi acierta" de "no tiene idea".

**Artefacto 2: resolución.** Con 10 sondas la granularidad es ±10 puntos, y eso escondió el mejor
resultado del método (ver 1.3).

`check_sondas.py` aplica dos filtros: descarta sondas que **colisionan en el primer token** de la
respuesta (comparación ambigua) y las que **el modelo no sabe** (medirían un hueco de conocimiento).
Progresión del set: **59 → 102 → 124 validadas** (150 candidatas), azar **0.8%**.

### 1.3 · El J-lens contra el logit lens

Base, lente `es_med`, 100 sondas (azar acc 1.0%, MRR 0.052):

| capa | acc J-lens | acc logit | MRR J-lens | MRR logit |
|---|---|---|---|---|
| L08 | **13.6%** | 3.4% | 0.210 | 0.095 |
| L12 | **18.6%** | 3.4% | 0.259 | 0.105 |
| L16 | **20.3%** | 1.7% | 0.268 | 0.107 |
| L18 | **22.0%** | 5.1% | 0.303 | 0.132 |
| L20 | 32.2% | 25.4% | 0.407 | 0.360 |
| L24 | 64.4% | 55.9% | 0.708 | 0.644 |
| L28 | 84.7% | 78.0% | 0.910 | 0.841 |
| L30 | 98.3% | 98.3% | 0.992 | 0.989 |

**El J-lens iguala o supera al logit lens en todas las capas, y donde más gana es L08–L18.** Ahí el
logit lens está en el azar y el J-lens no. Es el territorio del método.

> **Corrección posterior (§7.2c).** El «4 a 12×» que se citó en su momento es la ratio de
> **accuracy**, que es una métrica de umbral y exagera. Sobre **MRR** la ventaja es de ~2.2–2.5×, y
> se confirma en ~2× al puntuar palabra completa. La cifra defendible es **el doble**, no un orden de
> magnitud.

### 1.4 · ¿Cuántos prompts? 100 — comprobado ampliando a 300

`convergence_check.py` mide sin fitear nada extra: mergeando shards pares vs impares se obtienen dos
estimaciones independientes de la mitad de los prompts.

| capa | coseno mitad-vs-mitad (n=100) | coseno (n=300) | MRR n=100 | MRR n=300 |
|---|---|---|---|---|
| L00 | 0.897 | 0.951 | 0.088 | 0.088 |
| L08 | 0.968 | 0.984 | 0.200 | 0.210 |
| L16 | 0.991 | 0.996 | 0.268 | 0.268 |
| L24 | 0.998 | 0.9992 | 0.709 | 0.708 |
| L28 | 0.9997 | 0.9998 | 0.910 | 0.910 |

Las matrices convergieron exactamente como predecía `err(n) ≈ 0.841/√n` (error medio 8.4% → 5.8%,
el `1/√3` esperado) pero **la lectura quedó invariante** (≤0.005 en todas las capas).

> **Conclusión**: 100 prompts bastan. El cuello de botella era el set de sondas, no el cómputo.
> Ampliar es incremental: `merge()` es la media ponderada por `n_prompts`, así que basta fitear los
> nuevos como shards con otro nombre (`SHARD_SUFFIX`) en el mismo directorio.

`||J||/sqrt(d)` sobre 300 prompts: mediana 9.4, p95 17.3, máx 59.5, media/mediana 1.13. Los 5 mayores
aportan 6.3% de la suma frente a su 1.7% "justo" → **no hace falta recortar outliers**.

### 1.5 · El 2×2 idioma × dominio

`compare_lenses.py`. Coseno entre lentes del **mismo** modelo:

| variable aislada | coseno medio | L16 | L24 | L28 |
|---|---|---|---|---|
| **idioma** · es_wiki vs en_wiki | 0.744 | 0.778 | 0.882 | 0.924 |
| **idioma** · es_med vs en_med | 0.676 | 0.708 | 0.858 | 0.911 |
| **dominio** · es_med vs es_wiki | 0.825 | 0.848 | 0.969 | 0.988 |
| **dominio** · en_med vs en_wiki | 0.747 | 0.778 | 0.951 | 0.979 |

En las capas que importan la lente es **casi invariante al dominio** (0.97–0.99) y sensible al
**idioma** (0.88–0.92).

Pero la **lectura** no sigue a las matrices. MRR sobre las sondas médicas en español:

| capa | es_med | en_med | es_wiki | en_wiki |
|---|---|---|---|---|
| L08 | 0.175 | **0.256** | 0.166 | 0.124 |
| L16 | 0.223 | **0.255** | 0.187 | 0.161 |
| L24 | **0.702** | 0.660 | 0.650 | 0.587 |
| L28 | **0.921** | 0.885 | 0.899 | 0.863 |

En L08–L20 mandan las dos lentes **médicas** — la inglesa gana pese al idioma equivocado — y en L28
se invierte y mandan las dos **españolas**. Las matrices difieren más por idioma; lo que hace *buena*
la lectura en capas medias es el dominio.

> **Consecuencia práctica**: `en_wiki` es el peor de los cuatro en todas las capas y en L24 queda
> **por debajo del logit lens** (0.568 vs 0.644). Una lente fuera de corpus es peor que no usar
> lente, así que las lentes pre-fiteadas del Hub no son un atajo válido aquí.

### 1.6 · Plantilla de chat

`chatml_mcq` vs `es_med`: coseno 0.814 de media, ≥0.976 en capas útiles. **La plantilla importa
mucho menos que el corpus**, y en la lectura no se detecta efecto (chatml va igual o marginalmente
mejor con un tercio de los prompts).

---

## FASE 2 · Qué le hace el fine-tuning al transporte (18 ago)

`weight_diff.py`, `compare_ci.py`, `cruce_vs_limite.py`

Cinco arms, todos con corpus `es_med`: BASE, `top10`, `top25`, `top50`, `v4_1ep` (completo),
`v4_3ep` (completo, 3 épocas).

### 2.1 · Límites de congelamiento, medidos en los pesos

`weight_diff.py` lee los safetensors capa por capa. Las capas congeladas de atención **plena** dan
exactamente 0; las de atención lineal congeladas dan ~1e-4 (redondeo bf16 del guardado), 200× menor
que el cambio real (~0.02–0.03), así que el límite es inequívoco:

| arm | capas entrenadas | límite | ΔW medio por capa entrenada |
|---|---|---|---|
| top10 | 3 | **L29** | 0.0299 |
| top25 | 8 | **L24** | 0.0245 |
| top50 | 16 | **L16** | 0.0224 |
| completo | 32 | — | 0.0218 |

**El cambio de peso por capa escala inversamente con cuántas capas entrenas**: quien entrena 3 mueve
cada una un 37% más que el completo.

### 2.2 · Barras de error: el estadístico, no la magnitud del ruido

Primero usé un "suelo de ruido" heurístico (≈√2 × el error de una lente, de mitad-vs-mitad).
**Era el estimador equivocado por un factor de 10–25×**: ese número mide la *magnitud* del ruido de
muestreo, mientras la incertidumbre del *estadístico* `err` es mucho menor porque es una norma sobre
16.7 M entradas donde los errores se promedian.

`compare_ci.py` lo estima como corresponde, por **jackknife pareado sobre shards**: la réplica *i*
deja fuera el shard *i* de las tres lentes a la vez, así que el ruido del BASE —común a las dos
comparaciones— se cancela en buena parte.

| capa | SE jackknife de `err` | heurística anterior |
|---|---|---|
| L00 | 0.018 | 0.46 |
| L16 | 0.004 | 0.092 |
| L24 | 0.001 | 0.037 |
| L30 | 0.0003 | 0.008 |

### 2.3 · El J-lens localiza el SFT parcial

`top25` vs completo es una **ablación estricta**: mismo LR (1e-5), corpus, épocas y seq; solo cambia
el congelamiento (el confound de LR que advertía la documentación original no se materializó).
Diferencia `full − top25` con jackknife pareado, a n=300:

| capa | dif | dif/SE | veredicto |
|---|---|---|---|
| L00 | +0.322 | **40.4** | completo cambia más |
| L08 | +0.168 | **31.5** | completo cambia más |
| L16 | +0.071 | **18.0** | completo cambia más |
| L20 | +0.003 | 1.9 | indistinguible ← **cruce** |
| L22 | −0.014 | **−12.4** | top25 cambia más |
| L24 | −0.015 | **−17.0** | top25 cambia más |
| L26 | −0.005 | **−6.2** | top25 cambia más |
| L28 | +0.003 | 5.2 | completo cambia más |
| L30 | +0.008 | **22.8** | completo cambia más |

Confirmado a n=100 y n=300 (signos idénticos, magnitudes mayores con más datos). **`top25` no cambia
más "por encima del límite" sino en una banda L22–L26**; de L28 arriba vuelve a ganar el completo.

**El cambio se acumula hacia abajo**, no hacia donde se entrenó. Cuidado con la predicción ingenua:
como `J_l = E[∏_{k>l} ∂h_k/∂h_{k-1}]`, la Jacobiana de una capa baja acumula la perturbación de
*todos* los bloques de arriba, mientras `J_30` involucra uno solo.

### 2.4 · La prueba fuerte: ¿el cruce sigue al límite?

Predicción hecha **antes** de mirar los datos: si el cruce es una lectura de dónde se entrenó, debe
moverse con el límite.

| arm | límite | cruce medido | desfase |
|---|---|---|---|
| top10 | L29 | **25.8** | +3.2 capas |
| top25 | L24 | **20.1** | +3.9 capas |
| top50 | L16 | **sin cruce** | — |

**Dos de tres.** Los que cruzan lo hacen en el orden correcto y con desfase consistente. Y la
excepción tiene explicación medida: `top50` solo concentra un **2.5%** más de ΔW por capa que el
completo (0.0224 vs 0.0218), insuficiente para vencer al desplazamiento de activaciones. **El cruce
aparece justo cuando la concentración basta.**

### 2.5 · Mismas activaciones, distinto significado

Desplazamiento de activaciones `||h_arm − h_BASE||/||h_BASE||` (medio sobre 8 casos, última
posición):

| capa | top10 | top25 | top50 | completo |
|---|---|---|---|---|
| L12 | 0.0000 | 0.0000 | 0.0000 | 0.2843 |
| L16 | 0.0000 | 0.0000 | **0.1910** | 0.3692 |
| L22 | 0.0000 | 0.0000 | 0.4196 | 0.4681 |
| L24 | 0.0000 | **0.1699** | 0.4082 | 0.4490 |
| L30 | **0.4398** | 0.5270 | 0.3789 | 0.4429 |

Confirma los límites **al dígito**: cero exacto, no aproximadamente cero. Y da el resultado
conceptual más nítido del proyecto:

> Por debajo de su límite, `top25` tiene **exactamente el mismo estado interno** que el base. Y sin
> embargo su **transporte** ahí cambió por 20–40 veces el ruido. Las mismas representaciones ahora
> *implican otra cosa* para la salida. Ni comparar activaciones (da cero por construcción) ni el
> logit lens (lee el mismo vector) pueden ver eso.
>
> Reformulado para la ablación: congelar el 75% inferior **preserva las representaciones de forma
> exacta, pero no preserva lo que esas representaciones implican**. Es una distinción que la
> accuracy no puede hacer.

### 2.6 · El mecanismo de dos fuentes — y la anomalía de L30

En L30 el completo cambia más pese a que ambos entrenaron la capa 31. La hipótesis obvia (el
completo la movió más) queda **refutada**: `top25` movió la capa 31 un **30% más** (0.0233 vs 0.0180)
y aun así su transporte cambió menos.

Explicación propuesta: el cambio de `J_l` tiene **dos fuentes** — los **pesos** de los bloques por
encima de `l`, y el desplazamiento de las **activaciones** donde se evalúa la esperanza. Para `l`
alto quedan pocos bloques encima, así que domina la segunda, y es mayor en el completo donde toda la
representación aguas arriba se movió.

**Verificación parcial.** La predicción ordinal se confirma en L28: +0.0048 (top50) > +0.0023
(top25) > −0.0246 (top10), z de 12.9 / 2.4 / −29.7. En L30 no se cumple. Y **el cierre cuantitativo
falló**: ajustar `err` a partir de las dos fuentes da R² negativo en forma aditiva y 0.12 en log-log
(n=32). Domina la **profundidad** —cuántos bloques se componen— que una media de ΔW no captura.
Queda como mecanismo direccional, no como modelo.

### 2.7 · Dosis-respuesta en la lectura — refutada

MRR del J-lens, cada arm con su lente:

| capa | BASE | top10 | top25 | top50 | completo |
|---|---|---|---|---|---|
| L08 | 0.175 | 0.230 | 0.213 | 0.203 | 0.176 |
| L16 | 0.223 | 0.261 | 0.266 | 0.275 | 0.242 |
| L24 | 0.702 | 0.695 | 0.718 | 0.728 | 0.726 |
| L28 | 0.921 | 0.921 | 0.926 | 0.932 | 0.938 |

**La curva es plana.** Diferencias de 0.01–0.05 MRR = uno a cinco ítems de 100. Y es un negativo con
contenido: el transporte cambió enormemente (`err` 0.28–0.48, z hasta 40) y **su calidad como lectura
de conceptos no cambió**. «El transporte cambió» no implica «la representación se degradó».

---

## FASE 3 · El experimento estrella y sus controles (18–19 ago)

`mcq_silencioso.py`, `mcq_analiza.py`, `cloze_silencioso.py`

Pregunta: **¿considera el modelo en silencio la alternativa correcta antes de verbalizar una
incorrecta?** Sobre 1129 ítems del EUNACOM (excluidos los 100 usados para fitear la lente de
chatml). El modelo acierta 988, falla 141.

### 3.1 · Modo letra — negativo

Se lee el J-lens en la posición de elicitación (`\n\nRespuesta: (`) y se puntúan las letras `a`–`e`.
Recuperación sobre los 141 fallos: **17.0% a 24.1%** según la capa. **Tasa base** (responder siempre
la letra más frecuente): **29.1%**. Nunca la supera.

Además L08–L18 da exactamente el mismo valor en cuatro capas — el readout elige siempre la misma
letra.

### 3.2 · El detector — funciona, pero no es del método

Marcando los ítems donde la lente discrepa de la respuesta del modelo, P(error) sube de 12.5% a
30.4%: lift 2.4×, capturando 41% de los fallos al marcar 17% de los ítems. Parecía el resultado útil
de la sección — hasta correr el control:

| capa | lift J-lens | lift logit lens |
|---|---|---|
| L20 | 1.52× | **1.99×** |
| L24 | 1.97× | **2.39×** |
| L26 | 2.28× | 2.21× |
| L30 | 2.43× | 2.38× |

**El logit lens iguala o supera al J-lens en todas las capas.** Es un hallazgo sobre desacuerdo entre
representación interna y salida, no sobre este método.

### 3.3 · Dos controles del negativo

**Ventana de fiteo.** La lente era de 128 tokens y los prompts MCQ tienen mediana 168, leyéndose en
la última posición — fuera de distribución. Se fiteó `chatml_mcq_256` (`MAX_SEQ_LEN=256 DIM_BATCH=8`;
con `dim_batch=16` da OOM, a 256 tokens la memoria pasa de 49 a 98 GB). **Da lo mismo.**

**Diseño de la sonda.** Las letras son fichas sin contenido, y el J-lens gana leyendo conceptos. Se
repitió leyendo el primer token del **texto** de cada alternativa, descartando ítems donde dos
comparten prefijo (quedan 370 de 1129, porque en medicina las alternativas se parecen mucho).
**Salió peor**: accuracy 17–33% contra base 29.5%, lift del detector 0.79–1.07×.

**Veredicto**: el negativo se sostiene bajo dos diseños de sonda y dos ventanas de fiteo.

### 3.4 · Para leer la letra, el logit lens es mejor

73.6% vs 60.6% en L20. Coherente con lo que es cada herramienta: leer el token siguiente es para lo
que sirve el logit lens; el J-lens lee disposiciones hacia salida *futura*.

### 3.5 · Qué sí lee — el pipeline de abstracción

`mcq_ejemplos.py`, `mcq_silencios.py`. Casos elegidos por reglas fijadas **antes** de mirar
lecturas: cuatro por grupo (acierta con confianza ≥0.9, ≤0.5, falla con ≥0.7, ≤0.4, y elicit que
discrepa del parser).

En la posición de elicitación, idéntico en los 20 casos:

| capa | top-1..7 del J-lens |
|---|---|
| L08 | `s · ni · a · ing · ians · ioc` — igual en los 20 casos |
| L16 | `** · ✅ · A · Correct · Option` — el formato |
| L24 | `option · opción · choice · 选项 · 的答案` — el concepto de elegir, multilingüe |
| L30 | `c · C · b · a · e` — la letra |

**Lo linealmente legible ahí es el acto de responder, no la medicina.** Eso explica el 17.2%
idéntico en cuatro capas: no era fallo de medición, es que no hay nada específico del ítem.

### 3.6 · Palabras silenciosas dentro del enunciado

Recorriendo todas las posiciones y marcando las celdas cuya lectura es una palabra que **no aparece
antes** en el prompt ni es la ficha siguiente (ni copia ni predicción local):

**EU_0059** (diabético 58a, amaurosis izquierda súbita indolora): en la posición donde arranca el
turno del asistente, subiendo por capas — `diabetes` (L12) → `инфар` (L20, ruso) → `脑梗` (L24,
chino: infarto cerebral) → `emb` (L28) → `ret` (L30). Un **diferencial vascular en tres idiomas**,
clínicamente el correcto, antes de escribir una palabra.

**EU_0003** (neurinoma del acústico): `tumors` (L24) → `neur` (L28–30) y `pérdida`. El modelo
escribirá «acoustic neuroma» y «hearing loss» decenas de fichas más tarde.

**EU_0036** (rinitis alérgica estacional; la correcta es la única opción *diagnóstica*): los **dos
marcos compitiendo** — `tratamiento`×32 contra `diagnóstico`+`diagnosis`×16. Gana el terapéutico,
que es exactamente su error. Y `allerg`×18, la clave del caso.

Diferencia cualitativa con el control: el J-lens devuelve conceptos enteros en el idioma del prompt;
el logit lens devuelve fragmentos subléxicos en inglés (`aceous`, `iform`, `oster`, `opsis`).

### 3.7 · Base vs top25 vs completo en los mismos casos

`compara_lecturas.py`. Conteo de celdas silenciosas:

**EU_0036**: el marco terapéutico crece **monótonamente** con el SFT — `tratamiento` 27 → 40 → 48 —
y el diagnóstico se encoge (11 → 7 → 8). El fine-tuning médico empujó al modelo en la dirección
equivocada para ese ítem.

**EU_0059**: `neurop` pasa de no figurar en el base a **34 celdas** en el completo. El SFT reforzó la
asociación diabetes→neuropatía, plausible y aquí equivocada. Aparece `vascular`, que el base no tenía.

**El cambio más consistente**: el vocabulario silencioso **migra del inglés al español**
(`symptoms`/`treatment`/`diagnosis` → `tratamiento`/`síntomas`/`pruebas`/`paciente`). Encaja con que
la lente es sensible sobre todo al idioma.

Caveat: un prompt por caso, sin barras de error.

### 3.8 · Cloze — el control invalidó la sonda

Se quitan **todas** las alternativas y se deja el caso terminado en su frase de arranque, así el
modelo continúa en vez de elegir.

**El control**: la salida real del modelo saca **28.6%** contra una base de **29.2%** — al azar —
mientras el mismo modelo saca 89.6% en MCQ. Puntuar por el primer token del texto de la alternativa
**no funciona tras un enunciado cloze**. Sin este control se habría reportado un segundo falso
negativo.

Restringiendo a los **105 ítems donde la métrica es válida** (la salida rankea primera la correcta;
base 34.3%):

| capa | acc J-lens | acc logit |
|---|---|---|
| L16 | 37.1% | 34.3% |
| L24 | **41.0%** | 29.5% |
| L26 | **48.6%** | 39.0% |
| L28 | **66.7%** | 44.8% |
| L30 | 83.8% | 75.2% |

**En formato cloze la lente sí lee**, y supera al logit lens — lo que el MCQ nunca consiguió. De esos
105, el modelo falla el MCQ en **10**; ahí el J-lens acierta 5/10 en L24, 7/10 en L28, 9/10 en L30.
**No concluyente**: n=10, y el subconjunto está seleccionado por la salida, lo que hace las capas
altas buenas por construcción.

Cuello de botella: el **techo de la métrica** (105 de 367 ítems la admiten, 10 son fallos). Para tener
potencia hay que **escribir** ítems cloze con respuesta de sustantivo distintivo, no derivarlos de
alternativas de examen que a menudo son acciones («Solicitar…», «Iniciar…»).

---

## FASE 4 · Estructura espectral del transporte (19 ago)

SVD de `J_l` en las 31 capas de la lente `es_med` del base. Participation ratio (rango efectivo) y
E90 (dimensiones para el 90% de la energía):

| capa | tipo | rango efectivo | E90 |
|---|---|---|---|
| L00 | linear | **9.0** | 63 |
| L04 | linear | 30.0 | 105 |
| L08 | linear | **32.8** | 309 |
| L12 | linear | 86.4 | 607 |
| L16 | linear | **132.6** | 994 |
| L20 | linear | 735.2 | 1955 |
| L24 | linear | 1688.2 | 2462 |
| L29 | linear | **2451.3** | 3051 |

**El rango efectivo crece dos órdenes de magnitud con la profundidad.** En capas bajas los 4096
canales del residual se transportan por un cuello de **unas pocas decenas de dimensiones**, y eso
coincide con las capas donde el J-lens gana 4–12× al logit lens (PR 33 en L08, 133 en L16). Es
consistente con la afirmación del paper de que el espacio verbalizable contiene «unas pocas docenas
de conceptos», con la matización de que el cuello está **abajo**, no repartido.

**No hay diferencia entre atención lineal y plena**: PR medio 702 vs 612, y la comparación está
confundida con la profundidad porque las capas plenas están en 3, 7, 11, …, 31. Mi hipótesis de que
GDN transportaría distinto queda **sin apoyo**.

---

## FASE 5 · Los cinco experimentos mecanicistas (19 ago)

`causal_steering.py`, `jspace_ablacion.py`, `emergencia.py`, `cloze_clinico.py`

### 5.1 · Validación causal del transporte — POSITIVO

El primer experimento causal del proyecto; todo lo anterior era observacional. La lente **entrega la
dirección de intervención gratis**: el logit del token `t` bajo la lente es
`W_U[t]·(J_l h) = (J_lᵀ W_U[t])·h`, así que `v_t = J_lᵀ W_U[t]` es la dirección en la capa `l` que más
sube el logit final de `t` **según la lente**, y para `Δh = α·v_t/‖v_t‖` predice un cambio de
exactamente `α·‖v_t‖`. Se inyecta con un hook y se mide el cambio real.

| dirección | r(predicho, real) | pendiente | efecto real medio |
|---|---|---|---|
| **J-lens** `J_lᵀ W_U[t]` | 0.667 | 0.083 | **1.437** |
| logit lens `W_U[t]` | 0.805 | 0.271 | 0.675 |
| aleatoria de la misma norma | 0.277 | 0.229 | 0.104 |

Tres lecturas:

1. **La dirección funciona y el transporte aporta**: el efecto real del J-lens es **2.1× el del logit
   lens** y **14× el de una dirección aleatoria**.
2. **La relación es lineal**, como afirma el modelo lineal de la lente: el ratio real/predicho es
   0.084 y se mantiene constante entre α=2 y α=20 (0.082, 0.084, 0.085, 0.082).
3. **La lente sobreestima la magnitud ~12×.** Causa casi segura: la RMSNorm final no está en el
   modelo lineal y reescala el residual hacia abajo. Es un factor de calibración constante, no un
   fallo de dirección.

> Conclusión: el J-lens es **causalmente válido en dirección y lineal en magnitud**, con un factor de
> calibración de ~1/12 que habría que absorber si se quieren predicciones cuantitativas.

### 5.2 · ¿Existe J-space? — el subespacio es privilegiado, pero no hace lo que dice el paper

**Mitad estructural.** SVD de `J_l` en las 31 capas. El **rango efectivo** (participation ratio del
espectro) crece dos órdenes de magnitud con la profundidad:

| capa | L00 | L04 | L08 | L12 | L16 | L20 | L24 | L29 |
|---|---|---|---|---|---|---|---|---|
| rango efectivo | **9.0** | 30.0 | **32.8** | 86.4 | **132.6** | 735.2 | 1688 | **2451** |
| dims para 90% de energía | 63 | 105 | 309 | 607 | 994 | 1955 | 2462 | 3051 |

En capas bajas los 4096 canales del residual se transportan por un cuello de **unas pocas decenas de
dimensiones**, y son justamente las capas donde el J-lens gana 4–12× al logit lens (PR 33 en L08,
133 en L16). Encaja con las «pocas docenas de conceptos» del paper, con la matización de que el
cuello está **abajo**, no repartido.

**No hay diferencia entre atención lineal y plena**: PR medio 702 vs 612, y está confundido con la
profundidad porque las capas plenas caen en 3, 7, 11, …, 31. La hipótesis de que Gated DeltaNet
transportaría distinto queda **sin apoyo**.

**Mitad causal.** Se proyecta fuera de `h_16` la componente en las top-133 direcciones derechas de
`J_16` (3.2% de las dimensiones) y se mide qué se rompe, con un subespacio aleatorio de la misma
dimensión como control:

| condición | perplejidad | acc MCQ | acc sondas |
|---|---|---|---|
| sin ablación | 5.15 | 62.0% | 99.2% |
| **J-space** (k=133) | **7.82 · ×1.52** | 60.0% | 98.4% |
| aleatorio (k=133) | 5.23 · ×1.02 | 62.0% | 99.2% |

**El subespacio es privilegiado**: el control aleatorio no hace nada (×1.02) y el del transporte
multiplica la perplejidad por 1.5. Esas 133 direcciones cargan un peso causal desproporcionado.

**Pero el efecto va al revés de la afirmación del paper.** Anthropic predice que ablacionar el
J-space preserva la fluidez y rompe el razonamiento multi-paso. Aquí **daña la fluidez** (×1.52) y
apenas toca las tareas (−2.0 puntos en MCQ, −0.8 en sondas). Y encaja con el negativo del MCQ de la
fase 3: si ese canal es el de «lo que está a punto de decir», ablacionarlo estropea el *decir*, no
el *elegir*.

Caveats: una sola capa (L16) y una sola `k`; y la operacionalización es un **proxy** — el paper
define el J-space como el subespacio generado por las direcciones de los tokens verbalizables, no
como las direcciones singulares dominantes de `J`.

### 5.3 · Profundidad de emergencia por categoría — sin efecto detectable

Para cada sonda, la primera capa donde su concepto gana entre las 124 candidatas. Predicción:
farmacología (abundante en el corpus v4) debería emerger **antes** tras el SFT; anatomía (ya en el
base) no debería moverse.

| categoría | BASE | top10 | top25 | top50 | full |
|---|---|---|---|---|---|
| fisiología (n=17) | L18.5 ±2.1 | L18.1 ±2.2 | L18.7 ±1.9 | L19.1 ±1.8 | L20.7 ±1.7 |
| patología (n=23) | L19.6 ±1.7 | L17.6 ±1.8 | L19.3 ±1.7 | L19.3 ±1.7 | L17.2 ±1.9 |
| anatomía (n=25) | L22.0 ±1.8 | L19.4 ±2.2 | L20.2 ±2.1 | L22.0 ±1.8 | L22.7 ±1.7 |
| farmacología (n=27) | L23.6 ±1.1 | L23.8 ±1.2 | L23.5 ±1.2 | L23.3 ±1.2 | **L24.4 ±0.7** |
| **media global** | L21.1 | L20.2 | L20.8 | L21.2 | L21.2 |

**Predicción refutada**: la farmacología sale plana y en el SFT completo incluso *más tarde*.
**Ninguna diferencia respecto del base supera 2·SE.** Con errores estándar de 0.7 a 2.9 capas solo se
detectarían efectos de ~4 capas o más, así que lo correcto es decir **«sin efecto detectable con esta
potencia»**, no «no hay efecto».

Es la segunda vez que sale lo mismo por una vía independiente (la primera fue la dosis-respuesta en
MRR, §2.7): **el transporte cambia enormemente con el SFT y la lectura de conceptos queda
invariante** — antes en calidad, ahora en profundidad.

### 5.4 · Cruce de idioma — confundido, no reportable

Se comparaba `logit[token_ES]` contra `logit[token_EN]` de la misma respuesta, pero son tokens
distintos con frecuencias distintas: «páncreas» empieza por `p` (frecuentísimo) y «pancreas» por
`pan`. La profundidad media de cruce que salió (L1.1, con 84 de 124 sondas que «nunca cruzan») **no
es interpretable**. Necesita rediseño con control de frecuencia o comparación de logprobs de palabra
completa.

### 5.5 · Cloze clínico — la métrica arreglada, y un cierre deflacionario

Dos correcciones respecto del intento de la fase 3: los enunciados del EUNACOM **ya terminan** en una
frase de arranque, y las candidatas son los **141 diagnósticos del set** en vez de las 5 alternativas
del ítem (azar 0.7%).

**La frase de arranque lo decidía todo.** Medido sobre los 141 ítems, validez de la métrica —que la
salida real del modelo rankee primera la correcta:

| frase de arranque | validez |
|---|---|
| «…El diagnóstico más probable es:» | 3/141 = **2.1%** |
| **«…Diagnóstico:»** | 38/141 = **27.0%** |
| «…El cuadro corresponde a» | 1/141 = 0.7% |
| «…Se trata de» | 2/141 = 1.4% |

Tras «es:» el modelo emite un determinante, no el sustantivo. Con «Diagnóstico:» el experimento pasa
a ser medible, 13× sobre el azar.

Con la métrica arreglada, el J-lens **sí lee**: acc sube de 0.7% en L08 a 24.8% en L28–29. Sobre los
17 fallos del MCQ, recupera el diagnóstico en 11.8% (L24–26) y 23.5% (L29).

**Pero el desglose lo desinfla.** De los 17 fallos, solo **4** tienen métrica válida — y son
exactamente los 4 que el J-lens recupera. La «recuperación» *es* la validez de la métrica, no una
señal independiente. Y el J-lens y el logit lens aciertan **los mismos ítems, uno a uno**: 1/1 en
L22, 2/2 en L24, 3/3 en L28, 4/4 en L29.

Los cuatro casos son reales — `EU_0102` vértigo central, `EU_0883` candidiasis, `EU_0949` ictericia
fisiológica, `EU_1045` meningitis tuberculosa — y dicen algo del modelo: **preguntado en cloze
produce el diagnóstico correcto y en formato MCQ marca otra alternativa**. Pero es un **efecto de
formato visible en su propia salida**, no consideración silenciosa, y el método no aporta nada sobre
el control.

### 5.6 · La intervención causal al nivel del comportamiento — POSITIVO con matiz

`causal_steering.py` validó la lente midiendo el cambio en el **logit** del token objetivo. Eso
valida el mapa lineal, no el comportamiento. `steering_conductual.py` pregunta lo otro: inyectando
`α · J_lᵀ W_U[letra]` en la última posición de L20, **¿pasa el modelo a marcar esa alternativa?**

Sobre 40 ítems del EUNACOM que el modelo falla, con dos controles que hacen falsable el resultado:
un **señuelo** (dirección de otra alternativa incorrecta — debería llevar a *esa*, no a la correcta)
y una dirección **aleatoria** de la misma norma.

| dirección inyectada | α=10 | α=20 | α=40 | α=80 |
|---|---|---|---|---|
| **correcta** → pasa a la correcta | 5/40 | 8/40 | 11/40 | **31/40** |
| **correcta** → pasa al señuelo | 2/40 | 2/40 | 2/40 | **0/40** |
| **señuelo** → pasa a la correcta | 4/40 | 3/40 | 3/40 | **0/40** |
| **señuelo** → pasa al señuelo | 2/40 | 2/40 | 5/40 | **33/40** |
| aleatoria → pasa a la correcta | 4/40 | 3/40 | 4/40 | 4/40 |

**La especificidad es perfecta.** Empujando hacia la correcta el modelo va a la correcta y **nunca**
al señuelo (0/40); empujando al señuelo va al señuelo y **nunca** a la correcta (0/40). La dirección
aleatoria se queda clavada en 4/40 a todos los α — es el suelo de ruido. Y hay dosis-respuesta
monótona: 5 → 8 → 11 → 31.

> **La dirección que la lente asocia a un concepto controla qué alternativa marca el modelo.** No es
> un empujón inespecífico: la identidad de la dirección decide el resultado.

**El matiz, que es importante.** El daño colateral —empujar hacia una alternativa incorrecta ítems
que el modelo **acertaba**— revela que α=80 no es una corrección sino una anulación:

| α | arregla (de 40 fallos) | rompe (de 40 aciertos) |
|---|---|---|
| 10 | 5 · 12.5% | 5 · 12.5% |
| 20 | 8 · 20.0% | 5 · 12.5% |
| 40 | 11 · 27.5% | 7 · 17.5% |
| **80** | **31 · 77.5%** | **35 · 87.5%** |

A α=80 la palanca dicta la respuesta con independencia del contenido. Y aunque en α=20–40 la tasa
de arreglo supera la de rotura (27.5% vs 17.5%), sobre el conjunto completo eso es ruinoso: los
fallos son el 11.5% de los ítems, así que arreglar el 27.5% de ellos da +3.2 puntos mientras romper
el 17.5% del 88.5% restante da −15.5. **Solo parece favorable si ya sabes qué ítems están mal**, que
es justo lo que no sabes.

> Conclusión: **validación causal conseguida, aplicación práctica no.** La dirección del J-lens da
> control específico y dosis-dependiente sobre qué alternativa se marca, pero el control **no es
> selectivo para lo correcto** — es una palanca sobre la salida, no una corrección del razonamiento.
> Coherente con todo lo demás: la lente lee y mueve *lo que el modelo está a punto de decir*, no
> *cómo decide*.

---

## FASE 6 · El puente con el comportamiento (19 ago)

Hasta aquí la firma de localización era una medida **estructural** sin conexión con el rendimiento.
Los `eval/*.jsonl` de cada arm dan la pieza que faltaba: accuracy por ítem sobre los mismos 1229
ítems del EUNACOM.

### 6.1 · El cambio del transporte y la pérdida de accuracy van en el mismo orden

| arm | accuracy | Δ vs BASE | `err` medio del transporte |
|---|---|---|---|
| BASE | 87.1% | — | 0 |
| `top25` | 86.7% | **−0.4** | 0.279 |
| `top25-nohead` | 85.4% | −1.7 | (sin lente) |
| `full 1ep` | 80.5% | **−6.7** | 0.375 |
| `full 3ep` | 79.7% | **−7.5** | 0.478 |

Correlación r = −0.84, pendiente −16.4 puntos por unidad de `err`. **Pero son 4 puntos (p≈0.16) y
`err` está confundido con «cantidad de SFT»**, que trivialmente correlaciona con la pérdida. Por sí
sola esta tabla no establece que la medida estructural aporte nada.

### 6.2 · La descomposición por ítem sí está bien potenciada, y es más nítida

Separando los 1229 ítems según lo que hacía el base:

| arm | **olvida** (sabía → deja de saber) | **aprende** (no sabía → aprende) | neto |
|---|---|---|---|
| `top25` | **52/1071 = 4.9%** | 47/158 = 29.7% | −5 |
| `full 1ep` | **130/1071 = 12.1%** | 48/158 = 30.4% | −82 |
| `full 3ep` | 135/1071 = 12.6% | 43/158 = 27.2% | −92 |

Contraste `top25` vs `full 1ep`: **olvido z = −6.04** (p < 10⁻⁸), **aprendizaje z = −0.12**
(indistinguible).

> **Congelar el 75% inferior aprende exactamente lo mismo y olvida 2.5 veces menos.** Los 7 puntos de
> accuracy que separan a los dos arms son, íntegramente, olvido evitado. Ninguna capacidad de
> aprendizaje se sacrifica.

### 6.3 · Y el olvido sigue a las capas bajas, no a las entrenadas

| arm | olvido | `err` en L08 | `err` en L16 | `err` en L28 |
|---|---|---|---|---|
| `top25` | 4.9% | 0.367 | 0.280 | **0.110** |
| `full 1ep` | 12.1% | **0.535** | 0.351 | **0.113** |

En L28 el cambio de transporte es **casi idéntico** entre los dos (0.110 vs 0.113) mientras el olvido
se duplica. En L08 difiere mucho (0.367 vs 0.535). **El olvido rastrea la perturbación del transporte
en las capas bajas**, que es exactamente lo que congelar previene.

Eso cierra el puente: la firma de localización del J-lens —que el SFT completo altera el transporte
de las capas bajas y el parcial no— tiene un correlato conductual medido, el olvido catastrófico. Es
la primera vez en el proyecto que una medida del transporte predice algo del rendimiento.

Caveat de potencia: el contraste clave es entre **dos** arms. El tercero (`full 3ep`, `err` L08 =
0.679) apenas mueve el olvido (12.1% → 12.6%), así que la relación **satura** y no es una
dosis-respuesta limpia. Lo que está bien establecido es el contraste parcial-vs-completo, no una
curva.

---

## FASE 7 · ¿En qué idioma piensa el modelo? (20 ago)

`idioma_del_pensamiento.py`

Motivación: en las lecturas cualitativas aparecían conceptos en inglés, chino y ruso en capas medias
que solo se volvían españoles arriba — `option|opción|choice|选项` en L24, o
`diabetes → инфар → 脑梗 → ret` en el caso del diabético con amaurosis. El prompt es español y la
salida es española, así que la pregunta es si el pensamiento intermedio lo es.

### 7.1 · Por qué el primer intento (§5.4) estaba mal, y el arreglo

Comparar `logit[token_ES]` contra `logit[token_EN]` de la misma respuesta está confundido por
frecuencia: «páncreas» empieza por `p` (frecuentísimo) y «pancreas» por `pan`. La diferencia mide el
prior unigrama.

**El arreglo**: no comparar tokens entre sí, sino **rangos dentro de conjuntos comparables**. Se
construye un pool de candidatas **por idioma** (las 61 respuestas traducidas a ese idioma) y se
calcula en cada uno la misma métrica discriminativa ya validada. Cada idioma compite consigo mismo y
las frecuencias se cancelan.

Dos bugs que el chequeo de colisiones y el control atraparon antes de interpretar nada:

- **el chino no usa espacios**: al poner uno delante, el tokenizer lo emite como token propio y las
  61 formas chinas compartían primer token — el pool pasó de **1 token distinto a 58** al quitarlo.
- desempaqueté `apply` en el orden equivocado (`jl, _, ml` en vez de `jl, ml, _`), así que indexaba
  los `input_ids` con ids de vocabulario → assert de CUDA.

**Control**: la salida real del modelo es español en el 96.7–98.4% de los casos en los cuatro arms.
La métrica es válida.

### 7.2 · El modelo piensa en chino, traduce en las dos últimas capas

MRR por capa e idioma en el base, 61 sondas, azar 0.077:

| capa | español | inglés | chino | líder |
|---|---|---|---|---|
| L00 | 0.084 | 0.093 | **0.048** | (al azar) |
| L08 | 0.197 | 0.260 | **0.287** | chino |
| L16 | 0.291 | 0.378 | **0.463** | chino |
| L22 | 0.410 | 0.570 | **0.620** | chino |
| L24 | 0.679 | 0.740 | **0.787** | chino |
| L26 | 0.768 | **0.882** | 0.856 | inglés |
| L28 | 0.899 | **0.947** | 0.920 | inglés |
| L29 | **0.956** | 0.955 | 0.921 | **español** |
| L30 | **0.975** | 0.911 | 0.919 | **español** |

La secuencia es **chino (L06–L22) → inglés (L23–L28) → español (L29–L30)**. El español solo se pone
por delante en **las dos últimas capas de treinta y una**. (Con puntuación de palabra completa el
cruce se adelanta a L28; ver §7.2b.)

Tiene sentido que el chino lidere: Qwen es un modelo chino y su representación conceptual «nativa»
lo refleja.

**Defensa del confound principal.** La objeción obvia es que los términos chinos tengan primeros
tokens más informativos que `p` de «páncreas», lo que daría al chino una ventaja estática. La propia
curva lo desmiente: **en L00 el chino es el peor de los tres** (0.048 contra 0.084 del español) y solo
pasa a liderar desde L06. Una ventaja constante del vocabulario produciría un desplazamiento
constante, no esa trayectoria — y sobre todo no produciría un **cruce**, que es el hallazgo.

### 7.2b · El control de multi-token, que corrige la magnitud

Todo lo anterior puntúa cada candidata por su **primer token**, porque el J-lens lee una posición y
da una distribución sobre el siguiente token, no sobre secuencias. Eso introduce un sesgo
**sistemático y asimétrico**, medido:

| pool | longitud media | de un solo token |
|---|---|---|
| español | 2.77 tokens | **3/61 · 4.9%** |
| inglés | 2.41 | 15/61 · 24.6% |
| chino | **2.03** | **25/61 · 41.0%** |

En chino el primer token **es la palabra entera el 41% de las veces**; en español, el 4.9%. Así que
el chino competía con información casi completa (`胰` ya identifica al páncreas) y el español con `p`.

`idioma_multitoken.py` puntúa la **palabra completa**: un forward sobre `prompt + palabra` leyendo la
lente en las k posiciones internas, con logprob medio por token (normalizado por longitud para no
penalizar palabras largas, que en español son casi todas). Es teacher-forced, con la limitación
conceptual que eso implica — al puntuar `t2` el prefijo `t1` ya está en contexto, así que mide
«cuánto apoya la lente esta continuación», no «lo que el modelo diría solo». Para rankear candidatas
entre sí es la magnitud correcta.

| capa | palabra completa · es/en/zh | líder | primer token · es/en/zh | líder |
|---|---|---|---|---|
| L08 | 0.178 / 0.220 / **0.234** | zh | 0.188 / 0.258 / **0.285** | zh |
| L16 | 0.148 / 0.184 / **0.200** | zh | 0.283 / 0.369 / **0.472** | zh |
| L22 | 0.200 / 0.273 / **0.346** | zh | 0.411 / 0.570 / **0.621** | zh |
| L28 | **0.881** / 0.880 / 0.778 | **es** | 0.899 / **0.947** / 0.920 | en ← discrepan |
| L30 | **0.984** / 0.773 / 0.418 | es | **0.975** / 0.911 / 0.919 | es |

**El hallazgo central sobrevive**: el chino lidera en L08, L16 y L22 también con palabra completa.
Pero hay que corregir dos cosas:

- **La magnitud estaba inflada.** En L16 la brecha chino-español pasa de 0.19 a **0.05**. La mayor
  parte de la ventaja china *era* el artefacto de tokenización — no toda, y el orden se mantiene.
- **El cruce es L28, no L29.** Una capa antes de lo reportado.

El control además mejora: con palabra completa la salida real da español **1.000** contra 0.757 del
inglés y 0.417 del chino, mucho más decisivo que el 0.984/0.911/0.919 del primer token. Señal de que
la métrica nueva mide mejor lo que pretende.

### 7.2c · Verificación del pilar de la fase 1, y la regla que sale de todo esto

Si el atajo del primer token infló el experimento de idioma 4×, había que comprobar el resultado
central de la fase 1 (§1.3): que el J-lens gana al logit lens en L08–L18.
`verifica_jlens_vs_logit.py` lo mide con las dos puntuaciones, calculando **las dos lecturas del
mismo forward** (`unembed(J_l h)` y `unembed(h)`) sobre el pool español de 124 candidatas.

| capa | palabra completa · J / logit / ratio | primer token · J / logit / ratio |
|---|---|---|
| L08 | 0.156 / 0.078 / **2.00×** | 0.160 / 0.117 / 1.36× |
| L12 | 0.164 / 0.062 / **2.63×** | 0.235 / 0.080 / 2.93× |
| L16 | 0.079 / 0.053 / **1.50×** | 0.175 / 0.088 / 1.98× |
| L20 | 0.045 / 0.116 / **0.38×** | 0.299 / 0.283 / 1.06× |
| L24 | 0.436 / 0.433 / 1.01× | 0.606 / 0.516 / 1.17× |
| L28 | 0.835 / 0.799 / 1.05× | 0.862 / 0.720 / 1.20× |
| L30 | 1.000 / 0.946 / 1.06× | 0.988 / 0.971 / 1.02× |

**La ventaja en L08–L16 sobrevive** (1.5–2.6×) e incluso crece en L08. El pilar aguanta. Pero dos
correcciones:

1. **El «4 a 12×» de §1.3 era la ratio de *accuracy*, no de MRR.** Sobre MRR la ventaja original ya
   era de 2.2–2.5× (0.210/0.095 en L08). Se citó la métrica más favorable sin señalarlo. La cifra
   defendible de la ventaja del método es **~2×**, no un orden de magnitud.
2. **Con palabra completa aparece una inversión en L20**: el J-lens cae a 0.045 y el logit lens sube
   a 0.116. Y el perfil se vuelve no monótono (0.164 → 0.079 → 0.045 → 0.436), lo que con
   40 sondas es demasiado grande para ser ruido.

Interpretación de la inversión: la puntuación de palabra completa **diluye la señal semántica con
continuación morfológica**. Una vez emitido `p`, «áncreas» está casi determinado por morfología
local, así que promediar esas posiciones mezcla un readout de concepto con un readout de ortografía.
El primer token, pese a su sesgo, es la posición **semánticamente relevante** para una pregunta sobre
conceptos.

> **La regla, en dos partes.**
>
> - **Comparaciones dentro del mismo pool** (J-lens contra logit lens, capa contra capa, modelo
>   contra modelo): usar el **primer token**. El sesgo de tokenización es idéntico en ambos lados y se
>   cancela, y la señal queda enfocada en el concepto. Es lo que hacen todos los experimentos de este
>   cuaderno excepto el de idioma.
> - **Comparaciones entre pools distintos** (idiomas): usar **palabra completa**, aceptando que
>   diluye. El sesgo entre pools no se cancela de ninguna otra forma.
>
> Ninguna de las dos puntuaciones es «la correcta» sin más: una está sesgada entre pools, la otra
> diluye la semántica. Lo que hay que hacer es elegir según qué se compara, y decirlo.

Caveat residual honesto: aun con palabra completa los tres pools no son de dificultad idéntica, así
que los **niveles** absolutos de MRR no son estrictamente comparables entre idiomas. Lo interpretable
sigue siendo el **orden y su cambio con la profundidad**.

### 7.3 · El SFT médico en español NO adelanta la traducción

| arm | capa de cruce al español | capas donde lidera cada idioma |
|---|---|---|
| BASE | **L29** | zh=19 · en=6 · es=6 |
| `top25` | **L29** | zh=24 · en=4 · es=3 |
| `full 1ep` | **L29** | zh=20 · es=8 · en=3 |
| `full 3ep` | **L29** | zh=22 · es=9 |

Con puntuación de **primer token**, el cruce está en L29 en los cuatro modelos y parecía que el SFT
no movía nada. **Esa conclusión era un artefacto** — ver §7.3b.

### 7.3b · Con palabra completa, el SFT SÍ desplaza el idioma del pensamiento

Repitiendo la comparación con puntuación de palabra completa, MRR en las capas donde el efecto vive:

| arm | L08 · es/en/zh | L16 · es/en/zh | L22 · es/en/zh | Δ MRR chino vs BASE (L08 / L16) |
|---|---|---|---|---|
| BASE | 0.178 / 0.220 / **0.234** zh | 0.148 / 0.184 / **0.200** zh | 0.200 / 0.273 / **0.346** zh | — |
| `top25` | 0.205 / **0.258** / 0.234 en | 0.183 / **0.210** / 0.182 en | 0.168 / 0.270 / **0.373** zh | **−0.000 / −0.017** |
| `full 1ep` | **0.213** / 0.200 / 0.191 es | 0.196 / 0.227 / **0.231** zh | 0.280 / 0.333 / **0.434** zh | −0.043 / +0.031 |
| `full 3ep` | **0.202** / 0.168 / 0.132 es | **0.182** / 0.160 / 0.133 es | 0.228 / 0.252 / **0.345** zh | **−0.102 / −0.066** |

**El SFT completo de 3 épocas desplaza el idioma de la lectura hacia el español en L08–L16**,
hundiendo la legibilidad china 0.102 y 0.066. Y `top25`, que **congela exactamente esas capas**, no lo
mueve en absoluto (−0.000, −0.017). `full 1ep` queda en medio.

> Eso **converge con el resultado de localización**: el desplazamiento de idioma vive en las capas
> bajas, que son precisamente las que el SFT parcial no toca. Los dos hallazgos se refuerzan — uno
> dice dónde cambia el transporte, el otro qué cambia ahí.

El efecto está **confinado a L08–L16**: en L22 el chino sigue dominando en los cuatro arms
(0.345–0.434) y en L28–L30 el español ya domina en todos. Así que no es que la traducción se
adelante en bloque, sino que **la representación de las capas bajas se re-alinea al español**.

Caveat: n=61 sondas y diferencias de MRR de 0.02 a 0.10. La caída de `full 3ep` (−0.102) es la mayor
y la más creíble; el nulo de `top25` (−0.000) es limpio. Lo de `top25` liderando en inglés en L08 y
L16 es un efecto distinto y más débil —sube el inglés, no baja el chino— que con este n podría ser
ruido.

Y esto **rompe la racha**: era la tercera vez que el SFT parecía dejar invariante la estructura de la
lectura (calidad §2.7, profundidad §5.3, idioma §7.3). Con la puntuación corregida, el idioma **sí**
cambia. Las otras dos siguen en pie, pero convendría revisarlas con palabra completa antes de
tratarlas como establecidas.

---

## Balance de las fases 5, 6 y 7

| experimento | veredicto |
|---|---|
| 5.1 · steering causal (logit) | **positivo**: dirección válida, lineal, 2.1× el logit lens; magnitud sobreestimada 12× |
| 5.2 · J-space | **positivo parcial**: subespacio privilegiado (×1.52 vs ×1.02), pero daña fluidez y no tareas — al revés del paper |
| 5.3 · emergencia por categoría | **refutado / sin potencia**: nada supera 2·SE |
| 5.4 · cruce de idioma | **confundido**: no reportable, necesita rediseño |
| 5.5 · cloze clínico | **métrica arreglada** (2.1% → 27%); la recuperación se reduce a la validez y el logit lens empata |
| 5.6 · steering conductual | **positivo con matiz**: especificidad perfecta (0/40 cruzados), pero no selectivo para lo correcto |
| 6.2 · olvido vs aprendizaje | **positivo**: aprende igual (z=−0.12), olvida 2.5× menos (z=−6.04) |
| 6.3 · el olvido rastrea las capas bajas | **positivo**: primer puente medido entre transporte y rendimiento |
| 7.2 · idioma del pensamiento | **positivo**: chino L06–L22 → inglés → español al final |
| 7.2b · control de multi-token | **corrige la magnitud**: el orden sobrevive, la brecha baja 4×, el cruce pasa a L28 |
| 7.2c · verificación del pilar de fase 1 | **aguanta**: ventaja del J-lens 1.5–2.6× en L08–L16 con las dos puntuaciones; y corrige el «4–12×» a ~2× |
| 7.3 · ¿lo adelanta el SFT español? (primer token) | **falso negativo**: artefacto del atajo de tokenización |
| 7.3b · el mismo, con palabra completa | **positivo**: el SFT de 3 épocas hunde el chino 0.10 en L08 y `top25`, que congela esas capas, no lo mueve |

---

## Registro de correcciones

Seis conclusiones que sostuve y la medición posterior desmintió. El patrón importa: **todos los
titulares cambiaron cuando mejoró el aparato de medición, ninguno cuando cambió el modelo.**

| dije | resultó |
|---|---|
| «el cruce de idioma se puede medir comparando tokens ES vs EN» | confundido por tokenización: `p` (páncreas) vs `pan` (pancreas) tienen frecuencias muy distintas |
| «la farmacología emergerá antes tras el SFT» | plana, y en el completo más tarde; nada supera 2·SE |
| «el cruce de idioma no se puede medir» (tras el fallo de §5.4) | sí se puede, rankeando **dentro** de cada idioma en vez de comparar tokens entre idiomas |
| «el chino lidera las capas medias con margen amplio» | el margen estaba **inflado 4×** por el atajo del primer token (en chino es la palabra entera el 41% de las veces, en español el 4.9%). Con palabra completa el orden se mantiene y la brecha en L16 baja de 0.19 a 0.05 |
| «el J-lens gana 4 a 12× al logit lens en capas medias» | esa era la ratio de **accuracy**. Sobre MRR es ~2.2–2.5×, y ~2× con palabra completa. La ventaja es real y del **doble**, no de un orden de magnitud — cité la métrica más favorable sin señalarlo |
| «el SFT en español no adelanta el idioma del pensamiento» | **falso negativo del primer token**. Con palabra completa, el SFT de 3 épocas hunde la legibilidad china 0.10 en L08 y 0.07 en L16, y el español pasa a liderar ahí. El atajo no solo infló una magnitud: **invirtió una conclusión** |
| «el 4× de lentitud son las transferencias GPU→CPU por capa» | contención de hilos OpenMP; con una GPU ociosa el número de capas casi no influye |
| «debajo de L20 ambas lentes están cerca del azar» | falta de resolución (10 sondas, ±10 puntos). Con 59, L08–L18 es donde el J-lens más gana |
| «la dependencia del corpus es el dominio» | es principalmente el **idioma**; el par inicial confundía las dos variables |
| «el desacuerdo interno-salida es un detector útil del J-lens» | el logit lens lo iguala o supera en todas las capas |
| «el cruce de top25 no se sostiene, cae bajo el suelo de ruido» | **exceso de cautela**: estimador equivocado por 10–25×. El efecto es masivamente significativo |
| «el cloze da negativo» (primera lectura) | la sonda era inválida: la salida real del modelo también estaba al azar |

Dos de esas correcciones vinieron de controles que añadí *después* de haber reportado el resultado
(el logit lens como línea base, y la salida del modelo como techo de la métrica). Ambos cambiaron la
conclusión. Es el argumento más fuerte para correr los controles antes de contar nada.

---

## Inventario

**Código** en `~/higia/shared/jlens/` — 26 scripts:

| fichero | qué hace |
|---|---|
| `phase0_smoke.py` | viabilidad por etapas (layout, forward, grad/retain_graph, mini-fit) |
| `bench_fitting.py` | cronometra 4 variantes del estimador y verifica equivalencia bit a bit |
| `make_fit_corpus.py` | construye los seis corpus de fiteo |
| `fit_lens.py` · `run_fit_lens.sh` | fiteo sharded, 1 proceso/GPU, guard-heavy |
| `run_queue_lenses.sh` | cola secuencial que salta lo ya hecho y espera GPUs |
| `merge_lens.py` | merge de shards + validación discriminativa (acc y MRR) |
| `sondas.json` · `check_sondas.py` | 124 sondas y sus dos filtros |
| `convergence_check.py` | convergencia por mitad-vs-mitad y curva acumulada |
| `compare_lenses.py` | compara dos lentes capa por capa |
| `compare_ci.py` | jackknife pareado sobre shards (barras de error correctas) |
| `weight_diff.py` | ΔW por capa; mide los límites de congelamiento |
| `cruce_vs_limite.py` | localiza el cruce y lo contrasta con el límite |
| `mcq_silencioso.py` · `mcq_analiza.py` | experimento MCQ (modos letra y contenido) + métricas |
| `cloze_silencioso.py` | el mismo en formato cloze |
| `mcq_ejemplos.py` · `mcq_silencios.py` | extractores cualitativos |
| `compara_lecturas.py` | lecturas de los tres checkpoints sobre los mismos casos |
| `idioma_del_pensamiento.py` | en qué idioma es legible el concepto, capa por capa, con pool por idioma |
| `idioma_multitoken.py` | el mismo, puntuando la **palabra completa** teacher-forced en vez del primer token |
| `verifica_jlens_vs_logit.py` | J-lens contra logit lens con las dos puntuaciones, ambas lecturas del mismo forward |
| `causal_steering.py` | validación causal en logit: inyecta `J_lᵀ W_U[t]` y mide el efecto real |
| `steering_conductual.py` | validación causal en comportamiento: ¿cambia la alternativa marcada? Con señuelo, aleatoria y daño colateral |
| `jspace_ablacion.py` | SVD de `J_l` + ablación del subespacio dominante, con control aleatorio |
| `emergencia.py` | profundidad de emergencia por sonda y categoría; cruce de idioma |
| `cloze_clinico.py` | consideración silenciosa en cloze, con chequeo de validez de la métrica |

**Lentes** en `/data/jlens/lenses/<slug>/` con symlink en `models/<slug>/interp/jlens/`. Doce:
seis del base (`es_med` n=300, `es_med_n100`, `en_wiki`, `es_wiki`, `en_med`, `chatml_mcq`,
`chatml_mcq_256`) y una `es_med` por cada uno de los cinco arms fineteados.

**Documentos**: `README.md` (operativo), este `EXPERIMENTOS.md` (cuaderno), `informe.html` y
`ejemplos.html` (informes publicados).

**Upstream**: `/data/src/jacobian-lens`, Apache-2.0, instalado con `pip install --no-deps -e`. Sus 32
tests pasan. **Cero parches.**

---

## Reproducir

```bash
cd ~/higia && source ~/higia-uq/.venv/bin/activate
export HF_HOME=/data/hf_cache HF_HUB_OFFLINE=1

# corpus, fiteo y validación
python shared/jlens/make_fit_corpus.py --n 100 --out_dir /data/jlens/corpus
nohup bash shared/jlens/run_queue_lenses.sh > shared/jlens/logs/cola.log 2>&1 &

# análisis
python shared/jlens/convergence_check.py --in_dir /data/jlens/qwen35-9b_BASE/es_med
python shared/jlens/compare_ci.py --base <shards_base> --b <shards_full> --c <shards_arm> \
    --etiqueta_b full --etiqueta_c top25
python shared/jlens/cruce_vs_limite.py
python shared/jlens/weight_diff.py
```

Reglas del entorno que aplican aquí: `OMP_NUM_THREADS=1` es obligatorio con un proceso por GPU;
`dim_batch=16` a 128 tokens y 8 a 256; las lentes viven en `/data`, no en `/`.
