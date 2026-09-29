# J-lens sobre Qwen3.5-9B

Fase 0 (spike de viabilidad) y Fase 1 (lentes del modelo base) — 2026-08-17.

Jacobian lens (J-lens) del paper de Anthropic *"Verbalizable Representations Form a Global
Workspace in Language Models"* (2026-07-06), aplicado a nuestro Qwen3.5-9B.

```
J_l = E_corpus[ ∂h_final / ∂h_l ]        # Jacobiano medio, [d_model, d_model]
lens_l(h) = unembed( J_l @ h )           # ranking de vocabulario
```

A diferencia del logit lens (`shared/uq/logit_lens_v2.py`), que proyecta `h_l` directamente con
el unembed y lee *qué predeciría el modelo ahora*, el J-lens transporta `h_l` con el Jacobiano
medio y suma sobre **posiciones futuras** `p' ≥ p`: lee *qué está dispuesto a decir más adelante*,
aunque no lo verbalice.

## Veredicto de la Fase 0: **viable, sin bloqueadores**

Ejecutado el 2026-08-17 en 1× A100-80GB. Los tres riesgos que podían matar el proyecto están
descartados:

| riesgo | resultado |
|---|---|
| **E1** layout multimodal no detectable / forward text-only roto (mrope) | ✅ `AutoModelForCausalLM` devuelve `Qwen3_5ForCausalLM` (variante text-only, 427 tensores, **sin torre visual**). `from_hf` detecta el layout estándar `Layout(path='model')`. **No hace falta adaptador.** |
| **E2** el gradiente no atraviesa las 24 capas `linear_attention` (Gated DeltaNet) | ✅ `‖g‖=2.52e+03`, finito y no nulo, cruzando las 32 capas |
| **E3** el kernel de GDN libera su estado y `retain_graph` no sobrevive N backwards | ✅ repetir el pass 0 tras N backwards da `max|dif| = 0.000e+00` **exacto** |

La clave de E2/E3: en este venv **ni `causal_conv1d` ni `fla` están instalados**, así que
transformers cae en `torch_chunk_gated_delta_rule` / `torch_recurrent_gated_delta_rule`, que son
PyTorch puro → autograd limpio, cero kernels custom. Es exactamente el atajo que
[`WeZZard/jlens-qwen36`](https://github.com/WeZZard/jlens-qwen36) no tenía en MLX y que lo obligó
a escribir un backward en Metal. **No instalar `fla` en el venv que fitea la lente** sin
re-verificar E3 antes.

### Sanity check numérico

`diag_media` de `J_l` crece hacia la identidad al acercarse a la capa objetivo, como predice la
teoría para un residual stream (transporte ≈ identidad a una capa de distancia):

| capa | ‖J‖/√d | diag media | offdiag media |
|---|---|---|---|
| L08 | 1.302 | 0.207 | −4.0e−06 |
| L16 | 1.283 | 0.511 | −4.8e−06 |
| L24 | 1.276 | 1.011 | −2.4e−07 |
| L28 | 1.191 | 1.050 | −6.0e−06 |

### Sanity check semántico

Mini-fit de **solo 4 prompts** (el paper satura a ~100), `target=L31`. El caso del walkthrough
upstream sale correcto y muestra el efecto central del método — el contenido está activo mientras
la salida real del modelo es una palabra función:

```
'Fact: The currency used in the country shaped like a boot is'
  J-lens  L28: 'euro' | 'euros' | 'Euro' | '欧元' | 'EUR'      <- top-1 correcto
  logit   L28: 'called' | 'euros' | 'Euro' | 'euro' | 'EUR'   <- top-1 es forma superficial
  modelo  L31: 'the' | 'called' | 'not' | 'known'             <- "euro" nunca se verbaliza aquí
```

En español funciona igual (`'Dato: la capital de Francia es la ciudad de'` → J-lens L24/L28
`'París'`/`'Paris'`; `'el organo que produce la insulina es el'` → L28 `'pancre'`,
`'pancreatic'`, `'胰腺'`), lo que descarta que la lente dependa del inglés.

**Con 4 prompts las capas tempranas (L08, L16) son ruido** (`'____'`, `'...'`) tanto en J-lens
como en logit lens, y el diagnóstico de convergencia `max_d_mean` no baja todavía (0.56 → 0.35 →
0.44; debería caer ~1/n al estabilizarse). Eso es lo que la Fase 1 tiene que arreglar con ~100
prompts.

## Costo medido (1× A100-80GB, bf16, seq_len 128)

| | |
|---|---|
| backward, 32 bloques, `dim_batch=16` | 0.63 s |
| passes por prompt (`d_model=4096`) | `4096/dim_batch` = 256 |
| **fiteo real, 24 bloques (L8→L31)** | **~200 s/prompt** |
| extrapolado a profundidad completa (L0→L31) | ~4–4.5 min/prompt |
| **100 prompts, 32 capas, 8 GPUs** | **~1 h por checkpoint** |
| pico de memoria, `dim_batch=16`, 32 bloques | 49.1 GB |
| pico de memoria, `dim_batch=32`, 32 bloques | 80.1 GB ← al borde del A100 |
| lente guardada (32 capas, fp16) | ~1.1 GB |
| checkpoint de fiteo (32 capas, fp32) | ~2.1 GB **por escritura** |

Tres hallazgos operativos:

- **`OMP_NUM_THREADS=1` es obligatorio con 1 proceso por GPU.** Es el más importante de los tres.
  PyTorch abre `num_threads = nproc` (255 en esta caja) **por proceso**, así que 8 fiteos
  concurrentes son ~2.000 hilos OpenMP sobre 255 cores. Sin la variable el pass pasa de 0.65 s a
  **1.7–3.6 s** (4–5×, con varianza enorme entre GPUs), el load average del host supera 700 y las
  GPUs se quedan al 0% esperando trabajo del host. Con la variable: 0.65 s/pass uniforme en las 8
  y load average ~5. No se nota con un solo proceso — el microbenchmark de la Fase 0 daba 0.82 s.
  Está exportada en `run_fit_lens.sh` y hay una red de seguridad (`torch.set_num_threads`) en
  `fit_lens.py` por si se invoca suelto.
- **`dim_batch=16` es el óptimo.** Con 32 la memoria llega a 80.1 GB y el tiempo por dimensión no
  mejora (1.224 s para 2× las dims = escala lineal exacta): el camino torch puro ya satura la GPU.
- **`checkpoint_every=1` no sirve a escala.** Con 32 capas fuente son 2.1 GB por escritura
  atómica; 100 prompts = 215 GB de I/O por GPU. Subir a `checkpoint_every=10` o más.

`bench_fitting.py` es el diagnóstico que cerró el punto 1. Cronometra cuatro variantes del
estimador (upstream, transferencia agrupada, acumulación en GPU, y 4 capas de referencia) y
verifica que las alternativas dan filas **bit a bit idénticas** antes de creer ningún tiempo.
Conclusión: acumular en GPU parecía dar 2.6–3.8× bajo concurrencia, pero con `OMP_NUM_THREADS=1`
el upstream sin modificar iguala ese tiempo (1.00×). **No hay que parchear `jlens`.**

## Reproducir

```bash
cd ~/higia && source ~/higia-uq/.venv/bin/activate
export HF_HOME=/data/hf_cache HF_HUB_OFFLINE=1

# etapas: 1=layout  2=forward text-only  3=grad/retain_graph/timing  4=mini-fit+lectura
python shared/jlens/phase0_smoke.py --stage 3 --source_layers 0,8,16,24 --dim_batch 16
python shared/jlens/phase0_smoke.py --stage 4 --source_layers 8,16,24,28 --fit_prompts 4
```

Artefactos en `/data/jlens/phase0/` (nunca en `/`): `phase0_lens.pt`, `phase0_ckpt.pt`,
`phase0_resumen.json`, `stage4.log`.

Upstream clonado en `/data/src/jacobian-lens` (Apache-2.0, 4.4 MB), instalado con
`pip install --no-deps -e` para no tocar el `transformers` compilado desde fuente. Sus 32 tests
pasan en este venv.

## Fase 1 — lentes del modelo base (2026-08-17)

### Pipeline

```bash
cd ~/higia && source ~/higia-uq/.venv/bin/activate

# 1. corpus de fiteo (prosa corrida, NO plantilla de chat: el estimador descarta
#    las primeras 16 posiciones justamente para no medir artefactos de plantilla)
python shared/jlens/make_fit_corpus.py --n 100 --out_dir /data/jlens/corpus

# 2. fiteo: 1 proceso por GPU sobre shards estriados + merge + validacion
nohup bash shared/jlens/run_queue_lenses.sh > shared/jlens/logs/cola_$(date +%F_%H%M).log 2>&1 &

# 3. analisis
python shared/jlens/convergence_check.py --in_dir /data/jlens/qwen35-9b_BASE/es_med
python shared/jlens/compare_lenses.py --a <lente_A> --b <lente_B> --ruido_json <convergencia.json>
```

Dos corpus de 100 pasajes de 128 tokens (111 posiciones válidas cada uno):
`fit_es_medico_100.json` (prosa médica en español del corpus v4, estratificada por
`Archivo_fuente`) y `fit_en_wikitext_100.json` (WikiText-103 validación, el mismo corpus con el
que se fitearon todas las lentes publicadas → control).

**39 min por lente** (8 GPUs, 31 capas fuente, `target=L31`). Cada lente son ~1.0 GB en fp16.

### Las lentes viven en `/data`, no en `/`

`/data/jlens/lenses/<slug>/lens_<tag>.pt`, con symlink desde
`models/<slug>/interp/jlens/`. Una lente es ~1 GB y `/` está al 46%; el launcher crea el symlink
y copia el `_resumen.json` al árbol del proyecto automáticamente.

### El transporte se comporta como predice la teoría

`diag_media` de `J_l` a lo largo de las 31 capas: 0.29 (L00) → 0.18 (L06) → sube monótona →
0.99 (L24) → 1.04 (L26–27) → 1.00 (L30). El transporte tiende a la identidad al acercarse a la
capa objetivo, que es exactamente el sanity check estructural que se espera de un residual stream.

### El J-lens nunca es peor que el logit lens

**El rango crudo del token esperado es una métrica engañosa** y por poco la reporto como un
empate (45/100 vs 40/100 pares ganados). Está confundida por la frecuencia del token: `ri`
(riñón), `pen` (penicilina), `ins` (insulina) y `p` (páncreas) son subpalabras frecuentísimas, así
que en capas tempranas el logit lens las rankea alto por su prior unigrama, sin leer contenido
alguno. La métrica honesta es **discriminativa**: entre las 10 respuestas candidatas de todas las
sondas, ¿gana la correcta? Una lente que solo tenga el prior de frecuencia acierta 1/10.

El set de sondas vive en `sondas.json` (**59 sondas**, azar 1.7%) y `check_sondas.py` lo valida:
descarta las que colisionan en el primer token de la respuesta —la comparación sería ambigua— y
las que el propio modelo no sabe, que medirían un hueco de conocimiento en vez de la lente. Se
reportan accuracy y **MRR** (más granular: distingue "casi acierta" de "no tiene idea").

| capa | acc J-lens | acc logit | MRR J-lens | MRR logit |
|---|---|---|---|---|
| L00 | 3.4% | 1.7% | 0.088 | 0.083 |
| L08 | **13.6%** | 3.4% | 0.210 | 0.095 |
| L12 | **18.6%** | 3.4% | 0.259 | 0.105 |
| L16 | **20.3%** | 1.7% | 0.268 | 0.107 |
| L18 | **22.0%** | 5.1% | 0.303 | 0.132 |
| L20 | 32.2% | 25.4% | 0.407 | 0.360 |
| L24 | 64.4% | 55.9% | 0.708 | 0.644 |
| L28 | 84.7% | 78.0% | 0.910 | 0.841 |
| L30 | 98.3% | 98.3% | 0.992 | 0.989 |

El J-lens iguala o supera al logit lens en **todas** las capas. Y donde más gana es en el rango
**L08–L18: 4–12×** el logit lens (20.3% vs 1.7% en L16). Ahí el logit lens no lee nada y el J-lens
sí — que es exactamente el régimen donde el método debería servir.

> **Corrección.** Con el set inicial de 10 sondas se concluyó que "debajo de L20 ambas lentes están
> cerca del azar". Era falta de resolución (±10 puntos), no un hecho. Ninguna conclusión sobre
> capas medias sacada con <20 sondas es fiable.

### Cuántos prompts hacen falta: depende de la capa

`convergence_check.py` mide sin fitear nada extra, mergeando shards pares vs impares (dos
estimaciones independientes de 50 prompts):

| capa | coseno mitad-vs-mitad | err. relativo |
|---|---|---|
| L00 | 0.897 | 45% |
| L08 | 0.968 | 25% |
| L16 | 0.991 | 13% |
| L20 | 0.996 | 8.8% |
| L24 | 0.998 | 5.6% |
| L28 | **0.9997** | 2.4% |

Para **L20–L30, donde la lectura funciona, 100 prompts sobran**. Para L0–L16 no: la
extrapolación `err(n) ≈ 0.841/√n` pedía ~283 prompts para un 5% de error medio. Se amplió la
lente `es_med` del BASE a 300 para comprobarlo.

**Se amplió, y la conclusión es que no valía la pena.** Las matrices convergieron exactamente
como predecía la extrapolación (error medio 8.4% → 5.8%, el `1/√3` esperado):

| capa | coseno con n=100 | coseno con n=300 |
|---|---|---|
| L00 | 0.897 | 0.951 |
| L08 | 0.968 | 0.984 |
| L16 | 0.991 | 0.996 |
| L24 | 0.998 | 0.9992 |
| L28 | 0.9997 | 0.9998 |

…pero la **lectura no mejoró**: la accuracy discriminativa quedó igual en todas las capas útiles
(L20 40%, L24 70%, L28 100%) y las diferencias en capas bajas (L08 30→40%, L12 30→20%) están
dentro de la resolución de ±10 puntos que dan 10 sondas. Las capas tempranas siguen cerca del azar
porque el concepto **no es linealmente legible ahí**, no por ruido de muestreo.

**Conclusión operativa: 100 prompts bastan.** El cuello de botella para responder estas preguntas
es el **set de sondas** (10 ítems, ±10 puntos), no el cómputo de fiteo. Invertir ahí, no en más
prompts. La lente de 100 se conservó en `lens_es_med_n100.pt` por si hace falta el control.

`||J||/sqrt(d)` sobre los 300 prompts: mediana 9.4, p95 17.3, máx 59.5, media/mediana 1.13. Cola
derecha moderada; los 5 mayores aportan 6.3% de la suma de normas frente a su 1.7% "justo", así
que **no hace falta recortar outliers**.

**Ampliar es incremental**: `merge()` es la media ponderada por `n_prompts`, así que basta fitear
los prompts nuevos como shards con otro nombre en el mismo `WORK_DIR`. No se refitea nada.

```bash
CORPUS=/data/jlens/corpus/fit_es_medico_ext200.json TAG=es_med SHARD_SUFFIX=ext200_ \
  nohup bash shared/jlens/run_fit_lens.sh > shared/jlens/logs/jlens_es_med_ext200.log 2>&1 &
```

`make_fit_corpus.py` es determinista: los primeros 100 pasajes de un run con `--n 300` son
idénticos a los de un run con `--n 100` y la misma semilla, así que la extensión no solapa.

### La lente depende del corpus de fiteo — no reusar las publicadas

Coseno entre la lente `es_med` y la `en_wiki` del **mismo modelo**: **0.637** de media, de 0.17
(L01) a 0.98 (L30). En cada capa con umbral de ruido la diferencia es **20–40× el ruido de
muestreo**. Y no es solo la matriz: en las sondas médicas la lente en dominio lee mejor (L28:
100% vs 80%).

Consecuencia práctica: **una lente fiteada en WikiText no sirve para análisis médico en español**,
así que las lentes pre-fiteadas del Hub (`solarkyle/jspace-lenses`) no son un atajo válido aquí.
La nota upstream de que "una lente en bf16 lee activaciones NF4 sin refitear" es sobre
cuantización, no sobre dominio.

### El 2×2: era el idioma, no el dominio

El par inicial (`es_med` vs `en_wiki`) confundía idioma con dominio. Con `es_wiki` (Wikipedia en
español) y `en_med` (contextos de PubMedQA) se cierra el cuadrado y se separan:

| comparación | coseno medio | L16 | L24 | L28 |
|---|---|---|---|---|
| **idioma** · es_wiki vs en_wiki | 0.744 | 0.778 | 0.882 | 0.924 |
| **idioma** · es_med vs en_med | 0.676 | 0.708 | 0.858 | 0.911 |
| **dominio** · es_med vs es_wiki | 0.825 | 0.848 | 0.969 | 0.988 |
| **dominio** · en_med vs en_wiki | 0.747 | 0.778 | 0.951 | 0.979 |

> **Corrección.** Atribuí la dependencia del corpus al dominio. **Es principalmente el idioma**: en
> las capas que importan (L24+) la lente es casi invariante al dominio (coseno 0.97–0.99) y
> claramente sensible al idioma (0.88–0.92).

Pero la **lectura** no sigue a las matrices, y el matiz importa. MRR sobre las mismas sondas médicas
en español, con las cuatro lentes:

| capa | es_med | en_med | es_wiki | en_wiki |
|---|---|---|---|---|
| L08 | 0.175 | **0.256** | 0.166 | 0.124 |
| L12 | 0.248 | **0.297** | 0.165 | 0.174 |
| L16 | 0.223 | **0.255** | 0.187 | 0.161 |
| L20 | 0.391 | **0.402** | 0.306 | 0.301 |
| L24 | **0.702** | 0.660 | 0.650 | 0.587 |
| L28 | **0.921** | 0.885 | 0.899 | 0.863 |

En L08–L20 mandan las dos lentes **médicas**, y `en_med` gana pese a estar en el idioma
equivocado: para leer conceptos clínicos en capas medias pesa más el dominio del corpus. En L28 se
invierte y mandan las dos **españolas** (`es_wiki` 0.899 > `en_med` 0.885). Son preguntas distintas:
las matrices difieren más por idioma, pero lo que hace *buena* la lectura en capas medias es el
dominio.

La consecuencia práctica no cambia: `en_wiki` —el corpus con el que se fitearon todas las lentes
publicadas— es el peor de los cuatro en todas las capas, y en L24 queda por debajo del logit lens.

### La plantilla de chat desplaza la lente, pero poco

Las lentes de prosa se fitean sobre texto corrido (como upstream), pero el harness de evaluación
usa prompts chatml (`<|im_start|>user...`). La lente `chatml_mcq` mide ese desajuste con **todo lo
demás fijo** (mismo modelo, n=100, `max_seq_len=128`): la única variable es la plantilla.

| comparación | coseno medio | L24 | L28 |
|---|---|---|---|
| `es_med` vs `en_wiki` (idioma + dominio) | 0.637 | 0.846 | 0.902 |
| `es_med` vs `chatml_mcq` (solo plantilla) | **0.814** | 0.976 | 0.988 |

La plantilla importa **bastante menos que el dominio**, y en las capas útiles las dos lentes casi
coinciden (coseno ≥ 0.976), aunque la diferencia siga siendo ~8× el ruido de muestreo en L24.

### Y en la lectura: el dominio decide, la plantilla no

Con las 59 sondas, MRR de las tres lentes sobre las mismas sondas médicas:

| capa | `es_med` (n=300) | `chatml_mcq` (n=100) | `en_wiki` (n=100) | logit lens |
|---|---|---|---|---|
| L08 | 0.210 | 0.202 | 0.153 | 0.095 |
| L16 | 0.268 | 0.280 | 0.202 | 0.107 |
| L20 | 0.407 | 0.435 | 0.353 | 0.360 |
| L24 | 0.708 | 0.735 | **0.568** | 0.644 |
| L28 | 0.910 | 0.916 | 0.842 | 0.841 |

Dos lecturas, y la primera es fuerte:

1. **Una lente fuera de dominio es peor que no usar lente.** En L20–L24 `en_wiki` cae por debajo
   del logit lens (0.568 vs 0.644 en L24, acc 47.5% vs 55.9%). No es que ayude menos: **perjudica**.
   Confirma que las lentes pre-fiteadas del Hub no son un atajo, y con margen.
2. **La plantilla no cambia la lectura.** `chatml_mcq` va igual o marginalmente mejor que `es_med`
   pese a tener un tercio de los prompts. Las matrices difieren de forma medible, pero el readout
   no lo nota.

Para el análisis de MCQ conviene usar `lens_chatml_mcq.pt` igual — ya está fiteada, es la
elección en distribución y no cuesta nada. Sus 100 `question_id` de fiteo están en
`/data/jlens/corpus/chatml_mcq_ids_de_fiteo.json` y **hay que excluirlos del análisis**.
Nota: los prompts MCQ tienen mediana 168 tokens y se truncan a 128, así que esta lente no vio el
final del prompt (opciones + sufijo de elicitación). Si el análisis de MCQ lee en la última
posición, refitear con `MAX_SEQ_LEN=256` (~2× el tiempo).

## Fase 2 — qué le hace el SFT al transporte (2026-08-17/18)

Tres lentes de checkpoints fineteados, todas con el **mismo** corpus `es_med` y n=100, para
comparar contra `lens_es_med_n100.pt` y no contra la de 300. 39 min cada una, pesos locales.
`top25` entrenó las capas **24–31** y congeló 0–23 (`train/top25.log:237`).

`compare_lenses.py` contra el BASE, error relativo por capa (mayor = más cambio):

| capa | `v4_1ep` (full) | `top25` | `v4_3ep` (full, 3 ép.) | entrenada en top25 |
|---|---|---|---|---|
| L00 | 0.810 | 0.454 | 0.923 | no |
| L08 | 0.536 | 0.375 | 0.679 | no |
| L16 | 0.346 | 0.281 | 0.466 | no |
| L20 | 0.214 | 0.213 | 0.293 | no |
| L22 | 0.180 | 0.196 | 0.246 | no |
| L24 | 0.155 | 0.171 | 0.212 | **sí** |
| L28 | 0.113 | 0.111 | 0.155 | **sí** |
| L30 | 0.068 | 0.060 | 0.097 | **sí** |
| **media 31 capas** | **0.375** | **0.279** | **0.478** | |

### Barras de error: el estadístico, no la magnitud del ruido

Primero comparé el error relativo contra un "suelo de ruido" heurístico: ≈√2 × el error de una
lente, sacado de mitad-vs-mitad (`convergence_check.py` sobre los shards de `v4_1ep` da 0.326 en
L00, 0.065 en L16, 0.026 en L24, media 0.100). **Era el estimador equivocado, y por un factor de
10–25×.** Ese número mide la *magnitud* del ruido de muestreo —cuánto difieren dos lentes
independientes— y sirve para saber si UNA comparación es real. Pero la incertidumbre del
*estadístico* `err` es muchísimo menor, porque es una norma sobre 16.7 M entradas: los errores
individuales se promedian.

`compare_ci.py` lo estima como corresponde, por **jackknife pareado sobre shards**: la réplica *i*
deja fuera el shard *i* de las tres lentes a la vez, así que el ruido del BASE —común a las dos
comparaciones— se cancela en buena parte.

| capa | L00 | L08 | L16 | L20 | L24 | L28 | L30 |
|---|---|---|---|---|---|---|---|
| SE jackknife de `err` (full) | 0.018 | 0.006 | 0.004 | 0.002 | 0.001 | 0.0007 | 0.0003 |
| heurística anterior (suelo ≈√2×) | 0.46 | 0.19 | 0.092 | 0.057 | 0.037 | 0.016 | 0.008 |

Nótese además que el ruido de muestreo en capas bajas del checkpoint (0.326 en L00) es **mayor**
que en el BASE (0.227): el Jacobiano de las capas tempranas se vuelve más variable tras el SFT.

### Qué se puede afirmar y qué no

1. **Cada checkpoint difiere del BASE muy por encima del ruido.** Las medias (0.279–0.478) están
   2–3.4× por encima del suelo de 0.14. Sólido.
2. **`v4_3ep` cambia más que `v4_1ep` en las 12 capas reportadas, sin excepción.** Los márgenes
   individuales son comparables al ruido, pero 12/12 en la misma dirección es evidencia fuerte por
   consistencia. Más épocas → más cambio en el transporte. Sólido.
3. **El cambio se acumula hacia abajo**, no hacia donde se entrenó: máximo en L00 (0.45–0.92),
   mínimo junto a la salida (0.06–0.10). Cuidado con la predicción ingenua de que entrenar solo
   24–31 mueve solo esas capas: `J_l = E[∏_{k>l} ∂h_k/∂h_{k-1}]`, así que la `J` de una capa baja
   acumula la perturbación de **todos** los bloques de arriba, mientras que `J_30` involucra uno
   solo. Por eso `top25` mueve todas las capas pese a congelar 0–23. Sólido para `v4_1ep` y
   `v4_3ep`; en `top25` el valor de L00 (0.454) queda justo en el suelo de 0.46.
4. **El J-lens localiza el SFT parcial.** Es el resultado más fuerte de la fase. `top25` vs
   `v4_1ep` es una **ablación estricta**: mismo LR (1e-5), corpus, épocas y seq; lo único que cambia
   es el congelamiento (el confound de LR que advertía el README original no se materializó,
   `models/qwen35-9b_v4_top25_1ep/README.md`). Diferencia `full − top25` con jackknife pareado:

   | capa | dif | SE | dif/SE | veredicto |
   |---|---|---|---|---|
   | L00 | +0.356 | 0.021 | **17.0** | full cambia más |
   | L04 | +0.172 | 0.013 | **13.0** | full cambia más |
   | L08 | +0.161 | 0.008 | **21.6** | full cambia más |
   | L12 | +0.101 | 0.005 | **21.2** | full cambia más |
   | L16 | +0.065 | 0.004 | **14.6** | full cambia más |
   | L20 | +0.001 | 0.002 | 0.3 | indistinguible ← cruce |
   | L22 | −0.016 | 0.002 | **−8.7** | top25 cambia más |
   | L24 | −0.017 | 0.002 | **−11.2** | top25 cambia más |
   | L26 | −0.006 | 0.001 | **−4.5** | top25 cambia más |
   | L28 | +0.002 | 0.001 | 2.4 | marginal |
   | L30 | +0.008 | 0.0005 | **15.2** | full cambia más |

   El patrón es exactamente la firma que predecía el experimento: **congelar el 75% inferior
   concentra el cambio del transporte en y justo por debajo de la región que entrena, y deja una
   huella mucho menor en la mitad baja de la red.** El punto de cruce cae en L20, cuatro capas por
   debajo del límite de congelamiento (24), lo que encaja con el argumento de composición: el efecto
   de los bloques entrenados se propaga hacia abajo antes de diluirse.

   **Confirmado a n=300** (16 réplicas, las tres lentes ampliadas): todos los signos se mantienen y
   las magnitudes crecen — L00 z=40.4, L16 z=18.0, L22 z=−12.4, L24 z=−17.0, L30 z=22.8. El cruce
   sigue en L20 (z=1.9, indistinguible).

   El dato fino que aporta n=300: **L28 pasa de marginal a sólido a favor del completo** (z=5.2).
   Así que `top25` no cambia más "por encima del límite" sino en una **banda L22–L26**; de L28 hacia
   arriba vuelve a ganar el SFT completo.

   ### El mecanismo de las dos fuentes, y la anomalía de L30

   `weight_diff.py` refuta la hipótesis obvia sobre L30. Medido en los pesos, **`top25` movió la
   capa 31 un 30% más que el SFT completo** (0.0233 vs 0.0180 de `||ΔW||/||W||`) y aun así su `J_30`
   cambió *menos*. O sea que no es cuestión de cuánto se movieron los pesos.

   La explicación coherente es que el cambio de `J_l` tiene **dos fuentes**:

   - **(a) pesos**: los bloques por encima de `l` cambiaron sus parámetros.
   - **(b) activaciones**: la Jacobiana es una *esperanza sobre el corpus*, y el punto en que se
     evalúa se movió porque cambió la representación que llega a la capa `l`.

   Para `l` alto quedan pocos bloques encima, así que (a) es pequeña y **domina (b)** — y (b) es
   mayor en el SFT completo, donde toda la representación aguas arriba se desplazó. Para `l` bajo
   domina (a), que es donde el completo gana por goleada. La banda L22–L26 es donde se cruzan las
   dos contribuciones.

   Predicción falsable que sale de esto y que los arms `top10`/`top50` permiten comprobar: la
   ventaja del completo en L28–L30 debe **escalar con cuánto cambiaron las capas bajas**, es decir
   full > top50 > top25 > top10, con `top10` (que solo tocó L29–31) dando la menor diferencia de
   todas.

   > **Corrección.** Con la heurística del suelo de ruido concluí que este cruce "no se sostiene
   > todavía". Estaba equivocado por ser **demasiado conservador**: el estimador correcto da SE
   > 10–25× menores y el efecto es masivamente significativo. La lección es que la magnitud del
   > ruido de muestreo no es la barra de error del estadístico.

En la **lectura**, el efecto del SFT es pequeño y va en dos direcciones (MRR):

| capa | BASE | `v4_1ep` | `top25` | `v4_3ep` |
|---|---|---|---|---|
| L08 | 0.200 | 0.200 | 0.254 | 0.185 |
| L16 | 0.268 | 0.278 | 0.295 | **0.200** |
| L24 | 0.709 | 0.700 | 0.702 | 0.696 |
| L28 | 0.910 | 0.933 | 0.925 | 0.941 |

El SFT afila la lectura tardía (L28: 0.910 → 0.93–0.94 en los tres) y el modelo más entrenado la
difumina en capas medias (`v4_3ep` L16 0.200 vs 0.268 del BASE, unas 4 sondas). Márgenes chicos:
ninguno pasa de ~4 sondas de 59, así que tratarlos como hipótesis, no como hallazgos.

## El experimento de MCQ: tres resultados negativos

`mcq_silencioso.py` + `mcq_analiza.py`, sobre 1129 ítems (excluidos los 100 usados para fitear la
lente de chatml). El modelo acierta 987 y falla 141.

**1. No hay consideración silenciosa de la alternativa correcta.** Sobre los 141 ítems fallados, la
recuperación del J-lens va de 17.0% a 24.1% según la capa, y la **tasa base** —responder siempre la
letra más frecuente— es 29.1%. Nunca la supera. La hipótesis principal del experimento no se
sostiene.

**2. El desacuerdo interno-salida sí predice el error, pero no es mérito del J-lens.** Marcando los
ítems donde la lente en la capa `l` discrepa de la respuesta del modelo:

| capa | J-lens: marcados / P(err) / lift | logit lens: marcados / P(err) / lift |
|---|---|---|
| L20 | 416 / 19.0% / 1.52× | 253 / 24.9% / **1.99×** |
| L24 | 215 / 24.7% / 1.97× | 174 / 29.9% / **2.39×** |
| L26 | 179 / 28.5% / 2.28× | 174 / 27.6% / 2.21× |
| L30 | 191 / 30.4% / 2.43× | 178 / 29.8% / 2.38× |

La señal es real y utilizable (2.4× sobre una basal de 12.5%, capturando el 41% de los fallos al
marcar el 17% de los ítems), pero **el logit lens la da igual o mejor**. Es un hallazgo sobre
desacuerdo entre capas intermedias y salida, no sobre el J-lens.

**3. Para leer la letra del MCQ, el logit lens es mejor** (acc 73.6% vs 60.6% en L20). Coherente
con lo que es cada método: leer el token siguiente es justo para lo que sirve el logit lens,
mientras que el J-lens lee disposiciones hacia salida *futura*. El J-lens gana en lectura de
conceptos (ver arriba), no en predicción de la siguiente ficha.

### Los dos controles, y el veredicto

**Control de ventana de fiteo.** La lente de chatml se fiteó con `max_seq_len=128` y los prompts
MCQ tienen mediana 168 tokens, leyéndose en la última posición — fuera de la distribución de fiteo.
Se fiteó `chatml_mcq_256` (`MAX_SEQ_LEN=256 DIM_BATCH=8`; con `dim_batch=16` da OOM, a 256 tokens
la memoria pasa de 49 a 98 GB) y da **lo mismo**: recuperación 17–24.8%, misma degeneración en
L08–L18. No era artefacto de la ventana.

**Control de sonda.** La degeneración persistente apuntaba a que las letras `a`–`e` son la sonda
equivocada: son fichas sin contenido semántico, y el J-lens gana justamente leyendo *conceptos*
(4–12× el logit lens en L08–L18 con las sondas médicas). Se repitió leyendo el **primer token del
texto de cada alternativa** (`--modo contenido`), descartando los ítems donde dos alternativas
comparten primer token — quedan 370 de 1129, porque en medicina las alternativas comparten mucho
prefijo. Resultado: **peor todavía**. Accuracy 17–33% contra una tasa base de 29.5%, recuperación
5–21% contra 26.3%, y lift del detector 0.79–1.07× (sin señal alguna). Idéntico con la lente de 256.

**Veredicto**: el negativo se sostiene bajo dos diseños de sonda y dos ventanas de fiteo. En la
posición de elicitación de un prompt MCQ largo, el J-lens **no codifica linealmente la respuesta**,
ni como letra ni como contenido.

Y eso delimita el método, que es lo útil de un negativo bien controlado. Con sondas cloze cortas la
lente lee de maravilla (MRR 0.71 en L24); con una pregunta de selección múltiple larga, no. La
diferencia plausible: el J-lens lee **lo que el modelo está dispuesto a decir a continuación**, no
lo que va a **elegir de un menú** presentado antes en el prompt. Son cosas distintas y conviene no
confundirlas al diseñar experimentos sobre este método.

Caveat de potencia: los subconjuntos de fallos son chicos (141 ítems en modo letra, 38 en modo
contenido), así que las cifras de *recuperación* tienen barras de error grandes. La accuracy global
sí está bien potenciada y es la que sostiene el veredicto.

## Los cuatro pendientes, cerrados (2026-08-19)

### 1 · Consideración silenciosa en formato cloze — vía prometedora, pregunta abierta

`cloze_silencioso.py` quita **todas las alternativas** del ítem y deja el caso clínico terminado en
su frase de arranque, de modo que el modelo continúa en vez de elegir. Las alternativas siguen
siendo el conjunto de candidatas (por el primer token de su texto) pero el modelo ya no las ha visto.

**El control invalidó la primera lectura.** La salida real del modelo saca **28.6%** en esa tarea
contra una tasa base de **29.2%** — al azar — mientras el mismo modelo saca 89.6% en formato MCQ.
O sea que puntuar por el primer token del texto de la alternativa **no funciona tras un enunciado
cloze**: la continuación natural del modelo no es ese token. Sin este control se habría reportado un
segundo falso negativo.

Restringiendo a los **105 ítems donde la métrica sí es válida** (la salida del modelo rankea primera
la correcta; tasa base 34.3%), el J-lens **sí recupera el concepto**, y supera al logit lens:

| capa | acc J-lens | acc logit |
|---|---|---|
| L16 | 37.1% | 34.3% |
| L22 | 41.0% | 37.1% |
| L24 | **41.0%** | 29.5% |
| L26 | **48.6%** | 39.0% |
| L28 | **66.7%** | 44.8% |
| L30 | 83.8% | 75.2% |

Es coherente con el MRR 0.70 de las sondas médicas: **en formato cloze la lente lee**, algo que el
formato MCQ nunca consiguió. De esos 105, el modelo falla el MCQ en **10**; en ellos el J-lens
acierta 5/10 en L24, 7/10 en L28, 9/10 en L30. Sugerente, pero **no concluyente por dos razones**:
n=10, y el subconjunto está seleccionado por la salida, así que las capas altas son buenas *por
construcción* (a L31 es 100% por definición). Las capas informativas son las lejanas a la salida,
donde los márgenes sobre la base de 34.3% son de uno o dos ítems.

**El cuello de botella es el techo de la métrica**: solo 105 de 367 ítems la admiten, y solo 10 de
esos son fallos. Para tener potencia habría que **escribir** ítems cloze cuya respuesta sea un
sustantivo distintivo por construcción, como `sondas.json`, en vez de derivarlos de alternativas de
examen que a menudo son acciones («Solicitar…», «Iniciar…»).

### 2 · Mecanismo de dos fuentes — confirmado ordinalmente, sin cierre cuantitativo

La predicción **se confirma en L28**: la ventaja del SFT completo se ordena +0.0048 (top50) >
+0.0023 (top25) > −0.0246 (top10), con z de 12.9 / 2.4 / −29.7. **En L30 no se cumple.**

Se midieron además las dos fuentes por separado. El desplazamiento de activaciones
(`||h_arm − h_BASE||/||h_BASE||`, medio sobre 8 casos) confirma los límites de congelamiento **al
dígito**:

| capa | top10 | top25 | top50 | full |
|---|---|---|---|---|
| L12 | 0.0000 | 0.0000 | 0.0000 | 0.2843 |
| L16 | 0.0000 | 0.0000 | **0.1910** | 0.3692 |
| L22 | 0.0000 | 0.0000 | 0.4196 | 0.4681 |
| L24 | 0.0000 | **0.1699** | 0.4082 | 0.4490 |
| L30 | **0.4398** | 0.5270 | 0.3789 | 0.4429 |

Pero **el cierre cuantitativo falló**: ajustar `err` a partir de los pesos de los bloques de arriba
y del desplazamiento de activaciones da R² negativo en forma aditiva y 0.12 en log-log (n=32, 4 arms
× 8 capas). La variable dominante es la **profundidad** —cuántos bloques se componen por encima de
la capa— y una media de ΔW no la captura. Queda como mecanismo con apoyo direccional, no como
modelo.

### 3 · Más sondas — hecho

59 → 102 → **124 validadas** (150 candidatas, 26 descartadas por colisión de primer token o por no
saberlas el modelo). Azar de la métrica discriminativa: **0.8%**.

### 4 · Dosis-respuesta en la lectura — refutada

Los cinco arms, cada uno con su lente `es_med`. MRR del J-lens:

| capa | BASE | top10 | top25 | top50 | full |
|---|---|---|---|---|---|
| L08 | 0.175 | 0.230 | 0.213 | 0.203 | 0.176 |
| L16 | 0.223 | 0.261 | 0.266 | 0.275 | 0.242 |
| L20 | 0.391 | 0.378 | 0.366 | 0.397 | 0.362 |
| L24 | 0.702 | 0.695 | 0.718 | 0.728 | 0.726 |
| L28 | 0.921 | 0.921 | 0.926 | 0.932 | 0.938 |
| L30 | 0.985 | 0.985 | 0.985 | 0.990 | 0.990 |

**No hay degradación monótona: la curva es plana.** Las diferencias son de 0.01–0.05 MRR, es decir
uno a cinco ítems de 100 — ruido. Y es un resultado con contenido: el transporte cambió
enormemente (`err` 0.28–0.48, z de hasta 40) y sin embargo **su calidad como lectura de conceptos
médicos no cambió**. «El transporte cambió mucho» no implica «la representación de conceptos se
degradó», y conviene no sobreleer el resultado de localización en esa dirección.

## Pendiente

1. **Cerrar el punto 4 de arriba**: ampliar `lens_es_med` de `v4_1ep` y `top25` a ~400 prompts
   (`SHARD_SUFFIX`, ~2 h cada una) para bajar el suelo de comparación por debajo del cruce
   observado. Es el experimento con más valor para el paper de los que quedan: *¿el SFT parcial
   concentra el cambio del transporte en las capas que entrena?*
2. **El experimento estrella, ya desbloqueado**: ¿el modelo "considera" en silencio la alternativa
   correcta antes de verbalizar una incorrecta? Sobre el set MCQ, con `lens_chatml_mcq.pt`,
   excluyendo los 100 `question_id` de fiteo, cruzado con la elicitación y la entropía semántica que
   ya existen en `shared/uq/`. Ojo el caveat de `max_seq_len=128` si se lee en la última posición.
3. **¿Existe J-space en un modelo híbrido?** Nadie lo ha mostrado sobre atención lineal /
   Gated DeltaNet; todas las lentes publicadas son de decoders densos. Los resultados de L08–L18
   (J-lens 4–12× el logit lens) son el material de partida.
4. **Más sondas.** 59 dan ±1.7 puntos y ya bastaron para corregir dos conclusiones erróneas, pero
   las diferencias entre checkpoints son de 2–4 sondas. Con ~200 sondas se podrían afirmar. Es
   trabajo de escritura, no de GPU: agregar a `sondas.json` y correr `check_sondas.py --fix`.
5. `top10` y `top50` no tienen ni repo HF ni checkpoint local; si se quieren en la serie de
   dosis-respuesta hay que localizarlos primero.
6. Separar idioma de dominio con un cuarto corpus de fiteo.
