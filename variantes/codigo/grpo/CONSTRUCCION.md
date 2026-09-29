# Cómo se construyó el sistema de GRPO, del dato al trainer

Narrativa de construcción, en el orden en que se hizo, con las mediciones que
justifican cada decisión. Los hallazgos sueltos y su cronología están en
`../BITACORA.md` §GRPO-1 a §GRPO-4; esto es la vista de conjunto.

Contexto: partimos de un hallazgo ya establecido del proyecto — el SFT completo
sobre un base fuerte (Qwen3.5-9B, 0.8804 en EUNACOM) degrada accuracy,
multiplica la NLL ×4.6 y destruye la señal de incertidumbre barata. El objetivo
del RL con recompensa verificable es arreglar la conducta sin repetir ese daño.

---

## 0. El mapa

```
FUENTES                FILTROS                    ARTEFACTOS
──────────────         ─────────────────          ──────────────────
mcq_limpio     ─┐      contaminación (hash        catalogo.jsonl   22 866
mcq_peru_train  │      + Jaccard) contra          dificultad.jsonl 22 866
mcq_noto_train  ├───►  TODO el arnés         ───► pool_v1.jsonl    15 913
mcq_v6_limpio   │                                 base_letras      11 113
UltraMedical ×2 │      dificultad medida          heldout          (multiformato)
MedXpertQA-es  ─┘      con el ckpt de partida

                       ┌── rewards_grpo.py  (8 componentes, 100 % local)
pool ──► run_grpo.py ──┼── tripwires        (4 señales, 3 avisan, 1 detiene)
                       └── canarios.sh      (puertas en los pasos 100 y 200)
```

---

## 1. El dato: de qué se puede aprender sin arruinar la medición

### 1.1 Lo que había, y el agujero que apareció

Los corpus grandes del SFT (`corpus_v5/v7/v9/control.json`) ya no están en
disco, así que el pool se arma desde los MCQ intermedios. Fuentes permitidas:
HEAD-QA (12 381), PeruMedQA 2018-2020 (3 134), el set NOTA balanceado (1 600) y
los MCQ de PubMed (2 600). CasiMedicos se excluye por `fuente`: sus 622 textos
son los de CasiMedicos-Arg, que se evalúa.

Al escribir el filtro de no-solapamiento apareció lo que no se buscaba:

```
CareQA · 5 567 preguntas
  enunciado normalizado idéntico a HEAD-QA        4 413   79.3 % de CareQA
  + conjunto de opciones idéntico                 4 276   76.8 %
  + misma respuesta correcta (por texto)          4 272   76.7 %
```

**El 76.8 % de CareQA está literalmente dentro de HEAD-QA**, que es fuente del
corpus SFT. `DATASETS.md` §5 afirmaba `0 / 6 693`: la comprobación se había
hecho contra 6 693 items de HEAD-QA en vez de los 12 381 que realmente
alimentaron el corpus. Se verificó el subconjunto equivocado.

Consecuencia: CareQA deja de ser «el único benchmark clínico verdaderamente
limpio», y la única victoria limpia que el proyecto se apuntaba (`control`
0.8980 vs base 0.8770, σ≈0.002) pasa a ser compatible con memorización.

**Matiz que hay que hacer explícito, no dejar implícito.** El §1.4 mide que
`control` acierta 0.8280 en HEAD-QA contra 0.8322 de mediana en el resto de
fuentes: brecha −0.004. Es decir, **no rinde mejor donde se entrenó**, lo que
sugiere que la memorización literal es débil. Eso no salva a CareQA como
benchmark limpio —el solape literal es innegable y el número deja de medir
generalización— pero sí acota cuánto de los +2.1 puntos puede atribuirse a
memorización. El argumento hay que hacerlo con el dato delante.

**Propagación pendiente, fuera del alcance de este documento.** La victoria de
`control` aparece en el paper y en la presentación, y el criterio de éxito 6 del
brief de GRPO usa CareQA como vara limpia. Lo que habría que editar: mover
CareQA a la categoría de HEAD-QA en la tabla de contaminación de `DATASETS.md`
§6, reescribir su §5 y §2, y sustituir la vara de generalización por
**PeruMedQA-2022** (nativo, split temporal, sigue limpio) más la suite
traducida. Esos ficheros no se han tocado.

### 1.2 Reponer la vara de generalización

No existe ningún examen médico latinoamericano de tamaño útil publicado — se
buscó. Lo que hay en español nativo son 265 y 466 ítems, y un tercer conjunto
que resultó ser imágenes. La vía fue traducir.

La comprobación cruzada se pudo hacer porque **HEAD-QA tiene versión inglesa
paralela** (`EleutherAI/headqa`, 6 765 en/es alineados): se mapea es→en y se
compara el candidato inglés contra los enunciados ingleses de los HEAD-QA que
están dentro del corpus. Cubre el 54 % de la fuente.

| candidato | n | opciones | solape |
|---|---:|---:|---|
| `bigbio/med_qa` en_source test | 1 273 | 5 | **0** |
| `mkieffer/Medbullets` op5 | 308 | 5 | **0** |
| `TsinghuaC3I/MedXpertQA` Text | 2 450 | 10 → 5 (recortado) | **0** |
| `openlifescienceai/medmcqa` val | 4 183 | 4 | 10 (genéricos) |

**El cross-check cubre el 54 % de HEAD-QA.** `EleutherAI/headqa` trae 6 765
ítems paralelos y nuestra fuente tiene 12 381; los «0 solape» de la tabla están
verificados sobre poco más de la mitad. El resto no es verificable
literalmente sin traducir la fuente entera.

**MedXpertQA está en los dos lados de la pared, y por eso lleva split.**
`grpo/split_medxpertqa.py` lo parte con semilla derivada del ítem (estable entre
corridas, y el script se niega a partir sobre lo ya partido), deja respaldo
fechado del original y **verifica disjunción por hash antes de escribir nada**:

```
ENTRENAMIENTO   999 (52.2 %)  ->  data/mcq_medxpertqa_es.json
ARNÉS           914 (47.8 %)  ->  prompts/medxpertqa_es_original_formatted.json
intersección por hash de enunciado: 0
error estándar del benchmark a p=0.5: ±1.7 puntos
```

Verificado también que **ningún** conjunto del arnés tiene un solo ítem en el
pool: MedQA-es 0/1041, Medbullets-es 0/230, MedXpertQA-es 0/914, EUNACOM 0/1229,
CareQA 0/5567, PeruMedQA-2022 0/1076. MedQA y Medbullets no tocan el pool en
absoluto: van enteros al arnés.

### 1.3 La traducción, y por qué valida la traducción y no la medicina

`translate_bench.py`. La tentación era validar como se validan las variantes del
pool: que un panel responda la versión española y aceptar si acierta el gold.
**Para esto está mal**: MedXpertQA está diseñado para que los modelos fallen, así
que exigir que el panel acierte rechazaría las traducciones *buenas* por ser
preguntas difíciles — y el sesgo no sería aleatorio, se quedaría con lo fácil.

Se valida fidelidad en dos capas:

1. **Determinista y gratis**: claves de opciones preservadas, ningún campo
   vacío, **todos los números del original presentes** (las viñetas van llenas
   de edades y valores de laboratorio, y perder «3.5 mg/dL» rompe el ítem aunque
   suene perfecto), idioma español por el detector local, razón de longitud.
2. **Consenso de fidelidad** ≥2/3 sobre original vs traducción.

El traductor se eligió por **coste por ítem medido**, no por precio de lista:

| modelo | ok | $/1k ítems | s/ítem |
|---|---:|---:|---:|
| **amazon/nova-micro-v1** | 10/10 | **$0.05** | **1.3** |
| mistral-small-24b | 10/10 | $0.05 | 14.6 |
| qwen-2.5-72b | 10/10 | $0.07 | 10.6 |
| openai/gpt-oss-20b | 6/10 | $0.22 | 35.0 |
| qwen3.7-flash | 4/10 | $0.39 | 29.4 |

`qwen3.7-flash` cuesta $0.030/M tokens —de los más baratos de la lista— y sale
**8× más caro por ítem**, porque razona de más y quema salida.

Resultado: 10 618 ítems aceptados de 12 031, ~$2. Conservan el 82 % (MedQA),
78 % (MedXpertQA) y 75 % (Medbullets) del original: **eso es un sesgo de
selección** hacia lo que se traduce limpio, y los valores absolutos no son
comparables con los publicados en inglés.

### 1.4 Dificultad: medir antes de componer

Antes de decidir qué entra al pool se midió qué acierta ya el checkpoint de
partida, por elicitación directa sobre las 22 866 fuentes limpias:

**UltraMedical entra traducido, no en inglés.** `um_textbook` (3 738) y
`um_evol` (3 696) son el 25.1 % del pool y salen de `TsinghuaC3I/UltraMedical`,
que es un corpus en inglés; se tradujeron con el mismo pipeline y la misma
validación de fidelidad de dos capas que los benchmarks
(`translate_bench.py --dataset um_textbook|um_evol`, aceptación 93.4 % y 92.4 %).
Verificado sobre muestra de 300 por fuente: **100 % en español**. Un cuarto del
pool en inglés habría chocado de frente con la recompensa de idioma y con el
objetivo de despliegue.

De UltraMedical se dejó fuera PubMedQA (88 688 ítems) a propósito: nuestro
`incorpus` —fichero del arnés— y `mcq_v6_limpio` salen de abstracts PubMed, y
UltraMedical no publica DOI ni PMID, así que el solape a nivel de artículo **no
es verificable con lo que hay**. Aceptarlo sin medirlo sería repetir el error de
CareQA.

| fuente | n | accuracy | triviales |
|---|---:|---:|---:|
| um_evol | 3 692 | 0.8995 | 80.4 % |
| um_textbook | 3 737 | 0.8871 | 76.9 % |
| v6_pubmed | 2 598 | 0.8322 | 71.2 % |
| headqa | 7 762 | 0.8280 | 69.7 % |
| perumedqa | 3 082 | 0.7171 | 53.6 % |
| noto_balanceado | 1 001 | 0.6274 | 41.2 % |
| **medxpertqa** | 994 | **0.3089** | **13.2 %** |

Dos lecturas, y una desmiente una hipótesis:

- **HEAD-QA no está memorizada.** 0.8280 contra 0.8322 de mediana del resto:
  brecha −0.004, pese a que `control` se entrenó on-policy sobre ella. El pool
  era genuinamente fácil, no estaba contaminado.
- **UltraMedical es lo más fácil que hay.** Se añadió por diversidad de estilo
  y eso lo cumple, pero como fuente de gradiente es la peor del pool.

**El filtro duro habría sido peor que el problema.** Quitar el 66.9 % de
triviales dejaba 7 575 ítems, insuficientes; y sobre todo, el arnés no es
difícil (`control` saca 0.8766 en EUNACOM) y el Brier premia declarar confianza
alta cuando se acierta. Un pool sin ítems que el modelo domina no tiene con qué
enseñarle a estar seguro cuando debe, y el empujón neto sería hacia la
infraconfianza — el lado contrario de la calibración que se quiere reparar.
Se **capa** al 35 % en vez de eliminar.

### 1.5 El pool

```
15 913 registros

tipo       mcq 69.8 % · short 10.1 % · vf 10.1 % · cloze 9.9 %
variante   original 75.3 % · shuffle 6.3 % · paraphrase 5.0 %
           counterfactual 5.0 % · noto 4.2 % · noto_distractor 4.2 %
fuente     headqa 38.7 % · perumedqa 16.1 % · um_textbook 13.0 %
           um_evol 12.1 % · v6_pubmed 10.0 % · medxpertqa 7.3 % · noto 2.7 %

abstención permitida  15.0 % del bloque MCQ estándar
NOTA correcta          0.30 % del bloque estándar  (EUNACOM está en ~0.3 %)
multiformato           1 615 hechos, todos en ≥2 formatos, con fact_id compartido
```

La proporción de NOTA se fija **explícitamente**: dejada al muestreo daba cero
positivos, porque las fuentes traen el sesgo al revés (PeruMedQA: 4 004
preguntas con NOTA, correcta en 1).

Las variantes `paraphrase` y `counterfactual` se generan con **Qwen3.8-27B en
local** (0.9015 en EUNACOM contra 0.8804 del base) mezclando un 25 % por
OpenRouter para que un solo generador no imprima su estilo en las 7 200
variantes. Cada variante lleva registrado qué modelo la generó.

Dos correcciones que multiplicaron el rendimiento:

| | antes | ahora |
|---|---:|---:|
| paraphrase | 77.6 % | **97.1 %** |
| counterfactual | 8 % | **56.6 %** |

La primera: el generador barato producía counterfactuals que el panel rechazaba.
La segunda, conceptual: **el filtro de dificultad no debe aplicarse a las
variantes**. Ese filtro mide la dificultad del ítem *original*, y un
counterfactual cambia el caso. Además, romper una pregunta que el modelo acierta
con los ojos cerrados es exactamente la prueba de si razona sobre el caso o
reconoce el patrón; hacerlo sobre un ítem que ya falla no prueba nada y encima
el panel no puede validarlo.

---

## 2. La recompensa

`rewards_grpo.py`, ocho componentes, 100 % local y determinista, sin una sola
llamada de red en el loop. Smoke sin GPU con 16 comprobaciones.

| # | componente | qué hace |
|---|---|---|
| 1 | corrección | +1 según el verificador del formato (letra / texto / V-F / cloze) |
| 2 | abstención | +t (0.4) por `NS`, solo si `allow_abstain` |
| 3 | Brier verbalizado | −(q − 1{correcto})² sobre la confianza declarada |
| 4 | idioma | bonus si la prosa está en español; castiga solo evidencia dominante |
| 5 | formato | bonus por cerrar el canal y emitir veredicto parseable |
| 6 | presupuesto | penalización lineal **solo sobre el exceso** |
| 7 | ancla | log π_base(letra elegida) — ver abajo |
| 8 | consistencia | bonus AND cuando dos formatos del mismo `fact_id` aciertan |

### 2.1 El ancla no puede ser una KL de grupo

La formulación obvia —KL(π_θ ‖ π_base) sobre las letras, estimada con las G
rollouts— **aporta gradiente cero**: en GRPO la ventaja se centra dentro del
grupo, y una KL calculada sobre la distribución empírica del grupo es un escalar
por grupo, que se cancela al centrar.

**Segundo descarte, y esto estuvo implementado así y era un error.**
`r_ancla(i) = log π_base(letra_i | x)` varía entre hermanos, sí, pero su media
sobre el grupo es −[KL(π_θ‖π_base) + H(π_θ)], así que maximizarla minimiza la KL
**y también la entropía**. No es un bonus anti-colapso —así estaba documentado—
sino una penalización de entropía: el término es lineal en π_θ, luego su óptimo
aislado es una delta sobre el argmax del base. Anclaba a la *decisión* del base,
no a su *distribución*, que es lo contrario de lo que pide la motivación de
WiSE-FT; y competía con el tripwire de colapso.

Comprobado numéricamente con π_base = .55/.25/.12/.05/.03:

| π_θ | E[log π_base] | E[log π_base − log π_θ] |
|---|---:|---:|
| π_θ = π_base | −1.1848 | **0.0000** |
| delta en el argmax del base | **−0.5978** | −0.5978 |
| uniforme | −2.1213 | −0.5119 |

**Lo que se usa.** Restar el logprob de la propia política cancela H(π_θ) exacto:

```
r_ancla(i) = log π_base(a_i) − log π̂_θ(a_i)        media = −KL(π_θ ‖ π_base)
```

`π̂_θ` es la distribución **empírica** de letras dentro de las G rollouts del
prompt. El logprob real de la política no llega a la reward function de TRL —
vLLM lo produce y `vllm_importance_sampling_correction` lo transporta
internamente, pero la firma solo recibe texto y columnas, y además la letra sale
de parsear `Respuesta: X`, no de un token identificable. El plug-in con G=8 es
sesgado (resolución 1/8, la KL plug-in subestima) pero el signo y la dirección
del gradiente son correctos, y las letras raras reciben un `−log π̂` mayor, que
es el empuje anti-colapso que la versión anterior afirmaba tener y no tenía.
Si TRL llega a exponer el logprob real, sustituirlo es una línea.

Hay una prueba de regresión en el smoke que fija la propiedad: un grupo
colapsado en el argmax del base puntúa **por debajo** de uno que reproduce su
distribución (−0.0149 vs −0.0018).

La distribución del base se precomputa offline y **apunta siempre al base**,
nunca al checkpoint de inicio: el base es el único modelo del proyecto con la
calibración intacta (NLL 0.693 frente a 1.7-3.2).

### 2.2 El detector de idioma, validado contra terreno independiente

Heurística local por palabras funcionales — el vocabulario clínico es cognado y
no discrimina. Contrastado con las trazas reales de `../eval_out`:

| modelo | detector | §35 midió |
|---|---:|---:|
| base | 0.0 % | 0 % |
| control | 0.0 % | 0 % |
| d03 | 99.8 % | 99.1 % |
| v9 | 100.0 % | 99.6 % |

Reproduce los cuatro. De paso confirma que **Run 1 necesita `--prefill`**.

### 2.3 La consistencia no se disparaba nunca

`batch/pares_consistencia = 0` en el primer smoke. Con 128 prompts muestreados
de 15 130, la esperanza de que dos hermanos del mismo `fact_id` caigan en el
mismo lote es **0.34**. El componente existía y estaba muerto.

Arreglo: barajar por **unidades** (un registro suelto, o el grupo entero de un
`fact_id`) manteniendo los hermanos contiguos, con `shuffle_dataset=False`.
Medido: **13.69 pares por lote**.

---

## 3. El trainer

`run_grpo.py` + `launch_grpo.sh`. TRL `GRPOTrainer`, DeepSpeed ZeRO-2,
**full-parameter siempre**, incluido el smoke.

### 3.1 Detección de capacidades, no suposiciones

Los estabilizadores DAPO existen con nombres distintos —o no existen— según la
versión de TRL. El script inspecciona los campos reales de `GRPOConfig`, aplica
los que hay y **aborta** si falta alguno crítico. Un estabilizador que se pide y
no se aplica es peor que no pedirlo: el run sale igual y el diagnóstico parte de
una premisa falsa.

TRL 1.12 los tiene todos: `epsilon_high` (clip-higher 0.28), `beta=0` (sin KL
genérica, el ancla la reemplaza), `loss_type="dr_grpo"` a nivel de token,
`importance_sampling_level="token"`, `vllm_importance_sampling_correction`,
`mask_truncated_completions`. **No trae dynamic sampling de DAPO**: queda
anotado como el siguiente margen.

### 3.2 Lo que se midió antes de comprometer GPU

**Colocado vs servidor**, porque el brief exigía elegir por datos:

| modo | s/paso | h por run |
|---|---:|---:|
| **colocado** | **520** | **57.8** |
| servidor (4 vLLM + 4 training) | 630 | 70.0 |

La hipótesis era que la caché KV pequeña del colocado era el cuello de botella.
Falsa: pesa más perder la mitad de las GPUs de entrenamiento y sincronizar
pesos por red cada paso.

**El presupuesto de generación no se puede recortar.** La distribución de think
de `control` sobre EUNACOM está **censurada en el techo** (p90 = p95 = p99 =
4096); con 2560 se truncaría el 32.6 % de las trazas.

**Aritmética del batch.** `per_device_train_batch_size = G` daba OOM: el
vocabulario de Qwen3.5 son ~248k tokens, así que el tensor de logits de
`selective_log_softmax` es `per_device × 4096 × 248k` ≈ 16 GB en bf16 y otro
tanto en fp32. Bajado a 2 por dispositivo, compensando con acumulación. Y la
fórmula anterior daba 16 prompts/paso en vez de los 128 configurados.

### 3.3 Las dos puertas: la foto y la curva

El 0.85 de cierre de `</think>` se había puesto como **condición de largada**.
Es un error de lectura: el brief lo define como tripwire de parseo **tras el
step 30**. Un checkpoint que razona largo empieza por debajo del umbral por
definición.

| pieza | criterio |
|---|---|
| puerta de largada | aborta solo bajo 0.70; entre 0.70 y 0.85 lanza con aviso |
| tripwire de cierre | step 60: si media(últimos 20) ≤ media(primeros 20)+0.02 y < 0.85 → DETIENE |
| escalada | relanzar con 5120/6144 desde el último checkpoint (`--reanudar auto`) |

Cuesta ~8.7 h averiguarlo contra 22 h por run de asumirlo.

### 3.4 Tripwires (T4)

Tres avisan, uno detiene. Solo rank 0 los evalúa: con los 8 ranks escribiendo el
mismo JSONL, una racha de 30 steps se habría disparado a los 4 reales.

| señal | umbral | acción |
|---|---|---|
| acuerdo intra-grupo | > 0.95, 30 steps | WARNING colapso |
| abstención **injustificada** | > 0.15, 30 steps | WARNING reward hacking |
| tasa de parseo | < 0.85 tras el step 30 | WARNING |
| tasa de cierre | plana en el step 60 | **DETENER** + escalada |
| recompensa media | decreciente 50 steps | **DETENER** + volcado |

«Injustificada» = abstiene en grupos donde la mayoría de los hermanos acertó. La
abstención bruta se loguea sin umbral: abstenerse en grupos divididos es el
comportamiento deseado.

### 3.5 Canarios de generación abierta

El pool es 69.8 % elegir-letra. `v7` enseñó lo que eso le hace a la generación
abierta: **DisTEMIST 0.492 → 0.156 (−68 %)** mientras el accuracy en EUNACOM
apenas caía 1.1 puntos. El accuracy no detecta ese daño.

El run se parte en segmentos —0→100, puerta, 100→200, puerta, 200→400— y entre
medias corren DisTEMIST y NUBes contra un baseline tomado sobre el checkpoint de
partida. Si la caída relativa supera el 25 %, el run se detiene.

Limitación honesta: los canarios **detectan**, no previenen. Si saltan en el
paso 100, se habrán gastado 100 pasos. Es el intercambio elegido a cambio de
llegar antes a un primer resultado; la alternativa era construir T6 (QA abierto
con claims atómicos sobre MedQuad + ChatDoctor) antes de empezar.

---

## 4. Efecto del rediseño, medido

| | pool inicial | pool final |
|---|---:|---:|
| grupos colapsados | 0.812 | **0.438** |
| accuracy del batch | 0.969 | 0.523 |
| pares de consistencia por lote | 0 | **13.69** |
| think medio | 1 129 | 2 030 |

Más del doble de grupos aportan gradiente.

---

## 5. El patrón que más costó

Casi todos los fallos de la construcción **produjeron resultados plausibles en
vez de errores**:

- El cortacircuitos del generador construyó un pool con `counterfactual` 0/800
  sin quejarse.
- Una lista blanca de claves de config dejó pasar `warmup_ratio`, que no existe
  en TRL 1.12; los 8 procesos murieron al arrancar.
- La semilla derivada de la *posición en la lista* en vez del ítem hizo que el
  pool acumulara 24 152 registros en vez de 16 000 — y, peor, permitía que un
  hecho reservado para evaluación pasara a entrenamiento al reconstruir.
- `flash-linear-attention` ausente dejaba un paso del optimizer sin terminar en
  14 minutos, avisando solo con un *«esto es correcto pero más lento»*.
- La recompensa de consistencia estaba escrita, era correcta, y nunca se
  ejecutaba.

Ninguno era sutil. Todos se vieron tarde porque algo siguió adelante cuando
debía haberse detenido. Por eso cada uno terminó convertido en un abort
explícito, y por eso el pipeline prefiere negarse a producir un artefacto antes
que producir uno que parezca correcto.
