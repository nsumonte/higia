# Resumen de la tanda P1, tareas T5–T9 (14–16 de octubre de 2026)

Este documento resume las entradas §GRPO-20 a §GRPO-24 de `BITACORA.md`. La
tanda P1 ponía a prueba los cuatro hallazgos fuertes del paper: el lens
trilingüe, el costo causal de razonar en español, el merging y la columna
NUBes. Los detalles, los hashes completos y las salvedades están en la
BITACORA, y la versión larga en el Apéndice C de `HISTORIA.md`. Las salidas
quedaron en las DGX Spark, en `~/higia_runs/t5/` … `~/higia_runs/t9/`, con un
entregable `.md` por tarea.

**Entorno común.** Dos DGX Spark: spark-60c3 (octopus) y spark-cfea (pegasus),
con GB10, vLLM 0.31.0 y el arnés `cdd58ed` sin modificar. Los checkpoints se
identifican por el sha256 de los pesos. Cada salida se contó contra el número de
líneas esperado. Una celda sin medir es «--», nunca 0.

| tarea | Pregunta | Entrada | Veredicto | Respuesta en una línea |
|---|---|---|---|---|
| T7 | ¿El costo de razonar en español se replica fuera de EUNACOM? | §GRPO-20 | **blindado** | Sí, y es mayor: −5.0 pts en MedQA-es para qwen_grpo (p = 1.5e-6). No es un efecto de terminación. |
| T5 | ¿Qué queda del lens trilingüe con targets limpios? | §GRPO-21 | **recalificar** | Las lecturas cualitativas se sostienen, pero las cifras cambian: el mapeo del exp. 5 metía en los buckets las letras A–E y el espacio. |
| T6 | ¿El truncamiento a 1024 tokens sesga el lens? | §GRPO-22 | **recalificar** | El razonamiento no cambia (Δ ≤ 1.8). Lo que cambia es el alcance: el exp. 5 midió solo razonamiento, y la respuesta final es en español. |
| T8 | ¿α = 0.3 es el mejor merge de WiSE-FT? | §GRPO-23 | **corregir** | No. La accuracy es una meseta hasta α = 0.8, y d08 tiene NLL 1.30 contra 3.26 de d03. |
| T9 | ¿La columna NUBes es estable? | §GRPO-24 | **blindado** | El ranking y el «+0.165» se sostienen en 5 órdenes. El 0.6035 puntual es una corrida alta (la media es 0.589 ± 0.009). |

**ALERTA.** T5, T6 y T8 cambian cifras o frases que pueden estar en main.tex.
No se encontró main.tex en ninguno de los nodos, así que no se verificó qué
texto concreto cambia.

---

## T7 — Prefill del razonamiento en MedQA-es (§GRPO-20)

**Diseño.** Las condiciones son las del exp. 4, aplicadas a
`medqa_es_original_formatted.json` completo (n = 1041):

- **A:** libre.
- **B:** prefill «Analicemos este caso paso a paso.»
- **C:** prefill «Let's analyze this case step by step.»

Configuración: greedy, `native`, `max_new 4096`.

| modelo | A | B | C | B − A (p) | C − B (p) | NLL A / B | think es en B | escape en B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen_grpo` | 0.8646 | 0.8146 | 0.8655 | −0.0500 (1.5e-6) | +0.0509 (5.9e-6) | 2.59 / 4.09 | 99.4 % | 2.0 % |
| `control` | 0.8742 | 0.8367 | 0.8732 | −0.0375 (2.7e-4) | +0.0365 (2.9e-4) | 1.99 / 2.84 | 87.0 % | 21.1 % |

En el exp. 4 (EUNACOM) las caídas eran −0.0195 y −0.0236.

**Control de terminación.** B termina más que A. Aun así, si se toman solo las
preguntas que terminaron en ambas condiciones, la caída se mantiene:

- `qwen_grpo`: 0.939 → 0.910, con 28/5 discordantes (p = 6.6e-5).
- `control`: 0.980 → 0.966, con 8/0 discordantes (p = 0.008).

**Frase para el paper.** «Forzar el razonamiento en español reduce la exactitud
también en MedQA-es (n = 1041): −5,0 puntos en el modelo GRPO y −3,8 en el
control (McNemar p < 0,001 en ambos), con un efecto mayor que en EUNACOM.
Retomar el razonamiento en inglés anula la caída, y esta persiste al
restringirse a las respuestas que terminaron en ambas condiciones.»

## T5 — Lens trilingüe con targets limpios (§GRPO-21)

**El problema.** `logit_lens_v2.load_targets_as_token_ids` agrega a cada bucket
el primer token de cada variante de la palabra, aunque sea un fragmento. Con
eso, los buckets del exp. 5 quedaban así:

- **es / en:** contenían las letras A–E de las alternativas y palabras
  funcionales. Los ids dominantes eran « de», « la», « the», « of» y «mente».
- **zh:** contenía el espacio (id 220), que se llevaba el 61–92 % de la masa
  del bucket.

**Targets v2.** Se armaron desde Wikidata (ítems con MeSH, etiqueta y alias en
es/en/zh), filtrados por las ramas clínicas del árbol MeSH 2026 de NLM.

- **Criterio:** solo ids que sean una palabra completa de un token, sin
  cognados ni ids compartidos (es∩en∩zh = ∅).
- **Resultado:** Qwen tiene 69 pares (99 / 159 / 54 ids). Llama tiene 16
  pares (26 / 46 / 8 ids).
- **Código:** `uq/t5/`, con el generador, los JSON con campo `provenance` y
  `t5_config.yaml` con los hashes.

**Control.** El lens se volvió a correr sobre las mismas generaciones del exp. 5
(1229 preguntas × 6 checkpoints), con los conjuntos v2, «viejo1» (los pares del
exp. 5 sin fragmentos) y «viejo» (el exp. 5 tal cual). «viejo» reproduce el
exp. 5 con |Δ| = 0.000.

| lectura | exp. 5 | v2 | veredicto |
|---|---|---|---|
| (a) control ≡ qwen_grpo | ±0.4 | |Δ| máx 0.12 / 0.40 / 0.03 | blindado |
| (b) el SFT de Llama baja el inglés de la banda 0.75–1 | 27.2 → 13.3 (grpo 13.4) | **18.2 → 5.2** (grpo 5.7) | la dirección se sostiene; la cifra cambia |
| (c) llama_grpo: 13.4 contra 8.0 publicado | — | viejo1 9.8 · v2 5.7 | 3.6 de los 5.4 pts de diferencia eran fragmentos del mapeo |
| Qwen: inglés de la banda 0.75–1 (base / control / grpo) | 43.3 / 50.0 / 49.9 | 55.8 / 65.9 / 65.9 | el inglés domina todavía más |
| Qwen: español en la salida | 24–27 | 7.9–9.3 | ⅔ eran letras de alternativas y fragmentos |
| bucket zh | 0.1–4.0, «no interpretable» | ≤ 0.2 en los entrenados; 1.8 en el Qwen base | casi vacío; el SFT lo elimina |

**Chequeo de frecuencia.** El criterio literal («ningún id > 1 % del bucket»)
no se puede cumplir con buckets de 8 a 159 ids, porque incluso un reparto
uniforme lo supera. Se reemplazó por dos verificaciones:

1. El id dominante debe ser una palabra clínica. Lo es: « trauma», « pain»,
   «疼痛».
2. Las conclusiones deben resistir quitar el top-1 y los top-3 ids de cada
   bucket. Las resisten.

**Limitación.** En Llama, « trauma» se lleva el 33–52 % del bucket es. Por eso
sus cifras absolutas son frágiles; los contrastes entre sus tres checkpoints
no.

## T6 — Truncamiento del lens (§GRPO-22)

**Diseño.** 100 preguntas (seed 20261014) y los 3 checkpoints Qwen.

- **Comparación:** el lens v2 sobre la generación de 1024 tokens del exp. 5
  contra el lens sobre una generación nueva de 4096.
- **Descomposición:** la generación de 4096 se cortó en `</think>` y en sus
  primeros 1024 tokens. El tramo de la respuesta se obtuvo por resta.

**Banda 0.75–1.00 con v2, es / en (×100):**

| | 1024 (exp. 5) | 4096 · primeros 1024 | 4096 · solo think | 4096 · respuesta | 4096 completo |
|---|---|---|---|---|---|
| `base` | 4.7 / 54.2 | 5.1 / 52.8 | 5.7 / 50.7 | 23.9 / 25.6 | 8.2 / 47.4 |
| `control` | 5.4 / 64.2 | 5.5 / 64.0 | 6.1 / 62.7 | 32.1 / 34.3 | 9.9 / 58.6 |
| `qwen_grpo` | 5.2 / 66.2 | 5.3 / 65.0 | 4.8 / 64.5 | 32.2 / 35.3 | 10.1 / 58.8 |

**Regla de la spec (|Δ| > 2): recalificar.** El |Δ| máximo es 7.4, pero el
cambio es de composición:

- **El exp. 5 midió solo razonamiento.** `</think>` cae en el token ~1500–1650,
  así que a 1024 tokens casi ninguna generación termina (1–3 de 100). A 4096
  terminan 73–93 de 100.
- **El razonamiento no cambia.** Dentro de él la diferencia es ≤ 1.8 en los
  entrenados; en base es 3.5.
- **No es divergencia entre corridas.** Los primeros 1024 tokens de la corrida
  nueva dan lo mismo que el exp. 5 (≤ 1.4).

**Cambio para el texto.** «Inglés en capas profundas» vale **durante el
razonamiento**. En la respuesta, el español pesa en las capas profundas tanto
como el inglés.

## T8 — Barrido de α de WiSE-FT (§GRPO-23)

**Diseño.** θ = α·base + (1 − α)·v9, con la receta de d03, que se reproduce
byte a byte (`d86b9c91…`). Se evaluó en el EUNACOM original con 5 órdenes de
alternativas: S0 canónico más S1–S4.

| α | modelo | acc (5 órdenes) | majvote | NLL | ECE | terminación |
|---:|---|---:|---:|---:|---:|---:|
| 0.0 | `v9` (A.2) | 0.8631 ± 0.0042 | -- | 3.196 | 0.133 | 0.945 |
| 0.3 | `d03` | 0.8693 ± 0.0059 | 0.8779 | 3.256 | 0.128 | 0.965 |
| 0.6 | `d06` | 0.8638 ± 0.0058 | 0.8747 | 2.268 | 0.135 | 0.972 |
| 0.7 | `d07` | 0.8627 ± 0.0036 | 0.8747 | 1.693 | 0.134 | 0.967 |
| 0.8 | `d08` | 0.8672 ± 0.0049 | 0.8828 | 1.303 | 0.128 | 0.957 |
| 1.0 | `base` (A.2) | 0.8259 | -- | 0.693 | 0.099 | 0.780 |

**Puente con A.2.** d03 en GB10 da 0.8693, contra 0.8700 publicado.

**d03 contra d08.** No se distinguen en accuracy: Δ = −0.0021, IC95 [−0.0088,
+0.0050], McNemar en S0 p = 0.34. d08 tiene 2.5 veces menos NLL.

**Lectura.**

- La accuracy es plana hasta α = 0.8.
- La NLL baja de forma monótona con α.
- El ECE no se mueve: el merge corrige la confianza extrema de los errores, no
  la calibración por bins.

**Conclusión de merging: corregir.** α = 0.3 no es un óptimo, y si se considera
la NLL, d08 domina a d03. «El merge no mejora la NLL» es cierto a α = 0.3, pero
falso a α ≥ 0.6.

**noto y G-NLL.** El criterio para correrlos (NLL < 1.0 con acc ≥ 0.86) no lo
cumple ningún merge. Queda propuesto probar α = 0.9.

## T9 — Varianza de NUBes (§GRPO-24)

**Diseño.** 5 órdenes de presentación de las 1500 frases. Todo lo demás queda
fijo: arnés, variante de prompt 1 y greedy.

**El arnés no es determinista entre órdenes.** La salida cambia en:

- ~11 % de las frases en qwen_grpo y d03;
- ~21 % en control;
- ~1.6 % en medgemma27.

La causa probable, no verificada, es la composición del lote de vLLM. El ± de
A.6 (±0.16–0.33) venía de otra fuente: 3 redacciones del prompt.

| modelo | publicado | 5 órdenes (F1 macro negado/incierto) | media ± sd |
|---|---:|---|---:|
| `qwen_grpo` | 0.6035 | 0.585, 0.575, 0.596, 0.598, 0.590 | **0.589 ± 0.009** |
| `d03` | 0.5530 | 0.547, 0.529, 0.548, 0.545, 0.528 | 0.540 ± 0.010 |
| `control` | 0.4384 | 0.427, 0.428, 0.454, 0.397, 0.413 | 0.424 ± 0.021 |
| `medgemma27` | 0.3586 | 0.355 ×5 | 0.355 ± 0.000 |

**Diferencias apareadas por orden.** Las tres son positivas en los 5 órdenes, y
los rangos de los modelos no se solapan:

| contraste | media ± sd | mínimo |
|---|---:|---:|
| RL − control | **+0.165 ± 0.025** | +0.142 |
| RL − d03 | +0.049 ± 0.009 | |
| d03 − control | +0.116 ± 0.021 | |

**Frases a suavizar.**

- **Tabla 5:** usar 0.589 ± 0.009 en lugar de 0.6035, y las medias en el resto
  de la columna.
- **«RL mejora NUBes +0.165»:** se mantiene, con ± 0.025.

---

## Correcciones para el texto

1. **Lens (§9.7, Apéndice B, main.tex).**
   - Reemplazar las cifras por las de v2: Llama 18.2 → 5.2 en lugar de
     27.2 → 13.3; español en la salida de Qwen 8–9 en lugar de 24–27.
   - Acotar «inglés en capas profundas» a «durante el razonamiento».
   - El bucket zh queda interpretado: casi vacío.
2. **Merging.** No presentar α = 0.3 como óptimo. Reportar la curva y, si
   importa la NLL, considerar d08.
3. **NUBes.** Reportar las medias de 5 órdenes con su ±. El +0.165 se mantiene.
4. **Costo causal.** Agregar el resultado de MedQA-es como segunda replicación.

## Pendientes

- Encontrar main.tex para verificar las frases concretas.
- Decidir si se corre α = 0.9 y, si pasa el criterio, noto y G-NLL.
- Push de los commits locales.
