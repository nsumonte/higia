# Tabla S2 — Los nueve experimentos para explicar el daño del SFT

Fuente: HISTORIA §8 (tabla y «Nota de corrección (30-sep-2026)»), con diseño y n
recuperados de §3.5, §4.3, §4.4, §7.1, A.2 y A.6. Columna BITACORA: `docs/BITACORA.md`.
Convención: «--» = no registrado en las fuentes (nunca significa 0).

**Marco tras la corrección del 30-sep-2026.** El daño de referencia (−1,72) se
midió contra una corrida archivada como «base» que era otra corrida de `control`
(0.8804). Contra el base genuino (0.8259), v9 queda **+3,7 arriba**, no −1,7
abajo: lo que estos experimentos explican es por qué v7/v9 quedan **por debajo
de `control`** (0.8766±0.0048), no del base. Según HISTORIA, los ocho descartes
que comparan checkpoints distintos bajo el mismo arnés siguen en pie; la fila
«la receta» cambia de veredicto.

| # | hipótesis | diseño | n | resultado | veredicto | entrada BITACORA |
|---|---|---|---|---|---|---|
| 1 | Longitud del razonamiento | Presupuesto en dos direcciones (§7.1): *techo* (dar al base el presupuesto corto del SFT) y *piso* (forzar al SFT a razonar más, mecanismo de s1); comparación con la longitud del profesor 27B | -- [a] | Techo: no mejora al base. Piso: sí mueve al SFT. El profesor 27B gana razonando menos: p50 649 tokens vs 1 768 del 9B | Descartada | -- [b] |
| 2 | Idioma | -- [c] | -- [c] | −1,0 punto, p=0.75 | Descartado | -- [d] |
| 3 | Truncación del base | Re-evaluación del base con `max_new` amplio y con 5 semillas (motivada por §3.5: 26,5 % de respuestas del base cortadas por `max_new=4096`; 5,6 % con EOS en el quintil más difícil) | 5 semillas; valor de `max_new` amplio: -- [e] | Sin cifra de resultado registrada más allá del veredicto [e] | Descartada dos veces [e] | -- [f] |
| 4 | Sesgo de clave | Barajado por ítem con semilla derivada del índice (§4.4); las fuentes traen la clave cargada (PeruMedQA: E 10,9 % vs 20 % de las demás) | -- [g] | Sin efecto (sin cifra registrada) | Corregido, sin efecto | -- [h] |
| 5 | Desajuste prosa↔MCQ | `v4_limpio` (118 451 registros, prosa de abstracts PubMed) vs `v5` (124 685 = v4 + 9 487 MCQ con CoT on-policy) (§4.3) | Corpus: 118 451 vs 124 685; n de evaluación: -- [i] | v5: +7,5 puntos sobre v4-full | **Real pero insuficiente** | -- [j] |
| 6 | Conocimiento de PubMed | `eval_incorpus`: preguntas generadas desde los abstracts que entraron al corpus (§8, A.6) | 5 394 preguntas | Accuracy: v7 0.8517, d03 0.8526, base 0.8602 | **No se aprendió** (motivó sacar PubMed de v9) | -- [k] |
| 7 | Calidad del profesor | `v9` (133 470 registros = v4 + 18 272 MCQ destilados del Qwen3.8-27B, sin PubMed) vs `control` on-policy (41 545); EUNACOM con 5 barajados (A.2) | 27B: n=1; v9 y `control`: n=5 barajados | Profesor 27B 0.9015 (2,5 pts mejor); alumno v9 0.8631±0.0042, **peor** que `control` 0.8766±0.0048; v9 tiene la peor NLL de A.2 (3.196) [l] | Descartada | §GRPO-7.6 (solo como limitación en las fichas HF); §GRPO-4.8 (27B 0.9015) [m] |
| 8 | Variabilidad por semilla | Desviación de la accuracy entre 5 barajados de alternativas en EUNACOM (A.2) | 5 barajados | σ≈0.005 (filas SFT/merge de A.2: 0.0033–0.0051) [n] | Acotada | -- [o] |
| 9 | La receta | `control` (41 545 registros, on-policy puro, sin conocimiento nuevo) frente al daño total de referencia | `control`: 5 barajados; «base» de referencia: -- [p] | **Corregido:** los −0,37 son la diferencia entre dos corridas del **mismo checkpoint** (0.8804 vs 0.8766±0.0048): una cota del ruido entre corridas, no un coste de la receta. Original: «−0,37 de −1,72» [p] | **Corregido: no medido como coste** (cota de ruido). Original: «real pero menor» | -- [q] |

## Notas

- **[a]** HISTORIA §7.1 no registra el n de los experimentos techo/piso ni el conjunto sobre el que se midieron los p50 (649 / 1 768). Tampoco se registra a qué corrida del 9B corresponde el 1 768; BITACORA §GRPO-5 da p50 de 1 732 (base) y 1 803 (`control`), ninguno igual a 1 768.
- **[b]** Sin entrada en BITACORA; está en HISTORIA §7.1 y §8.
- **[c]** HISTORIA §8 solo registra «−1,0 punto, p=0.75»; ni el contraste (qué se comparó con qué), ni el conjunto, ni el n están escritos en HISTORIA. No confundir con el prefill de razonamiento en español de §GRPO-13 / Apéndice C.3 (otro contraste, posterior): allí forzar el razonamiento en español **sí** cuesta en `control` −2,4 puntos en EUNACOM (n=1 229, p=0.002) y −3,8 en MedQA-es (n=1 041, p=2,7·10⁻⁴). El veredicto «descartado» de §8 se refiere al experimento de §8 y no se ha reconciliado en HISTORIA con C.3.
- **[d]** Sin entrada en BITACORA para el experimento de §8; está en HISTORIA §8. Relacionados pero distintos: §GRPO-13 y §GRPO-20.
- **[e]** HISTORIA §8 registra «descartada dos veces: con `max_new` amplio y con 5 semillas», sin el valor de `max_new` ni la accuracy resultante. Riesgo no resuelto: la única medición del «base» con 5 semillas que aparece en las fuentes es 0.8804±0.0044 (BITACORA §GRPO-4.1) / 0.8804±0.0040 (A.2 antes de la errata), que es justamente la corrida de `control` mal etiquetada. Si la segunda refutación usó esa corrida, no evalúa al base genuino. La nota del 30-sep da los descartes como en pie; no se puede verificar desde las fuentes.
- **[f]** Sin entrada en BITACORA; está en HISTORIA §3.5 y §8. BITACORA §6 mide un efecto de truncación distinto (bucle de `## Final Response` en el top25, no el base): 51 respuestas recalculadas, 0 cambian de letra.
- **[g]** HISTORIA §4.4 y §8 no registran n ni el tamaño del efecto (solo «sin efecto»).
- **[h]** Sin entrada en BITACORA; está en HISTORIA §4.4 y §8. BITACORA §GRPO-4.7 trata la semilla derivada del índice en el pool de RL (otro uso de la misma convención).
- **[i]** HISTORIA §4.3/§8 no registran el n de evaluación ni las accuracies de v4/v5 de las que sale el +7,5. Compara dos checkpoints entre sí: la errata no la afecta.
- **[j]** Sin entrada en BITACORA; está en HISTORIA §4.3 y §8.
- **[k]** Sin entrada en BITACORA; está en HISTORIA §4.3, §8 y A.6. La fe de erratas mantiene explícitamente el `incorpus` del base (0.8602): no está afectado por el mal etiquetado. `control` y v9: «--» en A.6 (no medidos).
- **[l]** HISTORIA no indica contra qué está medido el «2,5 pts mejor»; 0.9015 − 0.8766 (`control`) es consistente con esa cifra. El alumno es «peor» respecto de `control`; contra el base genuino (0.8259), v9 queda +3,7 arriba (nota del 30-sep). El veredicto (descartada) sigue en pie porque compara checkpoints entrenados bajo el mismo arnés.
- **[m]** BITACORA §GRPO-4.8 compara el 27B (0.9015) con «0.8804 del base»; ese 0.8804 es la corrida de `control` mal etiquetada (fe de erratas del 30-sep).
- **[n]** Desviaciones de A.2: `control` 0.0048, `eu_v7` 0.0047, v9 0.0042, d03 0.0033, d04 0.0051, d05 0.0049. La desviación del base genuino bajo este protocolo está **pendiente de recomputar** (A.2); el 0.0040 que figuraba era de la corrida de `control` mal etiquetada. El σ≈0.005 sigue siendo consistente con las filas SFT/merge. Posterior (Apéndice C.4, GB10, 5 órdenes): 0.0036–0.0059.
- **[o]** Sin entrada en BITACORA para el experimento de §8; está en HISTORIA §8 y A.2. Relacionada: §GRPO-17 (dos corridas greedy del mismo modelo en el mismo GB10 difieren −1,5 puntos en n=200, 6 flips).
- **[p]** Cifra original: «la receta explica −0,37 de −1,72 del daño» (HISTORIA §4.3, §8). Ambas cifras se calcularon contra el «base» mal etiquetado (0.8804, otra corrida de `control`). La nota del 30-sep reinterpreta los −0,37 como cota de ruido entre corridas; HISTORIA no da un coste corregido de la receta contra el base genuino, por lo que esa cifra es «--».
- **[q]** Sin entrada en BITACORA para el experimento; está en HISTORIA §4.3 y §8. Relacionada: §GRPO-5 (elección de `control` como init de GRPO).

Ninguno de los nueve experimentos tiene entrada en la primera parte de BITACORA (§1–§10, construcción de la suite de variantes).
