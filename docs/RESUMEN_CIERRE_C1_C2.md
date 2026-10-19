# Tanda de cierre — C1 (α = 0.9) y C2 (deriva MCQ)

16-oct-2026 · nodos octopus (spark-60c3) y pegasus (spark-cfea)
- **Arnés.** `eval_vllm.py` `a05569a6…` @cdd58ed, sin modificar.
- **BITACORA.** §GRPO-25 (C2) y §GRPO-26 (C1).
- **Entregables.** `~/higia_runs/c1/c1_alpha09.md` y `~/higia_runs/c2/c2_deriva_mcq.md`.

---

## C1 — WiSE-FT con α = 0.9 (`d09`)

### Qué se hizo
1. **Construcción.** `d09` = 0.9·base + 0.1·v9, con la receta de T8, la que reprodujo d03 byte a byte:
   - `merge_ckpts.py --metodo promedio --modelos base:0.9 v9:0.1 --donante v9`, luego `ckpt_para_vllm.py --base base`;
   - pesos sha256 `585da3ecad09591fb162e802cd67a492bde0621ef863416642074d59004d4b3e`, verificado en los dos nodos y agregado a `t8/merges/sha256.txt`;
   - base `704bfea6…`, v9 `0bdf100d…`.
2. **Evaluación con el protocolo T8.** EUNACOM original, greedy, `native`, `max_new 4096`, 5 órdenes de alternativas:
   - órdenes: S0 canónico y S1–S4 de `make_shuffled_variants` seeds 01–04;
   - reparto: S0–S2 en pegasus y S3–S4 en octopus;
   - integridad: 5 × 1229 líneas.
3. **Criterio de la spec: acc ≥ 0.86 y NLL < 1.0.** Se cumplió, así que se corrió la rama condicional:
   - **noto pareado.** `eval_vllm.py` sobre `preguntas_noto_formatted.json` (`b9e170d1…`), apareado con el S0 de d09 por `parent_numero`.
   - **G-NLL AUROC.** Pipeline `uq/exp5/exp5_lens.py` (`39cb9634…`) gen + lens sin modificar: greedy vLLM, `max_new 1024`, seq_logprobs con HF teacher-forcing. La métrica usa la definición de `compute_uq.py`: −Σ logprob de la sección `final_response`.
   - **Entropía semántica, K=10.** `uq/se_gen.py`: T=0.6, top-p 0.9, `max_new 1024`, seed de muestreo = índice de la semilla. Cada semilla usa su baraja `questions_seed00..09`; las 00–04 son idénticas byte a byte a las de T8.
4. **Validación del cálculo de G-NLL.** Sobre los pkl del cluster del base reproduce exactamente el **0.6844** publicado.
5. **Puente al GB10, sin cómputo nuevo.** Con los pkl de exp5 en el mismo pipeline salen base 0.7176, control 0.6180 y qwen_grpo 0.6645. Pasar de cluster a GB10 mueve la métrica ±0.04, sin signo fijo.

### Curva final de α
α = peso del base.

| α | modelo | fuente | acc (media ± sd) | majvote | NLL | ECE | Brier | terminación |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 0.0 | v9 | A.2 publicado | 0.8631 ± 0.0042 | -- | 3.196 | 0.133 | 0.2672 | 0.945 |
| 0.3 | d03 | GB10 (T8) | 0.8693 ± 0.0059 | 0.8779 | 3.256 | 0.128 | 0.2577 | 0.965 |
| 0.6 | d06 | GB10 (T8) | 0.8638 ± 0.0058 | 0.8747 | 2.268 | 0.135 | 0.2700 | 0.972 |
| 0.7 | d07 | GB10 (T8) | 0.8627 ± 0.0036 | 0.8747 | 1.693 | 0.134 | 0.2692 | 0.967 |
| 0.8 | d08 | GB10 (T8) | 0.8672 ± 0.0049 | 0.8828 | 1.303 | 0.128 | 0.2585 | 0.957 |
| **0.9** | **d09** | **GB10 (C1)** | **0.8747 ± 0.0069** | **0.8869** | **0.958** | **0.114** | **0.2365** | 0.864 |
| 1.0 | base | A.2 publicado | 0.8259 | -- | 0.693 | 0.099 | 0.2178 | 0.780 |

`--` = sin medir con este protocolo.

### Resultados de la rama condicional

**noto**

| | original | noto | Δ | pierde / gana | McNemar | ECE noto | terminación noto |
|---|---:|---:|---:|---:|---:|---:|---:|
| d09 | 0.8714 | 0.6021 | −0.269 | 352 / 21 | p ≈ 1e-78 | 0.352 | 0.510 |

Referencias publicadas, del cluster:

| modelo | noto | Δ |
|---|---:|---:|
| base | 0.5412 | −0.285 |
| v9 | 0.5647 | −0.296 |
| d03 | 0.5826 | −0.286 |
| control | 0.5899 | −0.275 |
| qwen_grpo | 0.6827 | −0.203 |

d09 tiene el mismo déficit que el resto; su nivel es el más alto de los modelos SFT.

**G-NLL AUROC.** Mismo pipeline GB10 y mismas 1229 preguntas. Los Δ son apareados, con bootstrap de 2000 remuestreos (seed 0).

| modelo | AUROC | Δ d09 − modelo (IC95) |
|---|---:|---|
| **d09** | **0.7037** (IC95 0.663–0.747) | |
| base | 0.7176 | −0.014 (−0.063 … +0.035) |
| qwen_grpo | 0.6645 | +0.039 (−0.008 … +0.086) |
| control | 0.6180 | +0.086 (+0.034 … +0.137) |

**Entropía semántica**

| K | SE AUROC | SE ECE | SE Brier | majvote |
|---:|---:|---:|---:|---:|
| 10 | 0.7595 | 0.0316 | 0.0934 | 0.8877 |
| 4 | 0.7206 | 0.0445 | 0.1045 | 0.8820 |

Para la entropía semántica no hay puente al GB10: el base no se corrió con este pipeline.

### Veredicto
**⚠ ALERTA: G-NLL de d09 = 0.704 > 0.65.**
- **Robustez.** El IC completo queda sobre el umbral, y en el mismo pipeline d09 no se distingue del base. Ni el peor corrimiento cluster→GB10 que observé (+0.033) lo baja de 0.65.
- **Tabla 3 y discusión de incertidumbre.** «El SFT destruye la señal barata» pasa a ser «el SFT la destruye; WiSE-FT con α = 0.9 la recupera al nivel del base conservando la accuracy del SFT».
- **Candidato a checkpoint principal.** d09 es el mejor punto de la curva en acc, majvote, NLL, ECE y Brier. Su costo es la terminación: 0.864.

**Frase propuesta para el paper:**
> Weight-space interpolation toward the base model recovers what fine-tuning breaks: at α = 0.9, accuracy is 0.875 ± 0.007 over five option orders (base 0.826, SFT 0.863), NLL drops from 3.20 to 0.96, and the single-pass G-NLL AUROC returns to base level (0.704 vs 0.718 for the base under the same pipeline; paired Δ −0.014, 95 % CI −0.063 to +0.035), whereas SFT checkpoints sit at 0.51–0.62. The deficit on none-of-the-above items persists (−26.9 points).

---

## C2 — Deriva MCQ entre GB10 y A100

### Qué se hizo
- **Datos.** No hubo cómputo en GPU. El par que pide la spec ya existía en T3 (§GRPO-17).
  - Muestra: 200 preguntas de EUNACOM original, seed 20261013 (`muestra200_qids.json`, `7cca6c54…`).
  - Modelo: `control` (`6a7edbd8…`).
  - GB10: `control_gb10_200.jsonl` (`52c74c85…`).
  - A100: corrida archivada de A.4 (`higia-grpo-resultados@a171a83`).
  - Control de ruido: una segunda corrida GB10 (exp. 4).
- **Lo nuevo.** `c2_margen.py` agrega el margen de elicitación en logits: log p(top1) − log p(top2), con piso 5e-6.

### Resultados
| comparación (n = 200) | Δ acc | flips (solo-x / solo-y) | McNemar p | Δ NLL | margen de los flips |
|---|---:|---:|---:|---:|---|
| A100 → GB10 | −0.010 | 8 (4 / 2) | 0.69 | +0.092 | 2.6–12.2 |
| A100 → GB10 (exp. 4) | +0.005 | 8 (3 / 4) | 1.00 | −0.046 | 2.6–12.2 |
| GB10 → GB10 | −0.015 | 6 (4 / 1) | 0.38 | +0.138 | 9.6–12.2 |

- **Los flips no están en márgenes chicos.** Todos superan los 2.6 logits, mientras que solo el 0.5 % de las preguntas sin flip tiene margen < 2.
- **Ningún flip conserva el texto.** El razonamiento greedy diverge.
- **Hardware vs. corrida.** La deriva entre hardware no se distingue de la deriva entre dos corridas en el mismo GB10.
- **ALERTA (|Δ| > 0.01): no se dispara.** |Δ| = 0.010 queda justo en el umbral. La fila base de la Tabla 2 no se re-mide en A100.

**Frase para Methods** (reemplaza el TODO):
> Cross-hardware drift on elicitation accuracy is −1.0 points over n = 200 paired questions (8 answer flips, McNemar p = 0.69; +0.5 points over all 1,229 questions). Flips are not concentrated at small elicitation margins (all ≥ 2.6 logits); they arise from divergent greedy reasoning traces, and two runs on the same GB10 differ by as much (−1.5 points, 6 flips).

---

## Cierre

- **BITACORA.** Entradas §GRPO-25 (C2) y §GRPO-26 (C1), con rutas, hashes y seeds.
- **Push.** `origin/main` `cdd58ed..fa82690`, 11 commits.
  - Incluye `uq/t5/` (`construir_targets_v2.py`, `targets_v2_{qwen,llama}.json`), el material que main.tex promete como liberado.
  - El diff se revisó: no contiene tokens ni correo.
- **main.tex.** No está en los nodos ni en el remoto, así que se citan frases en lugar de líneas. Lo que cambia:
  - la Tabla 3 y la discusión de incertidumbre, por la ALERTA de C1;
  - el TODO de Methods sobre la deriva, por la frase de C2;
  - la sección de merging, que ahora usa la curva completa de α.

### Estado final: lo que queda abierto
1. **Decidir si d09 es el checkpoint principal.** Es una decisión de autoría. Si se adopta, hay que medir d09 en el resto de las tablas: condiciones A.4/A.5, MCQ traducidos, NUBes y A.6.
2. **Opcional.** Correr el base con K=10 en el GB10 para comparar directamente la entropía semántica de d09 (unas 6 h en los dos nodos).
3. **Textos sin cerrar:**
   - `RESUMEN_EXPERIMENTOS_1-5.md`, `5-9.md` y este archivo siguen sin commitear;
   - §B.1 de HISTORIA no tiene un puntero al Apéndice C.

Si no se adopta d09 como principal, **el cómputo del paper queda cerrado**.

---

## Archivos

- **`~/higia_runs/c1/`**
  - scripts: `c1.sh`, `c1_rama.sh`, `c1_analiza.py`, `c1_rama_analiza.py`;
  - entregable y resumen: `c1_alpha09.md`, `c1_resumen.json`;
  - salidas del protocolo T8: `salida/d09__euS{0..4}.jsonl`;
  - rama condicional: `uq/salida/d09__noto.jsonl`, `uq/d09_greedy/`, `uq/se/seed00..09.jsonl`, `uq/variants/qwen/`;
  - G-NLL y resumen de la rama: `uq/c1_rama.json`, `uq/gnll_puente.py`, `uq/gnll_pareado.py`, `uq/gnll_pareado.json`.
- **`~/higia_runs/c2/`:** `c2_margen.py`, `c2_resumen.json`, `c2_deriva_mcq.md`.
- **Pesos:** `~/higia_runs/modelos/d09`, en los dos nodos.
