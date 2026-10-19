# Tabla S1 — Protocolo por tanda de evaluación

Fuentes: `docs/BITACORA.md` (GRPO-6 a GRPO-8 en formato viejo; §GRPO-9 a §GRPO-26),
`HISTORIA.md` (§5, §6.6, §7, §10, §12, Apéndice A y Apéndice C) y los `.meta`, `.sh`,
`.log` y `.md` de `~/higia_runs/<tarea>/`.
Convención: «--» = **no registrado en las fuentes** (nunca significa 0). Cada «--»
lleva una nota numerada que dice qué falta.

Hardware: **A100** = cluster 8×A100 del proyecto (no se registra nodo); **GB10** =
DGX Spark, nodos **octopus** (spark-60c3) y **pegasus** (spark-cfea), vLLM 0.31.0.
El arnés de las Spark es `eval_vllm.py` @cdd58ed (sha256 `a05569a6…`) salvo donde se
indique otro script. «greedy, sin K» = una sola pasada greedy sin barajados; las
semillas de *muestreo de preguntas* (T3, T6, C2) no son barajados de alternativas y
se indican aparte.

| tanda | fecha | hardware (A100/GB10, nodo) | arnés commit | K y seeds de barajado | max_new | modelos × conjuntos | entrada BITACORA (o HISTORIA) |
|---|---|---|---|---|---|---|---|
| UQ 2025 (K=10) | --¹ | A100 (cluster)² | --³ | K=10 muestreadas (T=0.6, top-p 0.9), cada una con su baraja, + 1 greedy; seeds --⁴ | --⁵ | 19 modelos (bases y SFT 2025 de Qwen3.5-9B, Llama-3.1-8B, Qwen1.5-MoE, Salamandra-7B) × EUNACOM original (1229) | HISTORIA §5, A.1 (sin entrada BITACORA) |
| UQ GRPO (K=4) + probe publicado | --⁶ | A100 (cluster)² | --³ | K=4 muestreadas (T=0.6, top-p 0.9), cada una con su baraja, + 1 greedy; seeds --⁴ | 1024⁷ | `qwen_grpo`, `llama_grpo` × EUNACOM original (1229); el probe/logit lens publicado sale de los pkl del greedy | GRPO-7.3, GRPO-7.4; HISTORIA A.1, §9.7–9.8 |
| UQ de `control` (A.1-bis) | 29-sep-2026 (10 h 19 min) | A100 (cluster)² | --³ | K=4, «los mismos K=4 barajados» que `qwen_grpo`, + 1 greedy; seeds --⁴ | --⁸ | `control` × EUNACOM original (1229) | HISTORIA A.1-bis (sin entrada BITACORA) |
| Calibración con 5 barajados (A.2) | --⁹ | A100 (cluster)² | --³ | 5 barajados euS1–euS5 en 7 modelos; n=1 en 4 (`q27b`, `wise03`, `wise05`, `wise07`); seeds --⁹ | --⁹ | 11 modelos × EUNACOM original (1229) | HISTORIA A.2, §7.3 (sin entrada BITACORA) |
| Matriz de 6 condiciones del SFT (A.5) | --¹⁰ | A100 (cluster)² | --³ | --¹⁰ | --¹⁰ | base, `control`, `d03`, `v7`, `v9` × 6 condiciones EUNACOM (1229/1228) | HISTORIA §6.6, A.5 (BITACORA la cita como «§34», que no existe en ese archivo)¹⁰ |
| Generación abierta y no-MCQ (A.6 original) | --¹¹ | A100 (cluster)² | --³ | greedy, sin K; NUBes: ± sobre 3 redacciones del prompt¹¹ | sin presupuesto 8192 NER / 6144 NUBes; con presupuesto `--think_budget 2048 --respuesta_max 4096`¹¹ | base, `control`, `d03`, `v7`, `v9` × DisTEMIST (250), CasiMedicos-Arg, NUBes, `incorpus` (no todas las celdas medidas) | HISTORIA A.6, §7.4 (sin entrada BITACORA) |
| Evaluación del Run 1 de GRPO (`control` → `qwen_grpo`) | --¹² | A100 (8×A100, la misma máquina del entrenamiento) | --³ (`eval_grpo.sh`, corregido el 16-sep-2026) | --¹² | --¹² | 14 checkpoints × EUNACOM original; `final`, `checkpoint-200`, `checkpoint-100` × batería larga (6 condiciones, medqa_es, medbullets_es, medxpertqa_es, peru22, careqa, held-out multiformato de 523); canarios DisTEMIST/NUBes en los pasos 0/100/200 | GRPO-6 |
| Las 4 corridas de GRPO × 11 conjuntos (A.3) | --¹³ | A100 (cluster)² | --³ | greedy, sin K | Qwen 4096; Llama --¹³ | `control`, `qwen_grpo`, `llama_v2`, `llama_grpo` × 11 conjuntos (6 condiciones EUNACOM, medqa_es, medbullets_es, medxpertqa_es, peru22, careqa) | GRPO-7.2; HISTORIA A.3, §9.6 |
| Modelos externos en MCQ (A.4) | --¹⁴ | A100 (cluster)² | --³ | greedy, sin K | --¹⁴ | 15 externos × 10 conjuntos (6 condiciones, peru22, medqa_es, medbullets_es, medxpertqa_es; `meditron7` sin medqa_es ni medxpertqa_es) | GRPO-8; HISTORIA §10, A.4 |
| Externos en generación abierta (A.6-bis) | 29/30-sep-2026 (FIN_ABIERTA 01:14 del 30-sep; `openbio8` y `med42_8` rehechos el 30-sep) | A100 (cluster)² | @cdd58ed¹⁵ | greedy, sin K | 8192 NER / 6144 NUBes (recortado en `med42_8` y `openbio8` por `max_position_embeddings`=8192) | 9 modelos × DisTEMIST, SympTEMIST, DrugTEMIST (250 c/u) + NUBes (1500) | §GRPO-9; HISTORIA A.6-bis |
| exp. 1 — inits de GRPO en generación abierta | 06/07-oct-2026 | GB10: octopus (`control` NER y NUBes 0/2; `qwen_grpo`), pegasus (`llama_v2`, `llama_grpo`; `control` NUBes 1/2) | `eval_ner_clinico.py` (`99761cc0…`) y `eval_nubes.py` (`b12f08b5…`) @cdd58ed | greedy, sin K | 8192 NER / 6144 NUBes | `control`, `llama_v2` (+ `qwen_grpo`, `llama_grpo` re-medidos como control de entorno) × DisTEMIST, SympTEMIST, DrugTEMIST (250) + NUBes (1500) | §GRPO-10 |
| exp. 2 — SFT propios en generación abierta | 07-oct-2026 (controles con presupuesto `exp2/tb`: base 11-oct, `eu_v7` 13-oct) | GB10: octopus (base), pegasus (`d03`, `eu_v7`, `v9`) | `eval_ner_clinico.py` / `eval_nubes.py` @cdd58ed | greedy, sin K | 8192 NER / 6144 NUBes (controles `tb`: `--think_budget 2048`) | base, `d03`, `eu_v7`, `v9` × DisTEMIST, SympTEMIST, DrugTEMIST (250) + NUBes (1500) | §GRPO-11 |
| exp. 3 — base genuino en los traducidos | 11-oct-2026 | GB10: octopus + pegasus (2 shards round-robin) | @cdd58ed¹⁶ | greedy, sin K | 4096 | base × medqa_es (1041), medbullets_es (230), medxpertqa_es (914) | §GRPO-12 |
| exp. 4 — prefill del razonamiento en EUNACOM | 12-oct-2026 | GB10: octopus (`qwen_grpo`; `control` 0/2), pegasus (`llama_grpo`; `control` 1/2) | @cdd58ed | greedy, sin K (IC bootstrap 2000 réplicas, seed 0) | Qwen 4096 (`native`); Llama 3072 (`markdown`) | `qwen_grpo`, `control`, `llama_grpo` × EUNACOM original (1229) × 3 condiciones (A libre, B es, C en) | §GRPO-13 |
| exp. 5 — logit lens trilingüe | 12-oct 18:30 → 13-oct 10:13, 2026 | GB10: octopus (3 Qwen), pegasus (3 Llama) | @cdd58ed (`exp5_config.yaml`; `logit_lens_v2.py` y `probe_layerwise.py` sin modificar) | greedy, sin K | 1024 | base, `control`, `qwen_grpo`, `llama31_instruct`, `llama_v2`, `llama_grpo` × EUNACOM original (1229) | §GRPO-14 |
| T2 — JSON válido v2 (re-parseo) | 13-oct-2026 | --¹⁷ (sin generación) | `parse_json_v2.py` @7cb0d72; `eval_ner_clinico.py` @cdd58ed sin tocar | no aplica (re-parseo de salidas greedy) | 8192 heredado de las generaciones NER | 15 modelos (9 de A.6-bis + 4 de exp. 2 + 2 de exp. 1) × DisTEMIST, SympTEMIST, DrugTEMIST | §GRPO-15 |
| T3 — deriva GB10/A100 en MCQ | 13-oct-2026 (12:07–12:27) | GB10: octopus | @cdd58ed¹⁶ | greedy, sin K (muestra de 200 preguntas con seed 20261013; no es barajado) | 4096 | `control` × EUNACOM original (n=200), contra la corrida A100 archivada y la GB10 del exp. 4 | §GRPO-17 |
| T1 — ablación de régimen (presupuesto) | 13-oct-2026 | GB10: octopus (`qwen_grpo`, `medgemma27`; con* de `medgemma27`), pegasus (`med42_8`, `huatuo8`; con* de `qwen_grpo`, `med42_8`, `huatuo8`, `eu_v7`) | `eval_ner_clinico.py` (`99761cc0…`) @cdd58ed; envoltorio `presupuesto_corregido.py` (`abd5ff70…`) commit --¹⁸ | greedy, sin K | `--think_budget 2048 --respuesta_max 4096` | `qwen_grpo`, `medgemma27`, `med42_8`, `huatuo8` (+ `eu_v7` de `exp2/tb`) × DisTEMIST (250) | §GRPO-18 |
| A.6 re-medida con presupuesto v2 (a6tb) | 13-oct-2026 | GB10: octopus (base, `control`, `eu_v7`), pegasus (`d03`, `v9`) | `eval_ner_clinico.py` @b9b19f7 (`c54c0f44…`, `PRESUPUESTO_VERSION` v2) | greedy, sin K | `--think_budget 2048 --respuesta_max 4096` | base, `control`, `d03`, `eu_v7`, `v9` × DisTEMIST, SympTEMIST, DrugTEMIST (250) | §GRPO-19 |
| T7 — prefill del razonamiento en MedQA-es | 14-oct-2026 | GB10: octopus (`qwen_grpo`), pegasus (`control`) | @cdd58ed | greedy, sin K | 4096 | `qwen_grpo`, `control` × medqa_es (1041) × 3 condiciones (A, B, C) | §GRPO-20; HISTORIA C.3 |
| T5 — lens con targets limpios | 14-oct-2026 | GB10: octopus (3 Qwen), pegasus (3 Llama)¹⁹ | `t5_lens.py` commit --¹⁸ (lens del exp. 5 @cdd58ed sin modificar) | no aplica (sin generación nueva; reutiliza las greedy del exp. 5) | 1024 heredado del exp. 5 | 6 checkpoints del exp. 5 × EUNACOM original (1229) | §GRPO-21; HISTORIA C.1 |
| T6 — truncamiento del lens | 14-oct-2026 | GB10: octopus | `exp5_lens.py gen` + `t5_lens.py`, commit --¹⁸ | greedy, sin K (submuestra de 100 preguntas con seed 20261014; no es barajado) | 4096 (nueva) contra 1024 (exp. 5) | base, `control`, `qwen_grpo` × EUNACOM original (n=100) | §GRPO-22; HISTORIA C.2 |
| T8 — barrido de α de WiSE-FT | 14/15-oct-2026²⁰ | GB10: pegasus (`d03`, `d06`), octopus (`d07`, `d08`) | @cdd58ed | K=5 órdenes: S0 canónico + S1–S4 (`make_shuffled_variants`, seeds 01–04) | 4096 | `d03`, `d06`, `d07`, `d08` × EUNACOM original (1229) × 5 órdenes | §GRPO-23; HISTORIA C.4 |
| T9 — varianza de NUBes | 15-oct-2026²⁰ | GB10: octopus (`qwen_grpo`, `medgemma27`; `control` orden 5), pegasus (`d03`; `control` órdenes 1–4) | `eval_nubes.py` (`b12f08b5…`, el sha de @cdd58ed en §GRPO-10) | K=5 órdenes de las frases (`random.Random(k).shuffle`, k=1–5); greedy, prompt variante 1 | 6144²¹ | `qwen_grpo`, `d03`, `control`, `medgemma27` × NUBes (1500) × 5 órdenes | §GRPO-24; HISTORIA C.5 |
| C2 — deriva MCQ con margen | 16-oct-2026 | --¹⁷ (sin generación; reutiliza T3 en octopus, la A100 archivada y el exp. 4) | `c2_margen.py` commit --¹⁸; generaciones con `eval_vllm.py` `a05569a6…` @cdd58ed | no aplica (muestra de 200 con seed 20261013) | 4096 heredado | `control` × EUNACOM original (n=200), 3 pares de corridas | §GRPO-25 |
| C1 — `d09` en 5 órdenes | 16-oct-2026 | GB10: pegasus (S0–S2), octopus (S3–S4) | @cdd58ed | K=5 órdenes: S0 + S1–S4 (seeds 01–04), como T8 | 4096 | `d09` × EUNACOM original (1229) × 5 órdenes | §GRPO-26 |
| C1 — `d09` en `noto` | 16-oct-2026 | GB10: pegasus | @cdd58ed | greedy, sin K | 4096 | `d09` × `noto` (1229), pareado con S0 | §GRPO-26 |
| C1 — G-NLL de `d09` | 16-oct-2026 | GB10: octopus | `uq/exp5/exp5_lens.py` (`39cb9634…`) commit --¹⁸ | greedy, sin K | 1024 | `d09` × EUNACOM original (1229) | §GRPO-26 |
| C1 — entropía semántica de `d09` | 16-oct-2026²² | GB10: octopus (seeds 0–3), pegasus (seeds 4–9) | `uq/se_gen.py` (`0c4c3186…`) commit --¹⁸ | K=10 (T=0.6, top-p 0.9, seed de muestreo = índice); barajas `make_shuffled_variants` seed00–09 (00–04 = las de T8) | 1024 | `d09` × EUNACOM original (1229) × 10 | §GRPO-26 |
| O1 — entropía semántica del base | 19-oct-2026²³ | GB10: octopus (seeds 7–9) y pegasus (seeds 0–6) | `uq/se_gen.py` (`0c4c3186…`) commit --¹⁸ | K=10 (T=0.6, top-p 0.9); barajas seed00–09 (las de `d09`) | 1024 | base × EUNACOM original (1229) × 10 | §GRPO-27 |
| O2 — `d09` con prefill A/B/C | 19-oct-2026²³ | GB10: octopus | @cdd58ed | greedy, sin K | 4096 | `d09` × EUNACOM original (1229) × 3 condiciones (A libre, B es, C en; diseño del exp. 4) | §GRPO-28 |

## Notas

1. **Fecha de la tanda UQ 2025 no registrada.** HISTORIA (§2, A.1, A.7) solo dice
   «tanda de 2025». `uq/exp5/exp5_config.yaml` habla de «pkl de julio» de
   base/llama_base/llama_v2, sin año.
2. **«A100 (cluster)» no lo dice cada fuente con esa palabra.** Ninguna fuente
   nombra nodo. Se asigna el cluster 8×A100 porque:
   - UQ 2025, UQ GRPO y A.5: `c1/c1_alpha09.md` las llama «referencias
     publicadas, del cluster».
   - A.1-bis: corre sobre la ruta del cluster `/data/higia_train/vllm/control`
     y HISTORIA §12 la encola «sobre las 8 GPUs».
   - A.2: §GRPO-23 la llama «protocolo cluster euS1–5».
   - A.3/A.4: §GRPO-12 y §GRPO-16 hablan del «cluster A100 (A.4)».
   - A.6 y A.6-bis: §GRPO-10/§GRPO-11 los comparan como «deriva A100↔GB10».
3. **Commit del arnés no registrado** ni en BITACORA ni en HISTORIA para las tandas
   del cluster (filas 1–9). Solo se nombran los scripts: el pipeline
   `higia/shared/uq` y `compute_uq.py` (UQ), `eval_grpo.sh` y `eval_vllm.py` (GRPO,
   A.4), `eval_ner_clinico.py` y `eval_nubes.py` (A.6).
4. **Semillas de barajado no registradas.** HISTORIA §5 y GRPO-7.3 solo dicen que
   cada pasada muestreada lleva «su propia baraja».
5. **max_new de UQ 2025: las fuentes discrepan.**
   - HISTORIA §3.5 atribuye al 0.8259 del base (el mismo acc greedy de A.1) un
     corte del 26,5 % por `max_new=4096`.
   - `exp5_config.yaml` dice que los pkl de julio de qwen_base/llama_base/llama_v2
     son de `max_new 3072`.
   - `c1_alpha09.md` atribuía al «protocolo A.1/run_all» `max_new 1024` en las
     pasadas muestreadas.
   - **Verificado el 19-oct sobre los pkl del base:** gen_len máximo 3072, con 17/1229
     preguntas en el tope. Vale 3072; lo de 1024 era un error, corregido en
     `c1_alpha09.md` y §GRPO-27.
6. **Fecha de UQ GRPO no registrada.** GRPO-7 no tiene fecha. HISTORIA §12
   (29-sep-2026) ya la da por hecha.
7. **max_new 1024 de UQ GRPO** no figura en GRPO-7. Sale de `exp5_config.yaml`
   («= MAX_NEW de run_queue_grpo.sh») y de §GRPO-14, que dice que el truncamiento a
   1024 ocurre «igual que en la tanda publicada».
8. **max_new de A.1-bis no registrado.** HISTORIA dice «mismo protocolo» que
   `qwen_grpo` (fila 2), pero no da el valor.
9. **A.2: fecha, max_new y semillas no registrados.** Los prompts euS1–euS5 son
   del cluster y no están en el repo (§GRPO-12, §GRPO-23). La accuracy de `eu_base`
   (0.8259) no sale de los 5 barajados: su desviación quedó «pendiente de
   recomputar» (fe de erratas).
10. **A.5: fecha, K y max_new no registrados.** GRPO-6.1 la cita como «§34», una
    numeración que no existe en `docs/BITACORA.md`. La fila base se reemplazó el
    30-sep-2026 (fe de erratas) por valores de otra corrida, cuyo protocolo
    tampoco se registra.
11. **A.6: fecha no registrada.**
    - max_new sin presupuesto: se deduce de §GRPO-11 («el tope de tokens coincide»
      con A.6-bis).
    - Con presupuesto: el régimen de `cola_ner_budget.sh` (§GRPO-18).
    - Sin protocolo registrado: CasiMedicos-Arg e `incorpus`.
    - El ± de NUBes sale de 3 redacciones del prompt según HISTORIA C.5. §GRPO-10
      lo llama «repeticiones».
12. **Run 1 sin fecha, K ni max_new en GRPO-6.** Solo se sabe que el run murió el
    11-sep y que el análisis de `eval_grpo.sh` se corrigió el 16-sep-2026.
13. **A.3: fecha y max_new de Llama no registrados.**
    - Qwen 4096: §GRPO-12 da `--max_new 4096` como protocolo de A.4, que contiene
      las filas de A.3.
    - Llama: el exp. 4 (§GRPO-13) usó 3072 con `markdown` para `llama_grpo`, pero
      no lo atribuye a A.3.
14. **A.4: fecha no registrada y max_new en conflicto.** §GRPO-12/§GRPO-17
    describen el protocolo de A.4 con `--max_new 4096`. Pero §GRPO-8.3 dice que
    para `meditron7` «el arnés pedía 2419» tokens de contexto, cifra incompatible
    con 4096, y que corre con `max_new 1400`. El valor efectivo para los
    externos no está registrado.
15. **A.6-bis @cdd58ed lo afirma solo §GRPO-10** («el arnés de A.6-bis sin
    modificar … @cdd58ed»). §GRPO-9 y HISTORIA no registran commit. Además, los
    parches `--plantilla_de` y el tope por `max_position_embeddings` se agregaron
    para rehacer `openbio8` y `med42_8`. La primera tanda pudo correr con una
    versión anterior.
16. **Etiquetas de commit distintas para el mismo script.** El sha256 de
    `eval_vllm.py` es el mismo en los dos casos (`a05569a6…`), así que el script
    es idéntico:
    - T3: BITACORA dice @cdd58ed, pero `t3/control_gb10_200.meta` dice
      `repo@109331c`.
    - exp. 3: el `.meta` dice «@cdd58ed (=8335491 para este script)».
17. **Re-análisis sin generación (T2, C2): no se registra dónde corrió.**
18. **Commit no registrado en los scripts fuera del arnés.** Las fuentes dan solo
    el sha256: `t5_lens.py`, `presupuesto_corregido.py` (`abd5ff70…`),
    `exp5_lens.py` en T6/C1 (`39cb9634…`), `uq/se_gen.py` (`0c4c3186…`) y
    `c2_margen.py` (este último sin sha).
19. **T5 Llama en pegasus** sale del plan de `p1/cola_p1.sh`. Solo existen
    localmente las salidas Qwen (`t5/out/{base,control,qwen_grpo}`, octopus,
    14-oct 17:49–20:22).
20. **Fechas de corrida y de entrada no coinciden.**
    - T8: corrió del 14-oct 18:47 al 15-oct 07:50 (`.meta`); la entrada está
      fechada el 15-oct.
    - T9: corrió el 15-oct (`t9/salida/meta.txt`; octopus 07:50–21:15); la
      entrada está fechada el 16-oct. Los órdenes 2–4 de pegasus no tienen hora
      de fin local: los archivos se sincronizaron el 16-oct a las 08:33.
21. **T9 max_new 6144** es el valor por defecto de `eval_nubes.py` (§GRPO-10).
    `cola_p1.sh` y `cola_t9b.sh` no pasan `--max_new`.
22. **C1 SE: solo las seeds 0–3 (octopus) tienen hora local** (16-oct
    15:35–17:47). No hay log local de pegasus.
23. **O1 y O2 (19-oct-2026).**
    - Lanzamiento de `o1/cola_o.sh` a las 09:48, según `o1/estado_{octopus,pegasus}.log`
      y `o2/salida/d09.meta`.
    - O2: octopus, de 09:48 a 13:27.
    - O1: pegasus (seeds 0–6) de 09:48 a 13:36; octopus (seeds 7–9) de 13:27 a 15:05.

**Tandas no incluidas, porque no producen cifras citables de evaluación:**
- sub40 (BITACORA §9: «nada de la sección de accuracy es un resultado»);
- la reproducción del stack en GRPO-4.1;
- las sondas de diseño del montaje de Llama (GRPO-7.1, n=200);
- T4 / §GRPO-16 (verificación de hash, sin evaluación);
- las tablas del SFT 2025 de HISTORIA §2–§3 y §8;
- el J-lens (Apéndice B).
