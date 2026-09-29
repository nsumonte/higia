# Plan de experimentos para publicación

Qué falta para que esto sea publicable, restringido a lo que se puede hacer con
**cómputo de solo generación** sobre las 8 A100.

Contexto de la decisión en `BITACORA.md` §GRPO-6 y §GRPO-7. El reencuadre: la
contribución **no es el entrenamiento** —sin cómputo no hay ablaciones de la
recompensa— sino la **medición**. Los dos runs de RL pasan a ser prueba de
concepto.

---

## 0. La restricción que define la arquitectura

**Las 8 GPUs son UN recurso, no ocho.** Dos trabajos concurrentes de vLLM se
pisan: el segundo ve la memoria ocupada y aborta con un mensaje engañoso sobre
memoria libre, y los `EngineCore` sobreviven a sus procesos padre reteniendo
~75 GB por GPU. Pasó tres veces en septiembre.

Por tanto:

```
COLA GPU (serie, un trabajo a la vez)      AGENTES CPU (en paralelo, sin GPU)
  G1  matriz MCQ                             C1  deduplicación + estadística
  G2  generación abierta                     C2  auditoría de contaminación
  G3  incertidumbre (barrido de K)           C3  scorer de texto multiformato
  G4  counterfactual sin desambiguar         C4  tablas y figuras
```

Entre trabajos de la cola GPU, **esperar a que la memoria baje de 2 GB** antes
de lanzar el siguiente (el bucle ya está en `/data/grpo/eval_todo_llama.sh`).

---

## 1. Los modelos: 15, no el init

La instrucción es explícita: **no usar solo el init**. Todos están en disco.

| grupo | modelos | por qué |
|---|---|---|
| bases | `Qwen/Qwen3.5-9B`, `Llama-3.1-8B-Instruct` | techo sin tocar, mejor calibración |
| SFT Qwen | `control`, `v5_top25_ep2`, `v5_full_ep3`, `v7_top25_ep2`, `v9_top25` | la trayectoria del proyecto |
| merges α | `d03` `d04` `d05` (sobre v9) · `wise03` `wise05` `wise07` (sobre v7) | **el barrido de α, gratis** |
| GRPO | `grpo_control_r1c/final`, `grpo_llama_r1/final` | los dos runs de RL |
| Llama | `higia_llama_v2` (init) | la segunda familia |

**El barrido de α es el experimento con mejor relación valor/coste de todo el
plan.** Los seis merges ya existen. Convierte «WiSE-FT recupera accuracy pero no
calibración» (un punto) en **una curva**: ¿hay algún α que repare la NLL, o el
desacople es estructural? Cero entrenamiento.

---

## 2. Cola GPU

### G1 · Matriz MCQ

11 conjuntos: las 6 condiciones de EUNACOM + MedQA-es + Medbullets-es +
MedXpertQA-es + PeruMedQA-2022 + CareQA.

| tanda | modelos | conjuntos | coste |
|---|---|---|---|
| G1a | 6 Qwen núcleo (base, control, v7, v9, d03, GRPO) | los 11 | ~48 h |
| G1b | 3 Llama (base, init, GRPO) | los 11 | ~12 h |
| G1c | 6 merges del barrido α | 4 (`original`, `noto`, `noto_distractor`, `peru22`) | ~8 h |
| G1d | `v5_top25_ep2`, `v5_full_ep3` | los 11 | ~16 h |

Reutilizar `/data/grpo/eval_todo_llama.sh` parametrizando modelo y prefijo de
prompts. **Ojo**: los prompts son por familia y formato. Renderizar con
`tools/render_prompts.py` y que verifique el calce byte a byte; con los prompts
equivocados **no falla, mide mal**.

### G2 · Generación abierta

Es la pata que falta para sostener «la accuracy no ve el daño». Ya hay evidencia
fuerte: `v7` perdió el 68 % de DisTEMIST mientras EUNACOM apenas bajaba 1.1.

| conjunto | n | arnés |
|---|---:|---|
| NUBes | 1 500 | `tools/eval_nubes.py` |
| CasiMedicos-Arg | 553 | `tools/eval_argmining.py` |
| DisTEMIST · SympTEMIST · DrugTEMIST | 250 ×3 | `tools/eval_ner_clinico.py` |

Los 15 modelos, con `--think_budget 2048` (§33: sin presupuesto el base no
cierra el canal y se mide terminación, no extracción). **Reportar las dos
lecturas**, con y sin presupuesto: §33 documenta que el presupuesto forzado no
es neutral — al base le arregla la tarea y a los SFT se la rompe. Coste ~30 h.

### G3 · Incertidumbre: barrido de K

La entropía semántica funciona (AUROC 0.69–0.81 en 15 modelos) y el G-NLL no
(0.46–0.64). Falta **cuántas muestras hacen falta**, que es lo que decide si es
usable en producción.

K = 2, 4, 8, 16 sobre 4 modelos (base, `control`, `d03`, `grpo`). Reutiliza el
pipeline de `/data/grpo/uq/scripts/`. Las barajas de K=4 ya están; generar hasta
16 y submuestrear hacia abajo. Coste ~40 h.

**Y cerrar la línea base pareada**: no existe UQ de `control` ni de
`higia_llama_v2`, los inits exactos de los dos runs. Sin ella, el «antes y
después» del RL en incertidumbre no se puede afirmar. ~17 h.

### G4 · Counterfactual sin desambiguar

**El problema medido:** el counterfactual sale más fácil que el original en las
cuatro corridas (+4.4 a +9.7 puntos), justo al revés de lo que predice el
diseño. La causa más probable son los 49 parches clínicos, que reescribieron
enunciados «hasta dejar exactamente una respuesta defendible»: **la limpieza
quitó ambigüedad que el original sí tiene**.

Dos salidas, y conviene hacer las dos:

1. **Regenerar** counterfactuals sin el paso de desambiguación, con `Qwen3.8-27B`
   local (ya en caché, `gen_variantes_local.py`), y comparar apareado contra el
   original tal cual.
2. **Medir el efecto de la limpieza como resultado propio**: evaluar los 49
   ítems parchados contra sus originales. «Desambiguar un examen sube la
   accuracy 5–10 puntos» dice cuánto de la dificultad de EUNACOM es ambigüedad y
   no conocimiento. Es un hallazgo, no un parche.

Coste ~12 h (generación de variantes + panel + evaluación).

---

## 3. Agentes CPU (en paralelo, sin GPU)

### C1 · Deduplicación y estadística
- Marcar los clusters duplicados (4 versiones de torsión/epididimitis, 4 del
  aneurisma, 4 del plastrón, 3 de la pielonefritis). Ya están anotados en
  `revision/revision_counterfactual.jsonl`.
- **Todos los intervalos actuales están mal** por tratar ítems correlacionados
  como independientes. Rehacer: McNemar apareado, bootstrap por cluster, y
  corrección por comparaciones múltiples sobre las 44+ celdas.
- Resolver o excluir el par contradictorio **944/986** (Apgar y pronóstico).

### C2 · Auditoría de contaminación
Extender el método de hash + Jaccard que destapó CareQA↔HEAD-QA (76.8 %) a los
pares obvios: MedQA↔MedMCQA, PubMedQA↔UltraMedical, CareQA↔otros. Es una
sección con vida propia y afecta a quien use esos benchmarks.

### C3 · Consistencia multiformato
La única pata del diseño de UQ **sin datos**: el held-out son 523 ítems
`short`/`vf`/`cloze` y el arnés hace elicitación de letra, así que da 0.0000 por
construcción. Necesita un scorer de texto — `verificar()` de `rewards_grpo.py`
ya lo hace. Sin GPU: las generaciones ya existen.

### C4 · Tablas y figuras
`tools/tabla_grpo.py` ya genera la comparativa. Falta: la curva de α (NLL y
accuracy contra α), la figura de `noto` por modelo, y la de SE contra K.

---

## 4. Orden, para que el valor llegue pronto

| fase | qué | GPU | desbloquea |
|---|---|---:|---|
| 1 | G1c (barrido α) + C1 + C2 | 8 h | la curva de α, la estadística correcta |
| 2 | G1a + G1b (matriz núcleo) | 60 h | la tabla principal del paper |
| 3 | G2 (generación abierta) | 30 h | «la accuracy no ve el daño» |
| 4 | G3 (K + línea base UQ) | 57 h | el resultado de incertidumbre |
| 5 | G4 (counterfactual) | 12 h | cierra el agujero del revisor |

**Total ~170 h de GPU**, unos 7–8 días continuos. C1–C4 corren en paralelo desde
el día 1.

Empezar por la fase 1 es deliberado: 8 h de GPU dan una figura publicable (la
curva de α) y arreglan la estadística de todo lo ya medido.

---

## 5. Lo que este plan NO resuelve

Y hay que decirlo en «limitaciones», no esconderlo:

- **Baseline humano en `noto`.** Es la pregunta que hará cualquier revisor
  clínico: si los médicos también caen 30 puntos, el hallazgo es sobre el
  formato de pregunta, no sobre los modelos. No es cómputo: son unas decenas de
  médicos y un formulario.
- **Fiabilidad interevaluador.** `revision_counterfactual.jsonl` solo tiene
  `parent` y `veredicto`: un juicio, sin anotador ni segunda lectura. Para una
  revista clínica, 1 228 ítems de gold sin kappa no son *ground truth*. Bastan
  150–200 ítems estratificados con segundo revisor ciego.
- **Modelos frontera.** Sin `OPENROUTER_API_KEY` no hay GPT/Claude/Gemini en la
  suite. Con las 8 GPUs solo entran modelos abiertos que quepan. Es la
  diferencia entre «nuestros modelos se hunden en `noto`» y «**todos** se
  hunden», que es lo que generaliza el hallazgo.
- **Ablaciones de la recompensa GRPO** y semillas repetidas de entrenamiento.
- **Un solo examen nacional de 1 229 ítems y ningún vínculo con desenlace
  clínico.** Es lo que marca el techo de revista.
