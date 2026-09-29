# EUNACOM Eval — Comparación con modelos médicos open-source

Setup para correr varios modelos médicos de HuggingFace sobre `preguntas_eunacom.xlsx`
y guardar las respuestas crudas de cada uno en un JSON, listo para análisis posterior.

## Estructura

```
eunacom_eval/
├── README.md
├── configs/
│   └── models.yaml          # Lista de modelos + plantillas + prompts
├── scripts/
│   ├── setup_brev.sh        # Instala deps en el Brev (correr 1 vez)
│   ├── smoke_test.sh        # Valida pipeline con 3 preguntas
│   ├── run_eval.py          # Inferencia de UN modelo
│   ├── run_all_sequential.sh  # Orquesta TODOS los modelos uno a uno (8 GPUs c/u)
│   └── run_all_parallel.sh    # Orquesta TODOS los modelos en paralelo (1 GPU c/u)
├── results/                 # JSONs de salida (un archivo por modelo)
└── logs/                    # Logs por modelo
```

## Modelos en la competencia (8 total)

### Grupo A — SFT/RLHF médicos sobre tus backbones (los más comparables)
| name | HF id | base |
|---|---|---|
| `huatuo_o1_8b` | `FreedomIntelligence/HuatuoGPT-o1-8B` | Llama-3.1-8B-Instruct |
| `huatuo_o1_7b` | `FreedomIntelligence/HuatuoGPT-o1-7B` | Qwen2.5-7B-Instruct |
| `openbiollm_8b` | `aaditya/Llama3-OpenBioLLM-8B` | Llama-3-8B-Instruct |
| `ii_medical_8b` | `Intelligent-Internet/II-Medical-8B` | Qwen3-8B |

### Grupo B — Baselines médicos clásicos
| name | HF id | base |
|---|---|---|
| `meditron_7b` | `epfl-llm/meditron-7b` | Llama-2-7B (DAPT, no instruct) |
| `biomistral_7b` | `BioMistral/BioMistral-7B` | Mistral-7B (multilingüe, algo de español) |

### Grupo C — Tus backbones SIN fine-tuning (sanity baselines / lower-bound)
| name | HF id | base |
|---|---|---|
| `llama31_8b_instruct` | `meta-llama/Llama-3.1-8B-Instruct` | — |
| `qwen25_7b_instruct` | `Qwen/Qwen2.5-7B-Instruct` | — |

> Para deshabilitar un modelo, edita `configs/models.yaml` y pon `enabled: false`.

## Flujo de uso (en el Brev)

### 1. Subir esta carpeta al Brev
```bash
# desde tu máquina local
scp -r eunacom_eval/ brev:~/
# o vía la UI de Brev
```

### 2. Subir el Excel
Pon `preguntas_eunacom.xlsx` directamente dentro de `~/eunacom_eval/`.

### 3. Setup del entorno (una sola vez)
```bash
cd ~/eunacom_eval
bash scripts/setup_brev.sh
```
Esto instala `vllm`, `transformers`, `pandas`, `openpyxl`, etc., y hace login en HuggingFace.

### 4. (Opcional pero recomendado) Smoke test
```bash
bash scripts/smoke_test.sh ~/eunacom_eval/preguntas_eunacom.xlsx
```
Corre Llama-3.1-8B-Instruct sobre las primeras 3 preguntas en 1 GPU. Debería terminar
en <2 min. Si te ves el JSON con respuestas razonables, todo está bien.

### 5. Corrida completa

**Opción A — Secuencial (recomendado para el primer intento):**
```bash
bash scripts/run_all_sequential.sh ~/eunacom_eval/preguntas_eunacom.xlsx
```
- Carga 1 modelo a la vez en las 8 GPUs (tensor_parallel=8)
- Tiempo estimado: ~3-5 min por modelo (depende del nº de preguntas) → ~30-40 min total
- Fácil de debuggear, sin contención de memoria

**Opción B — Paralelo (más rápido si todo funciona):**
```bash
bash scripts/run_all_parallel.sh ~/eunacom_eval/preguntas_eunacom.xlsx
```
- Lanza hasta 8 modelos al mismo tiempo, uno por GPU (tensor_parallel=1)
- Tiempo estimado: ~10-15 min total (limitado por el modelo más lento)
- Cada A100-80GB aloja cómodamente un modelo 7B-8B en bf16 (~15-17 GB)

> Ambos scripts hacen **skip de modelos ya completados** (chequean si el JSON existe).
> Si quieres re-correr un modelo, borra su JSON de `results/`.

### 6. Resultados

Para cada modelo se genera `results/<name>.json` con esta estructura:

```json
{
  "model_name": "huatuo_o1_8b",
  "hf_id": "FreedomIntelligence/HuatuoGPT-o1-8B",
  "chat_template": "huatuo",
  "n_questions": 200,
  "elapsed_seconds": 187.43,
  "timestamp": "2026-05-21T18:00:00",
  "generation": {"max_new_tokens": 1024, "temperature": 0.0, ...},
  "results": [
    {
      "numero": 1,
      "pregunta": "Niño de 3 años, ha presentado 3 episodios de otitis media aguda...",
      "respuesta_correcta": "c",
      "respuesta_modelo": "## Thinking\nEste es un caso de otitis media aguda recurrente...\n\n## Final Response\nLa respuesta es c) Amoxicilina más ácido clavulánico."
    },
    ...
  ]
}
```

Nota: tal como pediste, **se guarda la respuesta cruda del modelo, sin parsear**.
El modelo es libre de responder como quiera (con razonamiento, en inglés/español,
con o sin letra final). La extracción/scoring se hace después, sobre estos JSON.

## Decisiones de diseño

- **vLLM** como backend: 5-10x más rápido que `transformers.generate()` para batch grande.
- **`temperature=0.0`**: determinista — comparaciones reproducibles entre modelos.
- **`max_new_tokens=1024`**: Huatuo-o1 necesita varios cientos de tokens para su
  cadena de pensamiento; otros modelos generan menos y cortan antes.
- **Prompts en español** con un sistema-prompt mínimo (no forzamos formato de respuesta).
  Solo le pedimos al modelo "indica al final la alternativa". Esto deja que cada modelo
  exhiba su estilo natural y evita penalizar a los que razonan en pasos.
- **3 plantillas de chat distintas**:
  - `auto`: usa `tokenizer.apply_chat_template` (Llama, Qwen, Mistral, II-Medical).
  - `huatuo`: prompt explícito de razonamiento estilo o1 (recomendado por los autores).
  - `openbio`: prompt de sistema oficial de Saama Labs.
  - `raw`: para Meditron-7B (DAPT puro, no instruction-tuned).

## Troubleshooting

- **OOM al cargar el modelo:** reduce `gpu_memory_utilization` en `run_eval.py`
  (línea con `gpu_memory_utilization=0.90` → bájalo a `0.85`).
- **Modelo bloqueado / gated (Llama):** asegúrate de que tu token HF tiene acceso
  a `meta-llama/Llama-3.1-8B-Instruct` (request access en su página de HF).
- **vLLM no soporta el tokenizer:** Meditron-7B usa el tokenizer de Llama-2;
  funciona con vLLM. Si algún día falla, cae a `--chat-template raw` y prompt manual.
- **Quiero solo un subconjunto de modelos:** edita `configs/models.yaml` y pon
  `enabled: false` en los que no quieras correr.
