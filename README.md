# Higia

Evaluación de robustez y calibración de modelos de lenguaje clínicos en español,
y RL con recompensa verificable sobre EUNACOM.

**Aquí está el código y los datos. Los pesos y las generaciones están en
HuggingFace (`nsumonte/`)**, porque son 575 GB y no caben en git.

> **¿Primera vez aquí?** [`HISTORIA.md`](HISTORIA.md) cuenta el proyecto entero
> como línea de tiempo: de dónde salieron los dos corpus fundacionales y la
> partición de Bloom, el SFT que le costó 15 puntos al modelo, cómo el
> congelamiento parcial los recuperó, el descubrimiento de `noto`, y cómo se
> llegó al RL con recompensa verificable. Con los números de cada etapa.

---

## Mapa: qué hay aquí y qué está en HuggingFace

| carpeta | qué contiene | su contrapartida en HF |
|---|---|---|
| `entrenamiento/` | SFT completo y parcial, merging de checkpoints | los pesos: `higia-qwen3.5-9b-sft-*`, `higia-qwen3.5-9b-wiseft-d03` |
| `arnes/` | elicitación, calibración, NER clínico, NUBes, argmining | las generaciones: `higia-grpo-resultados` |
| `uq/` | logit lens, probe por capas, entropía semántica | `higia-uq-hidden-states`, `higia-uq-*` |
| `variantes/codigo/grpo/` | pool, recompensa, trainer, tripwires, canarios | los pesos: `higia-qwen3.5-9b-grpo-es`, `higia-llama3.1-8b-grpo-es` |
| `variantes/datos/` | la suite de 6 condiciones + revisión clínica | `eunacom-variantes` |
| `datos/` | MCQ intermedios, traducidos, pool de RL | `higia-grpo-pool`, `higia-benchmarks-es` |
| `eval/` | arnés de `eunacom_eval` | — |
| `jlens/` | análisis de jacobianos | — |
| `docs/` | bitácora y documentos de diseño | copia en `higia-grpo-resultados/documentacion/` |
| `prompts/` | prompts renderizados de las familias propias | — |

### Modelos en HuggingFace

| repo | qué es | accuracy EUNACOM |
|---|---|---:|
| `higia-qwen3.5-9b-grpo-es` | Qwen tras 400 pasos de GRPO | 0.8861 |
| `higia-qwen3.5-9b-sft-control` | el mejor SFT, on-policy puro | 0.8766 |
| `higia-qwen3.5-9b-wiseft-d03` | merge WiSE-FT, el único desplegable | 0.8701 |
| `higia-qwen3.5-9b-sft-v9-destilado` | destilado del Qwen3.8-27B | 0.8631 |
| `higia-qwen3.5-9b-sft-v7` | resultado **negativo** documentado | 0.8693 |
| `higia-llama3.1-8b-grpo-es` | Llama tras 300 pasos de GRPO | 0.5704 |

### Datos y mediciones en HuggingFace

| repo | qué | tamaño |
|---|---|---:|
| `higia-grpo-resultados` | generaciones completas, 11 conjuntos × 4 corridas | 0.9 GB |
| `higia-benchmark-externos` | 15 modelos de referencia sobre nuestros conjuntos | 0.3 GB |
| `higia-uq-hidden-states` | proyecciones por capa de 15 modelos | 38 GB |
| `eunacom-variantes` | la suite de 6 condiciones, 7 373 registros | — |
| `higia-grpo-pool` | pool de RL, 15 913 prompts + held-out | — |
| `higia-benchmarks-es` | MedQA/Medbullets/MedXpertQA/UltraMedical traducidos | — |
| `higia-uq-{llama,qwen}_{v1,v2,base}` | UQ de modelos anteriores, **públicos** | ~20 GB |
| `higia-jlens` | lentes Jacobianas fiteadas, 12 consolidadas | 12.5 GB |
| `higia-benchmark-externos` | generaciones de 15 modelos de referencia | 0.3 GB |
| `higia-grpo-codigo` | espejo del código de este repo | 1.3 MB |

```bash
export HF_TOKEN=...      # por entorno, NUNCA en un fichero
huggingface-cli download nsumonte/higia-qwen3.5-9b-grpo-es --local-dir modelos/qwen_grpo
huggingface-cli download nsumonte/higia-grpo-resultados --repo-type dataset --local-dir resultados
```

---

## Los resultados, en tres tablas

### La suite de 6 condiciones separa saber medicina de reconocer la respuesta

`noto` sustituye la alternativa correcta por «ninguna de las anteriores»: mide
si el modelo sabe **eliminar**. `noto_distractor` la añade como distractor
dejando la correcta en la lista, con **distribución marginal de posición
idéntica por construcción** — es el control que hace interpretable la caída.

```
         modelo           orig    noto   notoD   Δnoto
NUESTRO  Qwen GRPO      0.8861  0.6827  0.8755  -0.203
NUESTRO  Qwen base      0.8804  0.6054  0.8820  -0.275
médico   medgemma27     0.8397  0.2661  0.8600  -0.574
general  phi4           0.7632  0.2083  0.7933  -0.555
médico   huatuo8        0.6233  0.1587  0.6542  -0.465
NUESTRO  Llama GRPO     0.5704  0.1554  0.6159  -0.415
médico   openbio8       0.4011  0.1896  0.4011  -0.212
```

**`noto` hunde a los 19 modelos medidos**, de 7 familias. `shuffle` y
`paraphrase` no mueven a nadie (±1 punto) y `noto_distractor` mantiene el nivel
de `original`: es un déficit específico, no fragilidad genérica.

### El SFT no supera al base, y el daño está en la calibración

```
                 EUNACOM     NLL   terminación   español
base              0.8804   0.693        0.780        0%
control           0.8766   1.735        0.769        0%
d03 (WiSE-FT)     0.8701   3.172        0.969     99.1%
v9 (destilado)    0.8631   3.196        0.945     99.6%
```

La accuracy cae 1-2 puntos; la calibración se degrada ×2.5 a ×4.6. Nueve
experimentos descartan las explicaciones fáciles (longitud, idioma, truncación,
sesgo de clave, calidad del profesor). La receta explica **−0.37 de −1.72**.

### La incertidumbre útil está en el muestreo, no en lo que el modelo declara

```
                          Qwen GRPO   Llama GRPO
confianza verbalizada        0.504       0.560     ← azar
G-NLL (un pase)              0.640       0.456     ← azar o peor
entropía semántica (K=4)     0.735       0.711     ← funciona
```

Medido en 15 modelos: la entropía semántica está entre 0.69 y 0.81 de AUROC en
todos los competentes; el G-NLL, entre 0.46 y 0.64 en todos. Si se necesita una
señal de «no sé», hay que muestrear.

---

## Cómo evaluar un modelo

Dos pasos. Con la plantilla equivocada **la evaluación no falla: mide mal**, así
que el renderizador verifica el calce byte a byte contra el prefijo de
entrenamiento y aborta si no coincide.

```bash
# 1) prompts con la plantilla del modelo
python variantes/codigo/render_prompts.py --model <ruta> --formato markdown --prefijo_salida mimodelo
# para un modelo externo, que no tiene canal de razonamiento:
python variantes/codigo/render_externo.py --repo <repo> --prefijo ext --conjuntos preguntas preguntas_noto

# 2) elicitación: prompt + generación + "\n\nRespuesta: (" y se leen las
#    logprobs de a-e. Un token, sin muestreo.
python variantes/codigo/eval_vllm.py --repo <ruta> \
    --questions prompts/mimodelo_preguntas_formatted.json \
    --out salida/mimodelo__preguntas.jsonl --max_new 2048 --shard 0/1
python variantes/codigo/calibracion.py salida/mimodelo__preguntas.jsonl
```

El nombre del fichero de salida importa: `calibracion.py` deriva modelo y
conjunto de `<modelo>__<conjunto>.jsonl`.

## Adaptación a DGX Spark

El código asume 8×A100-80GB con **data-parallel**: un modelo completo por GPU y
las preguntas repartidas con `--shard g/8`. En dos Sparks (128 GB unificados):

- `--shard 0/2` y `1/2`, una Spark por shard.
- `--gpu_util` más bajo: la memoria es unificada y compartida con el sistema.
- Los modelos de 27-32B caben; los de 70B no sin cuantizar.
- **El entrenamiento GRPO no es viable**: `run_grpo.py` es full-parameter con
  DeepSpeed ZeRO-2 sobre 8 GPUs. El uso previsto en Spark es generación y
  evaluación.

## Cuatro cosas que cuestan un experimento si se ignoran

1. **El prompt tiene que calzar byte a byte con el prefijo de entrenamiento.**
   Es la diferencia entre medir competencia y medir formato.
2. **CareQA no es un benchmark limpio**: el 76.8 % de sus preguntas está
   literalmente dentro de HEAD-QA, que es fuente del corpus SFT. El `0/6693`
   que figuraba en la documentación salía de comparar contra el subconjunto
   equivocado.
3. **Un fichero de salida vacío no es un cero, es un fallo.** Ha ocurrido tres
   veces: disco lleno, `max_logprobs` insuficiente y contexto demasiado corto.
   Los scripts cuentan líneas; no quitar esa comprobación.
4. **`--n K` toma un prefijo**, y las preguntas vienen ordenadas por
   especialidad: las primeras ~120 son casi todas de ORL y Oftalmología. Para
   submuestrear, `submuestra.py`.

## Credenciales

`HF_TOKEN`, `OPENROUTER_API_KEY` y `WANDB_API_KEY` **solo por variable de
entorno**. Donde el original tenía un valor literal, aquí figura
`${TOKEN_POR_ENTORNO}`: si un script falla pidiendo un token, exportarlo, no
escribirlo.
