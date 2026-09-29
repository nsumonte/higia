# GRPO sobre Higia

RL con recompensa verificable partiendo de un SFT ya hecho (cold-start estilo
Kimi k1.5/K2). Todo lo de esta fase vive aquí; el arnés de evaluación, los datos
y las herramientas heredadas siguen en `../tools`, `../data` y `../prompts`, y
**no se tocan**.

Contexto y hallazgos en `../BITACORA.md` § *Fase GRPO*.

---

## Qué hay aquí

| fichero | qué hace | ¿necesita GPU? |
|---|---|---|
| `build_grpo_pool.py` | T1 · construye el pool de prompts | no (sí red, para las variantes LLM) |
| `rewards_grpo.py` | T2 · recompensa compuesta de 8 componentes | no |
| `precompute_base_letters.py` | cachea π_base(letra\|x) para el ancla | sí |
| `run_grpo.py` | T3 · entrenamiento + T4 · tripwires | sí |
| `launch_grpo.sh` | orquesta pool → ancla → smoke → run → eval | sí |
| `eval_grpo.py` | T5 · AUROC, riesgo-cobertura, consistencia | no |
| `ds_zero2.json` | DeepSpeed ZeRO-2 | — |
| `configs/*.json` | un fichero por run | — |

Artefactos pesados en `/data/grpo/` (el pool, la caché del ancla, los
checkpoints y los logs). Nunca en `/`: tiene 193 G al 79 % y una caché de vLLM
ya lo llenó una vez, matando tres colas enteras que escribieron ficheros vacíos
sin dar error.

---

## El orden, y por qué es un orden

```
1. pool          build_grpo_pool.py        →  /data/grpo/pool_v1.jsonl
2. ancla         precompute_base_letters   →  /data/grpo/base_letras.jsonl
3. SMOKE         run_grpo.py --smoke       →  fija el presupuesto de generación
4. run           torchrun 8 GPUs
5. evaluación    eval_grpo.sh + eval_grpo.py
```

`launch_grpo.sh` lo hace entero y **cada paso es una puerta al siguiente**:

```bash
export OPENROUTER_API_KEY=...          # solo para el paso 1
bash grpo/launch_grpo.sh grpo/configs/control.json
bash grpo/launch_grpo.sh grpo/configs/control.json --solo_smoke
bash grpo/launch_grpo.sh grpo/configs/v9.json --desde smoke
```

**El smoke no es un trámite.** Es donde se mide la tasa de cierre de `</think>`
y se fija el presupuesto de generación *de ese checkpoint*. Con 2 048 tokens la
aceptación del proyecto fue 0/32, porque el 77 % de las muestras no cerraba el
canal: un presupuesto corto no produce trazas cortas, produce trazas rotas, y
una traza rota tiene recompensa de formato 0 sin información. Si el cierre baja
de 0.85 el launcher se niega a lanzar el run.

El smoke es **full-parameter**, como el run. Validar con LoRA algo que va a
correr full es validar otra cosa.

---

## Los dos runs

| | Run 1 | Run 2 |
|---|---|---|
| checkpoint | `/data/higia_train/vllm/control` | `/data/higia_train/vllm/v9_top25` |
| qué es | SFT parcial top-25 %, el menos dañado | «destilado» del 27B |
| accuracy EUNACOM | 0.8766 ± 0.0053 | 0.8631 ± 0.0047 |
| NLL | 1.735 | 3.196 |
| español / terminación | **0 %** / 0.769 | 99.6 % / 0.945 |
| `prefill` | **sí, obligatorio** | no |
| pregunta que responde | ¿el RL arregla la conducta sin romper la calibración? | ¿el RL repara una calibración ya destruida? |

El ancla apunta **siempre a `Qwen/Qwen3.5-9B`**, nunca al checkpoint de inicio:
el base es el único modelo del proyecto con la calibración intacta (NLL 0.693
frente a 1.7–3.2). Anclar al checkpoint de inicio sería anclar al daño que se
intenta reparar.

`control` es 0 % español, así que Run 1 lleva
`--prefill "Analicemos este caso paso a paso."`. Pedirlo en la instrucción no
funciona: 114/128 trazas salieron en inglés; con prefill, 0/200. El idioma se
decide en los primeros tokens generados.

---

## La recompensa (T2)

Ocho componentes, pesos configurables, cada uno logueado por separado.
Smoke sin GPU:

```bash
python3 grpo/rewards_grpo.py --verbose      # 16 comprobaciones
```

Comprueba, entre otras cosas, que `correcta > abstención > error confiado`, que
el Brier es una scoring rule propia (declarar siempre 0.99 no es explotable),
y que el presupuesto de think **no premia brevedad**: 10 y 20 tokens con
presupuesto 20 puntúan igual, 60 puntúa menos.

**El ancla no puede ser una KL de grupo.** En GRPO la ventaja se centra dentro
del grupo, así que un término constante dentro del grupo se cancela y aporta
gradiente cero — y una KL sobre la distribución empírica de las G rollouts es
exactamente eso. Se usa `r_ancla(i) = log π_base(letra_i|x)`, que sí varía entre
hermanos y cuya media sobre el grupo es −[KL(π_θ‖π_base) + H(π_θ)]: el ancla
buscada, más un bonus de entropía que empuja en contra del colapso.

El detector de idioma está validado contra las trazas reales de `../eval_out`:
da 0.0 % para base y control, 99.8 % para d03 y 100 % para v9, contra el 0 % /
0 % / 99.1 % / 99.6 % que midió el proyecto por su cuenta.

---

## Tripwires (T4)

Dentro del launcher, no a ojo. Tres avisan, uno detiene.

| señal | umbral | acción |
|---|---|---|
| acuerdo intra-grupo | > 0.95, 30 steps | WARNING colapso de entropía |
| abstención **injustificada** | > 0.15, 30 steps | WARNING reward hacking |
| tasa de parseo | < 0.85 tras el step 30 | WARNING presupuesto/checkpoint |
| recompensa media | decreciente 50 steps | **DETENER** + volcado |

«Injustificada» = abstiene en grupos donde la mayoría de los hermanos acertó la
letra. La abstención **bruta** se loguea sin umbral: abstenerse en grupos
divididos o equivocados es el comportamiento deseado, no un fallo.

---

## Evaluación (T5)

Lo que sale de los JSONL ya escritos no cuesta GPU: el arnés guarda la
distribución completa sobre las letras en cada registro.

```bash
python3 grpo/eval_grpo.py --auroc         eval_out/grpo/*__original.jsonl
python3 grpo/eval_grpo.py --se            eval_out/grpo/ckpt400__euS*.jsonl
python3 grpo/eval_grpo.py --riesgo        eval_out/grpo/ckpt400__original.jsonl
python3 grpo/eval_grpo.py --consistencia  eval_out/grpo/ckpt400__heldout.jsonl
```

La entropía semántica se calcula sobre la opción **canónica**, tras deshacer el
barajado. Sobre la letra estaría midiendo el barajado.

---

## Advertencias que no son opcionales

- **CareQA no es un benchmark limpio.** El 76.8 % de sus preguntas está
  literalmente dentro de HEAD-QA, que es fuente del corpus SFT. Ver
  `../BITACORA.md` § GRPO-1.1. El criterio de éxito 6 se apoyaba en esa premisa.
- **HEAD-QA no se reporta como benchmark**; **CasiMedicos-Arg no se lee sin su
  advertencia de contaminación**.
- El pool excluye CasiMedicos por `fuente` y verifica no-solapamiento contra
  *todo* `../prompts/*.json` por hash y por Jaccard, dos veces: al filtrar la
  entrada y sobre el fichero ya escrito.
- `pool_v1.heldout.jsonl` (matriz de consistencia) y los ítems con
  `split="reserva"` **nunca** entran al entrenamiento. `run_grpo.py` filtra por
  `split == "train"`.
- Las claves de API van **solo** por variable de entorno. En este proyecto ya
  hubo una exposición.
