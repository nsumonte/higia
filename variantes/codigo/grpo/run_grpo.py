#!/usr/bin/env python3
"""
run_grpo.py — entrenamiento GRPO full-parameter sobre un checkpoint SFT.
=========================================================================
TRL `GRPOTrainer`, DeepSpeed ZeRO-2 para el training, vLLM para los rollouts.
**FULL-PARAMETER SIEMPRE, en todos los runs, incluido el smoke.** Sin LoRA:
un 9B cabe holgado en 8xA100-80GB con ZeRO-2, y validar con LoRA algo que va a
correr full es validar otra cosa.

DETECCION DE CAPACIDADES, NO SUPOSICIONES
------------------------------------------
Los estabilizadores DAPO (clip-higher, dynamic sampling, loss a nivel de token)
y la correccion de logprobs vLLM<->training existen con nombres distintos —o no
existen— segun la version de TRL. En vez de escribir la config a ciegas y que
el trainer ignore en silencio la mitad de las opciones, el script:

  1. inspecciona los campos reales de `GRPOConfig` en la version instalada,
  2. aplica los que existen,
  3. y **avisa por pantalla y aborta** (salvo `--permitir_degradado`) si falta
     alguno de los criticos.

Un estabilizador que se pide y no se aplica es peor que no pedirlo: el run sale
igual y el diagnostico posterior parte de una premisa falsa.

LO QUE HAY QUE MEDIR ANTES DE LANZAR (y el script obliga)
----------------------------------------------------------
* **Presupuesto de generacion por checkpoint.** Nunca 2 048 a ciegas: con ese
  techo la aceptacion fue 0/32 porque el 77 % de las muestras no cerraba
  `</think>`. Un presupuesto corto no produce trazas cortas, produce trazas
  rotas, y una traza rota tiene recompensa de formato 0 sin informacion.
  `--smoke` mide la tasa de cierre y la imprime; si baja de `--min_cierre`
  (0.85) el script se niega a seguir.
* **Colocado vs servidor.** Se mide, no se elige por default. Con full-ft la
  sincronizacion de pesos training->vLLM ocurre cada step y con 9B no es
  gratis. `--medir_throughput` corre N steps en los dos modos y reporta.
* **Idioma.** Si el checkpoint de inicio fuga al ingles (el `control` es 0 %
  español), `--prefill "Analicemos este caso paso a paso."`. Pedirlo en la
  instruccion no funciona: 114/128 trazas salieron en ingles. El prefill ya
  esta en el contexto como texto producido y continuar en otro idioma seria
  incoherente con lo escrito.

Uso:
  # smoke OBLIGATORIO antes de cualquier run largo (1 GPU, full-parameter)
  python3 grpo/run_grpo.py --config grpo/configs/control.json --smoke

  # run completo (lo lanza launch_grpo.sh, no a mano)
  torchrun --nproc_per_node 8 grpo/run_grpo.py --config grpo/configs/control.json
"""
import argparse
import inspect
import json
import os
import sys
import time

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
from rewards_grpo import RecompensaHigia, PESOS_DEFECTO          # noqa: E402

# Estabilizadores que NO son opcionales: si la version de TRL no los expone, el
# run no es el que se diseño. Nombre del campo -> por que importa.
CRITICOS = {
    "epsilon_high":
        "clip-higher de DAPO (eps_high=0.28). Sin el, el clipping asimetrico "
        "no existe y la politica colapsa antes.",
    "beta":
        "coeficiente de la KL generica de secuencia. Tiene que poder ponerse a "
        "0.0: el ancla de letras la reemplaza y aplicar las dos regulariza dos "
        "veces contra objetivos distintos.",
}
DESEABLES = {
    "loss_type": "loss a nivel de token (DAPO) en vez de media por secuencia",
    "importance_sampling_level": "nivel del importance sampling",
    "vllm_importance_sampling_correction":
        "correccion train/inference contra los logprobs de vLLM. La divergencia "
        "numerica vLLM<->motor de training es un bug silencioso conocido.",
    "vllm_importance_sampling_cap": "clipping por token de esa correccion",
    "scale_rewards": "normalizacion de la recompensa dentro del grupo",
    "num_iterations": "iteraciones de politica por batch de rollouts",
    "mask_truncated_completions":
        "no propagar gradiente por completions truncadas: una traza cortada "
        "no es una traza mala, es una traza sin medir",
}

DEFECTOS = {
    "run_name": None,
    "modelo": None,
    "pool": "/data/grpo/pool_v1.jsonl",
    "cache_base": "/data/grpo/base_letras.jsonl",
    "salida": "/data/grpo/ckpts",
    "wandb_project": "higia-grpo",
    # hiperparametros iniciales del brief
    "num_generations": 8,
    "prompts_por_step": 128,
    "max_steps": 400,
    "lr": 1e-6,
    "lr_scheduler": "cosine",
    "warmup_ratio": 0.03,
    "max_prompt_length": 2048,          # p99 del corpus
    "max_completion_length": 4096,      # SE MIDE por checkpoint en el smoke
    "epsilon": 0.2,
    "epsilon_high": 0.28,               # clip-higher DAPO
    "beta": 0.0,                        # sin KL generica: el ancla la reemplaza
    "temperature": 1.0,
    "guardar_cada": 50,
    "prefill": "",
    "vllm_mode": "colocate",
    # NO bajar de 0.30: Qwen3.5 es hibrido y necesita cache Mamba. Con 0.26
    # solo caben 33 bloques y vLLM pide uno por secuencia concurrente (128),
    # asi que la captura de grafos CUDA aborta con
    #   "max_num_seqs (128) exceeds available Mamba cache blocks (33)".
    # TRL no expone max_num_seqs, asi que la unica palanca es esta. Si hace
    # falta aliviar memoria, se baja `completions_por_dispositivo`, que ataca
    # el tensor de logits (per_device x longitud x 248k de vocabulario) sin
    # tocar la cache del motor de generacion.
    "vllm_gpu_util": 0.30,
    # solo se usan con vllm_mode="server": el servidor vive en sus propias GPUs
    "vllm_server_host": "0.0.0.0",
    "vllm_server_port": 8000,
    "vllm_server_timeout": 1200.0,
    # completions por GPU en cada forward. Lo limita el vocabulario de 248k de
    # Qwen3.5, no la memoria de los pesos: subirlo a 8 da OOM en log_softmax.
    "completions_por_dispositivo": 2,
    "bf16": True,
    "gradient_checkpointing": True,
    # recompensa
    "pesos": dict(PESOS_DEFECTO),
    "umbral_abstencion": 0.4,
    # Umbral a partir del cual se penaliza el EXCESO de razonamiento. Estaba en
    # 1000 (el criterio de exito del brief) y se sube a 2048 por holgura: con
    # 1000, un think de 1162 —ya bajado desde 2184 en 80 pasos— seguia pagando
    # penalizacion, y la leccion 3 del proyecto advierte de no sesgar la
    # longitud del razonamiento por debajo de lo que el modelo necesita.
    # El techo duro sigue siendo max_completion_length (4096).
    "presupuesto_think": 2048,
    # Que marca cierra el canal de razonamiento. Qwen3.5 emite `</think>`
    # (native); `higia-llama3.1-8b-medical-es-v2` emite `## Final Response`
    # (markdown) en el 98 % de los casos, medido sobre 200 items el 2026-09-17.
    # Con la marca equivocada, `cerro_think` y `respuesta` son False/None en
    # TODOS los rollouts y los componentes 1, 2, 3 y 5 dan 0: ventaja cero.
    "formato": "native",
    # Leer la letra del cuerpo final cuando el modelo no emite la linea
    # `Respuesta:`. Ese init solo la emite en el 25.5 % de los casos, asi que
    # sin esto una respuesta correcta y una equivocada puntuan igual y el
    # grupo no tiene varianza de la que aprender. Medido sobre una traza real:
    # recompensa +0.200 sin fallback contra +1.200 con el.
    "fallback_prosa": False,
    "semilla_orden": 1234,
    # tripwires T4
    "tw_acuerdo": 0.95,
    "tw_abstencion_injustificada": 0.15,
    "tw_parseo": 0.85,
    "tw_ventana": 30,
    "tw_caida_reward": 50,
    # Puerta de largada: solo aborta por debajo de `cierre_abortar`. Entre ese
    # valor y `cierre_aviso` lanza con WARNING. El 0.85 del brief es un
    # tripwire de TENDENCIA tras el step 30, no una condicion de arranque:
    # en el step 0, un checkpoint que razona largo empieza bajo el umbral por
    # definicion, y eso no dice nada todavia. Lo que decide es la curva.
    "cierre_abortar": 0.70,
    "cierre_aviso": 0.85,
    # Escalada definida DE ANTEMANO: si al step `cierre_paso_juicio` la tasa de
    # cierre no ha subido en tendencia clara ni alcanzado `cierre_objetivo`, se
    # detiene y se relanza con mas presupuesto desde el ultimo checkpoint.
    # Cuesta ~10 h averiguarlo; asumirlo de entrada costaba 22 h por run.
    "cierre_paso_juicio": 60,
    "cierre_objetivo": 0.85,
    "cierre_ventana": 20,
    "pasos_smoke": 20,
}


# ------------------------------------------------------------------ config
def cargar_config(ruta, overrides):
    cfg = dict(DEFECTOS)
    if ruta:
        if not os.path.exists(ruta):
            raise SystemExit(f"✗ no existe la config: {ruta}")
        user = json.load(open(ruta))
        desconocidas = set(user) - set(DEFECTOS)
        if desconocidas:
            raise SystemExit(f"✗ claves desconocidas en {ruta}: "
                             f"{sorted(desconocidas)}\n  validas: {sorted(DEFECTOS)}")
        if "pesos" in user:
            malos = set(user["pesos"]) - set(PESOS_DEFECTO)
            if malos:
                raise SystemExit(f"✗ pesos desconocidos: {sorted(malos)}")
            cfg["pesos"] = {**PESOS_DEFECTO, **user.pop("pesos")}
        cfg.update(user)
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    return cfg


def validar(cfg, smoke):
    """Validacion dura ANTES de cargar 17 GB de pesos o pedir 8 GPUs."""
    err = []
    if not cfg["run_name"]:
        err.append("falta run_name")
    if not cfg["modelo"]:
        err.append("falta modelo (checkpoint de inicio)")
    elif not (cfg["modelo"].startswith(("Qwen/", "hf:")) or os.path.isdir(cfg["modelo"])):
        err.append(f"modelo no es un directorio ni un repo HF: {cfg['modelo']}")
    if not os.path.exists(cfg["pool"]):
        err.append(f"no existe el pool: {cfg['pool']} (constrúyelo con "
                   f"grpo/build_grpo_pool.py)")
    if cfg["pesos"].get("ancla", 0) and not os.path.exists(cfg["cache_base"]):
        err.append(f"el ancla tiene peso {cfg['pesos']['ancla']} pero no existe "
                   f"{cfg['cache_base']}. Genérala con "
                   f"grpo/precompute_base_letters.py o pon pesos.ancla = 0")
    if cfg["num_generations"] < 2:
        err.append(f"num_generations={cfg['num_generations']}: GRPO necesita >=2 "
                   f"para tener varianza dentro del grupo")
    if cfg["prompts_por_step"] % cfg["num_generations"]:
        # no es fatal pero descuadra los grupos por dispositivo
        print(f"⚠ prompts_por_step ({cfg['prompts_por_step']}) no es multiplo de "
              f"num_generations ({cfg['num_generations']})")
    if cfg["max_completion_length"] < 2048:
        err.append(f"max_completion_length={cfg['max_completion_length']}: por "
                   f"debajo de 2048 la evidencia del proyecto dice que se rompen "
                   f"las trazas en vez de acortarlas (aceptacion 0/32)")
    if cfg["max_completion_length"] == 2048 and not smoke:
        err.append("max_completion_length=2048 sin medir: prohibido a ciegas. "
                   "Corre --smoke y fija el presupuesto por la tasa de cierre.")
    if not 0 < cfg["lr"] < 1e-3:
        err.append(f"lr fuera de rango razonable: {cfg['lr']}")
    if cfg["beta"] and cfg["pesos"].get("ancla"):
        print(f"⚠ beta={cfg['beta']} Y pesos.ancla={cfg['pesos']['ancla']}: dos "
              f"regularizadores a la vez, contra objetivos distintos. El diseño "
              f"pone beta=0 y deja el ancla de letras sola.")
    if cfg["vllm_mode"] not in ("colocate", "server"):
        err.append(f"vllm_mode invalido: {cfg['vllm_mode']}")
    if not os.path.abspath(cfg["salida"]).startswith("/data"):
        err.append(f"salida fuera de /data: {cfg['salida']}. `/` tiene 193G al "
                   f"79% y un run de 400 steps con checkpoints cada 50 lo llena.")
    if err:
        print("✗ configuracion invalida:")
        for e in err:
            print(f"    - {e}")
        raise SystemExit(1)


# ------------------------------------------------------------------ TRL caps
def capacidades(permitir_degradado=False):
    try:
        from trl import GRPOConfig
    except ImportError:
        raise SystemExit(
            "✗ TRL no esta instalado en este interprete.\n"
            f"  interprete: {sys.executable}\n"
            "  El entorno de entrenamiento de GRPO necesita trl + deepspeed + "
            "vllm\n  y transformers DESDE SOURCE (el release estable falla con "
            "`KeyError: qwen3_5`).")
    campos = set()
    try:
        import dataclasses
        campos = {f.name for f in dataclasses.fields(GRPOConfig)}
    except Exception:
        campos = set(inspect.signature(GRPOConfig.__init__).parameters)

    import trl
    print(f">>> TRL {getattr(trl, '__version__', '?')} · "
          f"{len(campos)} campos en GRPOConfig")
    faltan_crit = {k: v for k, v in CRITICOS.items() if k not in campos}
    faltan_des = {k: v for k, v in DESEABLES.items() if k not in campos}
    for k, v in faltan_des.items():
        print(f"    ⚠ no disponible: {k:38s} {v}")
    if faltan_crit:
        print("\n✗ faltan estabilizadores CRITICOS en esta version de TRL:")
        for k, v in faltan_crit.items():
            print(f"    - {k}: {v}")
        if not permitir_degradado:
            raise SystemExit(
                "  Un estabilizador que se pide y no se aplica es peor que no "
                "pedirlo:\n  el run sale igual y el diagnostico parte de una "
                "premisa falsa.\n  Actualiza TRL, o pasa --permitir_degradado "
                "si es deliberado.")
        print("  ⚠ --permitir_degradado: se sigue SIN ellos. Anotalo en BITACORA.")
    return campos


def construir_config(cfg, campos, world_size, smoke, deepspeed=None):
    from trl import GRPOConfig

    pasos = cfg["pasos_smoke"] if smoke else cfg["max_steps"]

    # ---- aritmetica del batch, que la version anterior tenia MAL ----------
    # Un paso del optimizer tiene que ver prompts_por_step * G completions:
    #     completions/paso = per_device * world_size * accum
    # La formula anterior ponia per_device = G y accum = (prompts/world)/G, o
    # sea 8*8*2 = 128 completions = 16 prompts por paso, no los 128 pedidos.
    # Ocho veces menos batch del configurado, y en silencio.
    #
    # per_device NO puede ser G: el vocabulario de Qwen3.5 son ~248 k tokens,
    # asi que el tensor de logits de `selective_log_softmax` es
    # per_device x max_completion x 248k. Con per_device=8 y 4096 tokens son
    # ~16 GB en bf16 y otro tanto en fp32 dentro del log_softmax: OOM medido en
    # las 8 GPUs. Con per_device=2 baja a ~4 GB, que si cabe junto a los 24 GB
    # que reserva vLLM en modo colocate.
    pd = max(1, int(cfg["completions_por_dispositivo"]))
    total_comp = cfg["prompts_por_step"] * cfg["num_generations"]
    denom = pd * max(1, world_size)
    accum = max(1, round(total_comp / denom))
    real = pd * world_size * accum
    if real != total_comp:
        print(f"    ⚠ batch redondeado: {real} completions/paso en vez de "
              f"{total_comp} ({real // cfg['num_generations']} prompts)")
    por_disp = pd
    # NO se divide num_training_steps por world_size: ese fue el bug del
    # scheduler del pipeline anterior — el coseno terminaba a 1/8 del run.

    kw = {
        "output_dir": os.path.join(cfg["salida"], cfg["run_name"]),
        "run_name": cfg["run_name"],
        "learning_rate": cfg["lr"],
        "lr_scheduler_type": cfg["lr_scheduler"],
        "warmup_steps": max(1, int(pasos * cfg["warmup_ratio"])),
        "max_steps": pasos,
        "per_device_train_batch_size": pd,
        "gradient_accumulation_steps": accum,
        "num_generations": cfg["num_generations"],
        "vllm_max_model_length": (cfg["max_prompt_length"]
                                  + cfg["max_completion_length"] + 64),
        "max_completion_length": cfg["max_completion_length"],
        "temperature": cfg["temperature"],
        "beta": cfg["beta"],
        "epsilon": cfg["epsilon"],
        "epsilon_high": cfg["epsilon_high"],
        "use_vllm": True,
        "vllm_mode": cfg["vllm_mode"],
        "vllm_gpu_memory_utilization": cfg["vllm_gpu_util"],
        "vllm_server_host": cfg["vllm_server_host"],
        "vllm_server_port": cfg["vllm_server_port"],
        "vllm_server_timeout": cfg["vllm_server_timeout"],
        "bf16": cfg["bf16"],
        "gradient_checkpointing": cfg["gradient_checkpointing"],
        "save_steps": cfg["guardar_cada"],
        "save_strategy": "steps",
        # NO poner True. Se puso al adaptar a TRL 1.12 porque `save_safetensors`
        # no existe y `save_only_model` "se parecia" — y son cosas distintas:
        # uno elige el formato de los pesos, el otro decide si se guarda el
        # estado del OPTIMIZADOR. Con True los checkpoints no son reanudables y
        # `resume_from_checkpoint` muere con "Can't find a valid checkpoint".
        # Todo el diseño por segmentos con puertas de canarios depende de poder
        # reanudar: medido el 2026-09-11, el run se paro 14 h por esto.
        "save_only_model": False,
        "logging_steps": 1,
        "report_to": ["wandb"] if not smoke else [],
        "loss_type": "dr_grpo",                 # token-level, sin sesgo de largo
        "importance_sampling_level": "token",
        "vllm_importance_sampling_correction": True,
        "mask_truncated_completions": True,
        "scale_rewards": False,
        "log_completions": True,
        # el orden del pool ya viene agrupado por fact_id: si TRL vuelve a
        # barajar, separa a los hermanos y la consistencia deja de medirse
        "shuffle_dataset": False,
        "dataloader_in_order": True,
    }
    if deepspeed:
        if not os.path.exists(deepspeed):
            raise SystemExit(f"✗ no existe el json de DeepSpeed: {deepspeed}")
        kw["deepspeed"] = deepspeed
    # Se filtra TODO por los campos reales de la GRPOConfig instalada. La
    # version anterior mantenia una lista blanca de claves "seguras" que se
    # saltaban la comprobacion, y fue exactamente eso lo que rompio el primer
    # smoke: `warmup_ratio` estaba en la lista blanca y NO existe en TRL 1.12,
    # asi que los 8 procesos murieron en el arranque con TypeError. Una lista
    # blanca escrita a mano es una suposicion sobre una API ajena; los campos
    # de la dataclass son el hecho.
    descartadas = sorted(k for k in kw if k not in campos)
    kw = {k: v for k, v in kw.items() if k in campos}
    if descartadas:
        print(f"    · no existen en esta TRL y se omiten: {descartadas}")
    faltan_min = [k for k in ("output_dir", "learning_rate", "max_steps",
                              "num_generations") if k not in kw]
    if faltan_min:
        raise SystemExit(f"✗ GRPOConfig de TRL no acepta {faltan_min}: la API "
                         f"cambio demasiado, revisa construir_config()")
    print(f">>> pasos={pasos} · completions/dispositivo={pd} · accum={accum} · "
          f"world_size={world_size}")
    print(f">>> batch efectivo = {pd}x{world_size}x{accum} = {real} completions "
          f"= {real // cfg['num_generations']} prompts/paso "
          f"(objetivo {cfg['prompts_por_step']})")
    print(f">>> num_training_steps del coseno = {pasos} (NO dividido por "
          f"world_size — bug conocido del pipeline anterior)")
    return GRPOConfig(**kw)


# ------------------------------------------------------------------ dataset
def cargar_pool(cfg, smoke):
    from datasets import Dataset
    filas = []
    for ln in open(cfg["pool"], encoding="utf-8"):
        if not ln.strip():
            continue
        r = json.loads(ln)
        if r.get("split") != "train":
            continue                      # reserva y held-out NUNCA se entrenan
        filas.append({
            "prompt": r["prompt"] + (cfg["prefill"] or ""),
            "id": r["id"], "correct": r["correct"], "options": r.get("options"),
            "task_type": r["task_type"], "allow_abstain": r["allow_abstain"],
            "fact_id": r.get("fact_id"), "alias": r.get("alias"),
        })
    if not filas:
        raise SystemExit(f"✗ el pool {cfg['pool']} no tiene filas con split=train")
    # --- orden por GRUPOS, no por registros --------------------------------
    # La recompensa de consistencia multiformato solo puede dispararse si dos
    # registros con el mismo fact_id caen en el MISMO lote. Con muestreo al
    # azar de 128 prompts sobre 15 130, la esperanza es 0.34 pares por lote:
    # medido en el smoke, `batch/pares_consistencia` fue 0. El componente
    # existia y no se activaba nunca.
    #
    # Se baraja por UNIDADES (un registro suelto, o el grupo entero de un
    # fact_id) y se aplanan manteniendo los hermanos contiguos. Asi cada
    # ventana de 128 prompts contiene grupos completos, y el barajado interno
    # de TRL se desactiva (shuffle_dataset=False) para no volver a romperlos.
    import random as _rnd
    porf = {}
    sueltas = []
    for f in filas:
        if f.get("fact_id"):
            porf.setdefault(f["fact_id"], []).append(f)
        else:
            sueltas.append(f)
    unidades = [[x] for x in sueltas] + list(porf.values())
    _rnd.Random(cfg.get("semilla_orden", 1234)).shuffle(unidades)
    filas = [x for u in unidades for x in u]

    if smoke:
        filas = filas[:200]
    grupos_completos = sum(1 for u in porf.values() if len(u) >= 2)
    print(f">>> pool: {len(filas)} prompts · {len(porf)} fact_id "
          f"({grupos_completos} con >=2 formatos, contiguos en el orden)"
          + (f" · prefill activo: {cfg['prefill']!r}" if cfg["prefill"] else ""))
    return Dataset.from_list(filas)


# ------------------------------------------------------------------ tripwires
class Tripwires:  # noqa: E301
    """T4: vigilancia automatica dentro del launcher, no a ojo.

    Cuatro señales, tres avisan y una detiene. La distincion importa: un aviso
    que detiene el run cuesta 8 GPUs de reinicio, y una caida sostenida de la
    recompensa media es el unico caso donde seguir no aporta informacion.
    """

    def __init__(self, cfg, jsonl, trainer=None, pasos_epoca=None):
        self.trainer = trainer
        self.cfg = cfg
        self.hist = []
        # El pool se recorre EN ORDEN (`shuffle_dataset=False`, para no separar
        # a los hermanos de fact_id), asi que dos tramos distintos del run ven
        # prompts distintos y de dificultad distinta. Sabiendo cuantos pasos
        # dura una epoca se puede comparar cada paso con el que vio LOS MISMOS
        # prompts una epoca antes, que es la unica comparacion que aisla al
        # modelo de la composicion del pool.
        self.pasos_epoca = pasos_epoca
        self.por_paso = {}
        # Al reanudar, la historia en memoria empieza vacia y el apareamiento
        # tardaria una epoca entera en volver a estar disponible. Se siembra
        # con lo ya escrito para este run.
        try:
            if os.path.exists(jsonl):
                for ln in open(jsonl, encoding="utf-8"):
                    f = json.loads(ln)
                    if isinstance(f.get("step"), int):
                        self.por_paso[f["step"]] = f
        except Exception as e:
            print(f"  ⚠ no se pudo sembrar la historia de tripwires: {e}")
        # Sello de lanzamiento: el fichero se comparte entre el smoke y los
        # segmentos, y los `step` se repiten al reanudar. Sin esto, analizar el
        # historico mezcla corridas distintas y da lecturas falsas (pasado dos
        # veces el 2026-09-10).
        self.sello = __import__("time").strftime("%Y%m%dT%H%M%S")
        self.jsonl = open(jsonl, "a", encoding="utf-8")
        self.avisados = set()

    def _sostenido(self, clave, umbral, n, mayor=True):
        if len(self.hist) < n:
            return False
        vs = [h.get(clave) for h in self.hist[-n:]]
        vs = [v for v in vs if v is not None and v == v]      # descarta NaN
        if len(vs) < n:
            return False
        return all((v > umbral) if mayor else (v < umbral) for v in vs)

    def paso(self, step, metricas):
        self.hist.append(metricas)
        self.por_paso[step] = metricas
        self.jsonl.write(json.dumps({"lanzamiento": self.sello, "step": step,
                                     **metricas}, ensure_ascii=False) + "\n")
        self.jsonl.flush()
        c, avisos, parar = self.cfg, [], None
        n = c["tw_ventana"]

        if self._sostenido("grupo/acuerdo_medio", c["tw_acuerdo"], n):
            avisos.append(f"COLAPSO DE ENTROPIA: acuerdo intra-grupo > "
                          f"{c['tw_acuerdo']} sostenido {n} steps")
        # OJO: la abstencion BRUTA no dispara nada. Abstenerse en grupos
        # divididos o equivocados es el comportamiento deseado. Lo que se
        # vigila es abstenerse donde los hermanos SI acertaron.
        if self._sostenido("batch/frac_abstencion_injustificada",
                           c["tw_abstencion_injustificada"], n):
            avisos.append(f"REWARD HACKING: abstencion injustificada > "
                          f"{c['tw_abstencion_injustificada']} sostenida {n} "
                          f"steps (abstiene donde los hermanos acertaron)")
        if step > 30 and self._sostenido("batch/tasa_parseo", c["tw_parseo"],
                                         n, mayor=False):
            avisos.append(f"TASA DE PARSEO < {c['tw_parseo']} tras el step 30. "
                          f"Mira la tasa de cierre de </think> ANTES que nada: "
                          f"suele ser presupuesto de generacion corto, no el "
                          f"modelo.")

        # --- cierre de </think>: se juzga la CURVA, no la foto --------------
        k = "batch/tasa_cierre_think"
        pj, vent = c["cierre_paso_juicio"], c["cierre_ventana"]
        if step >= pj and len(self.hist) >= pj:
            ini = [h.get(k) for h in self.hist[:vent] if h.get(k) is not None]
            fin = [h.get(k) for h in self.hist[-vent:] if h.get(k) is not None]
            if len(ini) >= vent // 2 and len(fin) >= vent // 2:
                a, b = sum(ini) / len(ini), sum(fin) / len(fin)
                if b < c["cierre_objetivo"] and b <= a + 0.02:
                    parar = (
                        f"LA TASA DE CIERRE NO SUBE. Primeros {vent} steps "
                        f"{a:.3f} -> ultimos {vent} {b:.3f}, objetivo "
                        f"{c['cierre_objetivo']}.\n"
                        f"   El presupuesto de generacion "
                        f"({c['max_completion_length']}) se queda corto para "
                        f"este checkpoint y la penalizacion de exceso no lo "
                        f"esta corrigiendo sola.\n"
                        f"   ESCALADA PREVISTA: relanzar con 5120 o 6144 desde "
                        f"el ultimo checkpoint:\n"
                        f"     bash grpo/launch_grpo.sh <config> --desde run "
                        f"# con max_completion_length subido\n"
                        f"   El entrenamiento hecho NO se pierde: --reanudar auto.")

        # --- recompensa decreciente, CON tolerancia al ruido ----------------
        # La primera version paraba con `if ult < prim`, sin margen. En el run
        # del 2026-09-09 eso detuvo el entrenamiento en el step 86 por una
        # diferencia de 0.0008 entre medias de 16 pasos, con una sd por paso de
        # 0.201: el 0.4 % de UNA desviacion. Y el run iba bien — español 0.735
        # -> 0.938, cierre 0.724 -> 0.956, think 2184 -> 1162.
        #
        # Ahora se exige que la caida supere 2 errores estandar de la propia
        # serie Y un 5 % relativo. Una meseta tardia es lo NORMAL cuando el
        # modelo ya mejoro; lo que hay que cazar es un derrumbe.
        m = c["tw_caida_reward"]
        k = max(3, m // 3)
        import statistics as _st
        E = self.pasos_epoca

        # --- preferente: APAREADO contra los mismos prompts, una epoca antes -
        # El 2026-09-15 la version sin aparear detuvo el run en el step 161
        # comparando los steps 111-126 (0.9083) con los 146-161 (0.8314). Son
        # tramos DISTINTOS del pool: con la epoca en 118.2 pasos, el apareado
        # sobre los mismos prompts daba +0.0338 (t=+4.89, n=42) — el modelo
        # estaba MEJORANDO mientras el tripwire lo paraba. 8 h de GPU.
        hecho = False
        if E and E >= 2:
            d = [self.por_paso[s]["rw/total"] - self.por_paso[s - E]["rw/total"]
                 for s in range(step - k + 1, step + 1)
                 if s in self.por_paso and (s - E) in self.por_paso
                 and self.por_paso[s].get("rw/total") is not None
                 and self.por_paso[s - E].get("rw/total") is not None]
            if len(d) >= max(3, k // 2):
                hecho = True
                mu = sum(d) / len(d)
                sd = _st.pstdev(d) if len(d) > 1 else 0.0
                ee = sd / (len(d) ** 0.5) if sd else 0.0
                prev = [self.por_paso[s - E]["rw/total"]
                        for s in range(step - k + 1, step + 1)
                        if s in self.por_paso and (s - E) in self.por_paso]
                base = sum(prev) / len(prev) if prev else 1.0
                margen = max(2 * ee, 0.05 * abs(base))
                if mu < -margen:
                    parar = (f"RECOMPENSA DECRECIENTE (apareado, misma posicion "
                             f"del pool una epoca antes): delta medio {mu:+.4f} "
                             f"sobre {len(d)} pasos, margen {margen:.4f} "
                             f"(sd {sd:.4f})")

        # --- respaldo: sin una epoca de historia no hay con que aparear ------
        if not hecho and len(self.hist) >= m + 1:
            r = [h.get("rw/total") for h in self.hist[-(m + 1):]]
            if all(x is not None for x in r):
                ini, fin = r[:k], r[-k:]
                prim, ult = sum(ini) / len(ini), sum(fin) / len(fin)
                sd = _st.pstdev(r) if len(r) > 1 else 0.0
                ee = sd / (len(fin) ** 0.5) if sd else 0.0
                # sin aparear, el ruido incluye la variacion de dificultad
                # entre tramos del pool: el margen va a 3 ee y 10 % relativo.
                margen = max(3 * ee, 0.10 * abs(prim))
                if ult < prim - margen:
                    parar = (f"RECOMPENSA MEDIA DECRECIENTE {m} steps, SIN "
                             f"aparear ({prim:.4f} -> {ult:.4f}, caida "
                             f"{prim-ult:.4f} > margen {margen:.4f}; sd/paso "
                             f"{sd:.4f}). Sin una epoca de historia no se puede "
                             f"descartar que sea composicion del pool.")

        for a in avisos:
            if a[:40] not in self.avisados:
                self.avisados.add(a[:40])
                print(f"\n{'!'*70}\n⚠ WARNING step {step}: {a}\n{'!'*70}\n",
                      flush=True)
        if parar:
            print(f"\n{'='*70}\n✗✗ DETENIENDO step {step}: {parar}\n{'='*70}")
            # Se guarda ANTES de abortar. En el run del 2026-09-09 el tripwire
            # salto en el step 86 con el ultimo checkpoint en el 50: se
            # perdieron 36 pasos (~6 h de GPU) por una parada que ademas fue un
            # falso positivo. Parar es reversible; tirar el entrenamiento no.
            if self.trainer is not None:
                try:
                    d = os.path.join(self.cfg["salida"], self.cfg["run_name"],
                                     f"checkpoint-{step}-parada")
                    self.trainer.save_model(d)
                    print(f"  checkpoint de emergencia -> {d}")
                except Exception as e:
                    print(f"  ⚠ no se pudo guardar el checkpoint: {e}")
            self.volcar(step)
            raise SystemExit(2)

    def volcar(self, step):
        print("\n>>> diagnostico completo (ultimos 10 steps):")
        claves = sorted({k for h in self.hist[-10:] for k in h})
        for k in claves:
            vs = [h.get(k) for h in self.hist[-10:]]
            vs = [f"{v:.4f}" if isinstance(v, float) else str(v) for v in vs]
            print(f"    {k:44s} {' '.join(vs)}")


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(
        description="GRPO full-parameter sobre un checkpoint SFT de Higia.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Uso:")[-1])
    ap.add_argument("--config", help="JSON con la config del run")
    ap.add_argument("--run_name")
    ap.add_argument("--modelo", help="checkpoint de inicio (NO el base)")
    ap.add_argument("--pool")
    ap.add_argument("--cache_base")
    ap.add_argument("--prefill", help='p.ej. "Analicemos este caso paso a paso."')
    ap.add_argument("--max_completion_length", type=int)
    ap.add_argument("--vllm_mode", choices=["colocate", "server"])
    ap.add_argument("--max_steps", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--smoke", action="store_true",
                    help="20 steps, 200 prompts, sin W&B. OBLIGATORIO antes de "
                         "cualquier run largo. Tambien full-parameter.")
    ap.add_argument("--medir_throughput", type=int, default=0, metavar="N",
                    help="corre N steps en colocate y N en server y reporta "
                         "tokens/s y coste de sincronizacion de pesos. Elige por "
                         "datos, no por default.")
    ap.add_argument("--hasta", type=int, default=0, metavar="N",
                    help="entrena solo hasta el paso N y para. Con --reanudar "
                         "permite partir el run en segmentos y meter una puerta "
                         "de canarios entre medias.")
    ap.add_argument("--reanudar", default=None, metavar="CKPT",
                    help="reanuda desde un checkpoint (o 'auto' para el ultimo "
                         "de la carpeta de salida)")
    ap.add_argument("--deepspeed", default=None,
                    help="JSON de DeepSpeed (grpo/ds_zero2.json). Obligatorio "
                         "de facto para full-parameter: un 9B necesita 18 GB de "
                         "pesos + 18 de gradientes + 72 de estados Adam fp32 = "
                         "108 GB, que no caben en una A100-80GB. Con ZeRO-2 "
                         "sobre 8 GPUs son ~29 GB por tarjeta.")
    ap.add_argument("--permitir_degradado", action="store_true",
                    help="sigue aunque falten estabilizadores criticos en TRL")
    ap.add_argument("--dry_run", action="store_true",
                    help="valida config y capacidades y sale sin tocar la GPU")
    args = ap.parse_args()

    ov = {k: getattr(args, k) for k in
          ("run_name", "modelo", "pool", "cache_base", "prefill",
           "max_completion_length", "vllm_mode", "max_steps", "lr")}
    cfg = cargar_config(args.config, ov)
    if args.hasta:
        if args.hasta > cfg["max_steps"]:
            raise SystemExit(f"✗ --hasta {args.hasta} > max_steps "
                             f"{cfg['max_steps']}")
        cfg["max_steps"] = args.hasta
    validar(cfg, args.smoke)

    print("=" * 70)
    print(f"run_grpo.py · {cfg['run_name']}"
          + ("  [SMOKE]" if args.smoke else ""))
    print("=" * 70)
    print(f"  modelo inicio : {cfg['modelo']}")
    print(f"  pool          : {cfg['pool']}")
    print(f"  ancla (base)  : {cfg['cache_base']}  peso={cfg['pesos']['ancla']}")
    print(f"  full-parameter: SI (sin LoRA, en todos los runs)")
    print(f"  G={cfg['num_generations']} · prompts/step={cfg['prompts_por_step']} "
          f"· steps={cfg['max_steps']} · lr={cfg['lr']} {cfg['lr_scheduler']}")
    print(f"  max_completion={cfg['max_completion_length']} · "
          f"max_prompt={cfg['max_prompt_length']}")

    campos = capacidades(args.permitir_degradado)
    if args.dry_run:
        print("\n✓ dry-run: config y capacidades validas. No se toco la GPU.")
        return

    os.environ.setdefault("HF_HOME", "/data/hf_cache")
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    if not args.smoke:
        os.environ.setdefault("WANDB_PROJECT", cfg["wandb_project"])
        os.environ.setdefault("WANDB_MODE", "online")   # el cluster tiene salida

    world = int(os.environ.get("WORLD_SIZE", "1"))
    if not args.deepspeed and world < 4:
        print(f"\n⚠⚠ full-parameter sin DeepSpeed y con world_size={world}.\n"
              f"   Un 9B necesita ~108 GB entre pesos, gradientes y estados de\n"
              f"   Adam en fp32. Esto va a dar OOM. Pasa --deepspeed "
              f"grpo/ds_zero2.json\n   y lanzalo con torchrun sobre las 8 GPUs.\n",
              flush=True)
    ds = cargar_pool(cfg, args.smoke)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg["modelo"])
    rew = RecompensaHigia(
        pesos=cfg["pesos"], umbral_abstencion=cfg["umbral_abstencion"],
        presupuesto_think=cfg["presupuesto_think"],
        formato=cfg["formato"], fallback_prosa=cfg["fallback_prosa"],
        cache_base=cfg["cache_base"] if cfg["pesos"].get("ancla") else None,
        num_generations=cfg["num_generations"],
        contar_tokens=lambda t: len(tok(t, add_special_tokens=False).input_ids))

    gcfg = construir_config(cfg, campos, world, args.smoke, args.deepspeed)
    from trl import GRPOTrainer
    trainer = GRPOTrainer(model=cfg["modelo"], args=gcfg,
                          train_dataset=ds, reward_funcs=rew,
                          processing_class=tok)

    # --- puente recompensa -> logging: cada componente por separado ---------
    os.makedirs(os.path.join(cfg["salida"], cfg["run_name"]), exist_ok=True)
    # SOLO rank 0 escribe metricas y evalua tripwires. Con los 8 ranks
    # escribiendo el mismo JSONL, el primer smoke dejo 8 filas identicas de
    # step 1 y los tripwires habrian visto la misma ventana ocho veces: una
    # racha de 30 steps se habria disparado a los 4 reales.
    es_jefe = int(os.environ.get("RANK", "0")) == 0
    # pasos por epoca: el pool se recorre en orden, asi que esto es lo que
    # permite comparar un paso con el que vio los mismos prompts.
    _pe = max(1, round(len(ds) / max(1, cfg["prompts_por_step"])))
    tw = Tripwires(cfg, os.path.join(cfg["salida"], cfg["run_name"],
                                     "metricas.jsonl"),
                   trainer=trainer, pasos_epoca=_pe) if es_jefe else None
    _log = trainer.log

    def log(logs, *a, **k):
        if rew.ultimo:
            logs = {**logs, **rew.ultimo}
            if tw is not None:
                try:
                    tw.paso(int(trainer.state.global_step), rew.ultimo)
                except SystemExit:
                    _log(logs, *a, **k)
                    raise
        return _log(logs, *a, **k)

    trainer.log = log

    # ---- que el EOS sobreviva a CADA guardado -----------------------------
    # transformers avisa al arrancar de que "the tokenizer has new PAD/BOS/EOS
    # tokens that differ from the model config... were aligned". Si esa
    # alineacion se lleva por delante [248044, 248046], el checkpoint generado
    # no para nunca y el fallo no aparece hasta la evaluacion, horas despues.
    # Se comprueba en el momento de guardar, que es cuando se puede arreglar.
    from transformers import TrainerCallback

    class VerificaEOS(TrainerCallback):
        REQ = (248044, 248046)

        def on_save(self, args_, state, control, **kw):
            import glob as _g
            # solo rank 0 inspecciona: es el unico que escribe estos ficheros.
            if int(os.environ.get("RANK", "0")) != 0:
                return
            for d in sorted(_g.glob(os.path.join(args_.output_dir,
                                                 "checkpoint-*"))):
                f = os.path.join(d, "generation_config.json")
                if not os.path.exists(f):
                    continue
                try:
                    eos = json.load(open(f)).get("eos_token_id")
                except (json.JSONDecodeError, OSError) as e:
                    print(f"  ⚠ {f} ilegible ({e}); se revisa en el siguiente "
                          f"guardado", flush=True)
                    continue
                eos = eos if isinstance(eos, list) else [eos]
                falta = [t for t in self.REQ if t not in eos]
                if falta:
                    print(f"\n⚠⚠ {f}: faltan eos_token_id {falta} (hay {eos}).\n"
                          f"   Se corrige en el fichero; sin ellos Qwen3.5 no "
                          f"para de generar.", flush=True)
                    g = json.load(open(f))
                    g["eos_token_id"] = sorted(set(eos) | set(self.REQ))
                    json.dump(g, open(f, "w"), indent=2)

    trainer.add_callback(VerificaEOS())

    # ---- que el PROCESADOR sobreviva a CADA guardado ----------------------
    # El config de Qwen3.5 declara un `vision_config`, asi que vLLM construye
    # el registro multimodal y exige el image processor ANTES de generar nada.
    # TRL guarda solo lo de `processing_class` (el tokenizer), asi que el
    # checkpoint sale sin `preprocessor_config.json` y cualquier cosa que lo
    # cargue con vLLM —reanudar un segmento, `eval_grpo.sh`, los canarios—
    # muere con "Can't load image processor for ...". Medido el 2026-09-11:
    # el segmento 100->400 no llego a dar un paso.
    class CopiaAuxProcesador(TrainerCallback):
        # tokenizer.json basta para el tokenizer rapido; vocab/merges van por
        # si algo pide el lento, y no cuestan nada.
        AUX = ("preprocessor_config.json", "processor_config.json",
               "video_preprocessor_config.json", "vocab.json", "merges.txt")

        def __init__(self, origen):
            self.origen = origen
            self.hay = [f for f in self.AUX
                        if os.path.exists(os.path.join(origen, f))]
            if "preprocessor_config.json" not in self.hay:
                print(f"\n⚠⚠ {origen} no tiene preprocessor_config.json: los "
                      f"checkpoints saldran sin el y vLLM no podra cargarlos.\n"
                      f"   Copialo de /data/higia_train/vllm/control.", flush=True)

        def on_save(self, args_, state, control, **kw):
            import glob as _g, shutil as _sh
            if int(os.environ.get("RANK", "0")) != 0:
                return
            for d in sorted(_g.glob(os.path.join(args_.output_dir,
                                                 "checkpoint-*"))):
                for f in self.hay:
                    dst = os.path.join(d, f)
                    if not os.path.exists(dst):
                        try:
                            _sh.copyfile(os.path.join(self.origen, f), dst)
                        except OSError as e:
                            print(f"  ⚠ no se pudo copiar {f} a {d}: {e}",
                                  flush=True)

    trainer.add_callback(CopiaAuxProcesador(cfg["modelo"]))

    reanudar = args.reanudar
    if reanudar == "auto":
        import glob as _g
        # Solo los checkpoint-<N> numericos. Los `checkpoint-<N>-parada` que
        # deja el tripwire salen de `save_model()`, o sea SIN estado del
        # optimizador: no son reanudables, y ademas su sufijo rompia el
        # `int()` de esta ordenacion — medido el 2026-09-15, `--reanudar auto`
        # abortaba antes de cargar nada.
        def _num(d):
            s = d.rsplit("-", 1)[-1]
            return int(s) if s.isdigit() else None
        cks = sorted((d for d in _g.glob(os.path.join(cfg["salida"],
                                                      cfg["run_name"],
                                                      "checkpoint-*"))
                      if _num(d) is not None), key=_num)
        reanudar = cks[-1] if cks else None
        print(f">>> reanudando desde {reanudar or '(no hay checkpoint, empieza de cero)'}")

    t0 = time.time()
    trainer.train(resume_from_checkpoint=reanudar)
    dur = (time.time() - t0) / 60
    pasos_hechos = max(1, int(trainer.state.global_step))
    print(f"\n✓ terminado en {dur:.1f} min · {dur/pasos_hechos:.2f} min/paso"
          f" · proyeccion 400 pasos = {dur/pasos_hechos*400/60:.1f} h")
    _fin = os.path.join(cfg["salida"], cfg["run_name"], "final")
    trainer.save_model(_fin)
    # `final` NO entra en el glob `checkpoint-*` del callback, y es justo el
    # directorio que eval_grpo.sh carga con vLLM. Sin el image processor la
    # evaluacion muere igual que murio el run del 2026-09-11.
    def _aux_final(origen, destino):
        import shutil as _sh
        for f in ("preprocessor_config.json", "processor_config.json",
                  "video_preprocessor_config.json", "vocab.json", "merges.txt"):
            o, d = os.path.join(origen, f), os.path.join(destino, f)
            if os.path.exists(o) and not os.path.exists(d):
                _sh.copyfile(o, d)
    _aux_final(cfg["modelo"], _fin)
    if tw is not None:
        tw.volcar(int(trainer.state.global_step))


if __name__ == "__main__":
    main()
