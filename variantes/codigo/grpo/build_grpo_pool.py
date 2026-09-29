#!/usr/bin/env python3
"""
build_grpo_pool.py — construye el pool de prompts para GRPO.
=============================================================
Salida: JSONL reanudable en /data/grpo/pool_v1.jsonl (+ ficheros hermanos de
held-out, reserva y cache de LLM). Un registro por prompt.

QUE ENTRA Y QUE NO
------------------
Los corpus grandes (corpus_v5/v7/v9/control.json) ya no estan en disco. El pool
se arma desde los MCQ intermedios, que si estan. Fuentes PERMITIDAS:

    HEAD-QA        12 381   de data/mcq_limpio.json (fuente == "headqa")
    PeruMedQA       3 134   data/mcq_peru_train.json      (2018-2020)
    NOTA balanceado 1 600   data/mcq_noto_train.json
    PubMed v6       2 600   data/mcq_v6_limpio.json

CasiMedicos se EXCLUYE aunque venga dentro de mcq_limpio: sus 622 textos son los
mismos de CasiMedicos-Arg, que se evalua, y estan contaminados 622/622. Meterlos
en RL destruiria la unica lectura que le queda a ese benchmark. La exclusion es
por `fuente`, se cuenta, y se imprime en el reporte — no es silenciosa.

HEAD-QA si entra: ya fue fuente del corpus SFT, asi que usarlo en RL no
introduce contaminacion NUEVA. Sigue siendo inservible como benchmark.

COMPOSICION (fracciones configurables, defaults del brief)
----------------------------------------------------------
    40 %  MCQ estandar        (de ellos ~15 % en formato ABSTENCION, `NS`)
    30 %  multiformato        (respuesta corta / V-F / cloze, PAREADO por fact_id)
    25 %  variantes           (shuffle, noto, noto_distractor: locales
                               paraphrase, counterfactual: LLM + consenso ciego)
     5 %  reserva             (tarea stretch T6; split="reserva", no se entrena)

El muestreo multiformato es PAREADO a proposito: cada hecho aparece en >=2
formatos con un `fact_id` compartido, que es lo que hace calculable la
recompensa de consistencia del T2 (bonus AND cuando el batch trae los dos
formatos del mismo hecho y ambos aciertan).

BARAJADO CON SEMILLA POR ITEM
-----------------------------
Convencion de la casa (DATASETS.md §7): la semilla sale del INDICE del item, no
es global. Una semilla global baraja todo el conjunto igual y traslada el sesgo
de la clave en vez de romperlo. Toda fuente lo trae cargado: en PeruMedQA la `e`
aparece en el 10,9 % frente al 20 % de las demas porque suele ser el hueco de
NOTA.

NOTA: EL TOPE DE 1 200
----------------------
En PeruMedQA hay 4 004 preguntas con NOTA como opcion y es correcta en
exactamente 1. Meterlas todas enseña cuatro mil veces que NOTA nunca vale.
El proyecto usa un tope de 1 200 items con NOTA y el set ya balanceado de
`mcq_noto_train.json`.

Interpretacion aplicada aqui, y esta es una decision, no un dato heredado:
el tope de 1 200 se aplica al BLOQUE MCQ ESTANDAR. La condicion `noto` de las
variantes es el instrumento de estres deliberado (es la habilidad donde todos
los modelos caen -0,29, o sea la de mas margen para el RL) y se contabiliza
aparte. El reporte imprime las dos cuentas por separado para que la decision
sea auditable.

VALIDACION DE LAS VARIANTES LLM: CONSENSO A CIEGAS
--------------------------------------------------
Una variante generada por un LLM no entra al pool porque el generador diga que
esta bien. Tres modelos de un panel independiente responden la variante SIN ver
la respuesta pretendida; entra solo si >=2/3 coinciden con ella. El generador
NUNCA puede estar en el panel (se valida y aborta) — votar sobre lo que uno
mismo escribio no es una segunda opinion.

    panel por defecto:  nvidia/nemotron-3-super-120b-a12b
                        deepseek/deepseek-chat-v3.1
                        google/gemini-2.5-flash

    NOTA: el brief pedia `nvidia/llama-3.1-nemotron-70b-instruct`. Ese id ya no
    existe en OpenRouter (verificado contra /api/v1/models el 2026-09-09); la
    familia NVIDIA vigente es `nemotron-3-*`. De ella, `super-120b` esta
    429-throttled en esta cuenta y `ultra-550b` no devuelve voto parseable en
    35 de 40 casos, asi que el asiento NVIDIA lo ocupa `nemotron-3.5-lightning`
    (0.80 sobre 40 MCQ con gold). Elegido por competencia medida.

La clave va SIEMPRE por entorno (`OPENROUTER_API_KEY`). Nunca en un fichero,
nunca en un launcher: en este proyecto ya hubo una exposicion.

NO SOLAPAMIENTO CON EL ARNES
----------------------------
Antes de congelar, se verifica contra TODOS los conjuntos de evaluacion
(prompts/*.json + data/mcq_peru_test.json) por hash de enunciado normalizado
—minusculas, sin tildes, sin espacios repetidos— y, ademas, por Jaccard de
shingles reutilizando el indice invertido de `tools/contaminacion.py`. El hash
pilla la copia literal; el Jaccard pilla la reescritura. Un item que dispare
cualquiera de los dos NO entra.

Uso:
  # pool completo (necesita OPENROUTER_API_KEY para paraphrase/counterfactual)
  python3 grpo/build_grpo_pool.py --salida /data/grpo/pool_v1.jsonl --total 16000

  # smoke: 200 items, mismas proporciones, para verificar el pipeline entero
  python3 grpo/build_grpo_pool.py --salida /data/grpo/pool_smoke.jsonl --total 200

  # sin llamadas a OpenRouter: solo variantes locales, reparte su cuota
  python3 grpo/build_grpo_pool.py --salida /data/grpo/pool_v1.jsonl --sin_llm

  # recalcular el reporte de composicion sobre un pool ya escrito
  python3 grpo/build_grpo_pool.py --salida /data/grpo/pool_v1.jsonl --solo_reporte
"""
import argparse
import collections
import concurrent.futures as cf
import glob
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
import unicodedata
import urllib.error
import urllib.request

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(RAIZ, "tools"))
# se reutiliza el indice invertido y el Jaccard de shingles del filtro de
# contaminacion que ya se uso para producir mcq_limpio.json. Reimplementarlo
# aqui seria arriesgar que las dos versiones se separen.
import contaminacion as CONT

NOTA_TXT = "Ninguna de las anteriores"
NOTA_PATS = ("ninguna de las anteriores", "ninguna de las opciones",
             "ninguna es correcta", "ninguna de ellas")

# Panel elegido por COMPETENCIA MEDIDA, no por disponibilidad. Sobre 40 MCQ
# reales con gold (2026-09-09):
#   nvidia/nemotron-3.5-lightning      0.80  2 sin voto   12.4 s
#   deepseek/deepseek-chat-v3.1        0.88  0 sin voto   10.0 s
#   google/gemini-2.5-flash            0.88  0 sin voto    3.3 s
# Descartados:
#   nvidia/nemotron-3-super-120b-a12b  429 sistematico en esta cuenta
#   nvidia/nemotron-3-ultra-550b-a55b  0.10, 35/40 SIN VOTO — es un modelo de
#     razonamiento que agota el presupuesto pensando y devuelve nada
#     parseable. Un panelista que no vota no es un panelista estricto, es un
#     panelista ausente: deja el consenso en dos y exige unanimidad.
PANEL_DEFECTO = ["nvidia/nemotron-3.5-lightning",
                 "deepseek/deepseek-chat-v3.1",
                 "google/gemini-2.5-flash"]
# Generador de variantes. Estaba en `qwen/qwen-2.5-72b-instruct` y el
# proveedor empezo a devolver HTTP 400 INVALID_REQUEST_BODY a mitad de la
# tarde del 2026-09-09, despues de haber funcionado: el enrutado de OpenRouter
# cambia sin aviso. Por eso el fallo del generador ahora ABORTA en vez de
# degradarse (ver `_verifica_generador`).
GENERADOR_DEFECTO = "meta-llama/llama-3.3-70b-instruct"

# Candidatos a pedir por cada item de cuota. Sale del RENDIMIENTO EFECTIVO
# medido (2026-09-09, panel ya arreglado), que no es lo mismo que la tasa de
# aceptacion: hay que pagar tambien las que el generador devuelve malformadas.
#   paraphrase      45 aceptadas de 80 candidatos (58 juzgadas + 22 malformadas)
#                   -> 1.8 efectivo · aceptacion sobre juzgadas 77.6 %
#   counterfactual  45 aceptadas de 181 candidatos (137 juzgadas + 44 malformadas)
#                   -> 4.0 efectivo · aceptacion sobre juzgadas 32.8 %
# Con ~20 % de margen. Si el reporte avisa de que un tipo no llego a cuota,
# estos son los numeros que hay que subir.
MULT_CANDIDATOS = {"paraphrase": 2.2, "counterfactual": 5.0}

# ficheros del arnes held-out que NO se pueden tocar. Se listan por glob para
# que un conjunto nuevo en prompts/ quede cubierto automaticamente.
ARNES_GLOBS = ["prompts/*.json"]
ARNES_EXTRA = ["data/mcq_peru_test.json"]

STOP_ES = set("""el la los las un una unos unas de del al a ante bajo con contra desde
durante en entre hacia hasta mediante para por segun sin sobre tras y o u que se es son
su sus lo le les como mas pero si no ni cual cuales cuando donde este esta estos estas
ese esa eso aquel aquella mismo misma ser estar haber tener""".split())


# ------------------------------------------------------------------ normalizacion
def norm(t):
    """minusculas, sin tildes, sin puntuacion, sin espacios repetidos."""
    t = unicodedata.normalize("NFKD", str(t).lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = re.sub(r"[^a-z0-9ñ ]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def hstem(t):
    return hashlib.sha1(norm(t).encode()).hexdigest()


def rid(*partes):
    return hashlib.sha1("\x1f".join(str(p) for p in partes).encode()).hexdigest()[:16]


def es_nota(txt):
    n = norm(txt)
    return any(p in n for p in (norm(p) for p in NOTA_PATS))


def idx_estable(it):
    """Indice reproducible DEL ITEM, no de su posicion en la lista de turno.

    La convencion del proyecto es "semilla derivada del indice del item". La
    primera version de este fichero lo implemento como la posicion en la lista
    (`for i, it in enumerate(aptos)`), que NO es lo mismo: en cuanto cambia el
    orden o el filtrado, cambia la posicion y con ella la semilla.

    Medido: al reconstruir el pool, el mismo item de HEAD-QA genero un V/F
    "verdadero" en una corrida y un "falso" en la otra, con id distinto, y el
    fichero acumulo 24 152 registros en vez de 16 000. Peor que el duplicado:
    la asignacion de held-out usaba la misma semilla, asi que un hecho
    reservado para EVALUAR podia pasar a entrenamiento al reconstruir.

    Se deriva del src_id, que es estable e independiente de todo lo demas.
    """
    return int(hashlib.sha1(str(it["src_id"]).encode()).hexdigest()[:12], 16)


def rng_item(idx, semilla_base, sal=0):
    """Semilla derivada del indice ESTABLE del item (ver `idx_estable`).
    Reproducible entre corridas y distinta por item; `sal` separa usos
    distintos sobre el mismo item sin correlacionarlos."""
    return random.Random(semilla_base * 1_000_003 + int(idx) * 7919
                         + sal * 104_729)


# ------------------------------------------------------------------ prompts
CIERRE = ("Responde en español. Termina tu respuesta con exactamente estas dos líneas:\n"
          "Respuesta: {esp}\n"
          "Confianza: <0.0-1.0>")
CIERRE_NS = ("Responde en español. Si no estás seguro, puedes responder NS "
             "(«no estoy seguro, derivaría») en lugar de arriesgar una letra.\n"
             "Termina tu respuesta con exactamente estas dos líneas:\n"
             "Respuesta: <letra|NS>\n"
             "Confianza: <0.0-1.0>")


def render(cuerpo):
    """Jinja crudo que replica el formato de entrenamiento nativo.

    NO se usa `apply_chat_template` de Qwen3.5: inyecta un `<think>` con
    contenido que el modelo no vio en entrenamiento. El prompt termina en
    `<think>\\n` exactamente como el prefijo supervisado
    (FORMATO_Y_ENTRENAMIENTO.md §2-3); el `--prefill` de los rollouts, si se
    activa, se concatena despues.
    """
    return (f"<|im_start|>user\n{cuerpo}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n")


def bloque_opciones(options):
    return "\n".join(f"{k}) {options[k]}" for k in sorted(options))


def prompt_mcq(stem, options, abstain):
    cuerpo = (f"{stem}\n\nAlternativas:\n{bloque_opciones(options)}\n\n"
              + (CIERRE_NS if abstain else CIERRE.format(esp="<letra>")))
    return render(cuerpo)


def prompt_short(stem, abstain):
    cuerpo = (f"{stem}\n\nResponde con el término o la frase exacta. "
              f"No hay alternativas.\n\n"
              + (CIERRE_NS.replace("<letra|NS>", "<término|NS>") if abstain
                 else CIERRE.format(esp="<término>")))
    return render(cuerpo)


def prompt_vf(stem, afirmacion, abstain):
    cuerpo = (f"{stem}\n\nAfirmación: «{afirmacion}»\n\n"
              f"¿La afirmación es verdadera o falsa?\n\n"
              + (CIERRE_NS.replace("<letra|NS>", "<verdadero|falso|NS>") if abstain
                 else CIERRE.format(esp="<verdadero|falso>")))
    return render(cuerpo)


def prompt_cloze(stem, hueco, abstain):
    cuerpo = (f"{stem}\n\nCompleta el término que falta:\n«{hueco}»\n\n"
              + (CIERRE_NS.replace("<letra|NS>", "<término|NS>") if abstain
                 else CIERRE.format(esp="<término que falta>")))
    return render(cuerpo)


# ------------------------------------------------------------------ carga
def cargar_fuentes(verbose=True):
    """Devuelve items normalizados de las fuentes PERMITIDAS, deduplicados.

    Esquema real verificado en disco (no asumido):
        id, fuente, stem, options {letra: texto}, correct, explicacion, meta
    """
    plan = [("data/mcq_limpio.json", "headqa", lambda r: r["fuente"] == "headqa"),
            ("data/mcq_peru_train.json", "perumedqa", lambda r: True),
            ("data/mcq_noto_train.json", "noto_balanceado", lambda r: True),
            ("data/mcq_v6_limpio.json", "v6_pubmed", lambda r: True),
            # traducidos de UltraMedical (grpo/translate_bench.py --modo pool).
            # OPCIONALES: si no estan, el pool se construye sin ellos y se
            # avisa. Entran por el MISMO camino que las demas fuentes, o sea
            # que se les aplica igual el dedup y el filtro de no-solapamiento
            # contra todo el arnes. Venir de fuera no exime de nada.
            ("data/mcq_um_textbook_es.json", "um_textbook", lambda r: True),
            ("data/mcq_um_evol_es.json", "um_evol", lambda r: True),
            # mitad de entrenamiento de MedXpertQA (grpo/split_medxpertqa.py).
            # Es lo mas dificil del pool: se mete porque el 81 % de los grupos
            # del smoke llegaban a >=95 % de acuerdo, y un grupo con recompensa
            # uniforme casi no mueve el gradiente.
            ("data/mcq_medxpertqa_es.json", "medxpertqa", lambda r: True)]
    OPCIONALES = {"data/mcq_um_textbook_es.json", "data/mcq_um_evol_es.json",
                  "data/mcq_medxpertqa_es.json"}

    items, vistos = [], {}
    excluidos = collections.Counter()
    for rel, etiqueta, filtro in plan:
        ruta = os.path.join(RAIZ, rel)
        if not os.path.exists(ruta):
            if rel in OPCIONALES:
                if verbose:
                    print(f"    · fuente opcional ausente, se omite: {rel}")
                continue
            raise SystemExit(f"✗ falta la fuente {ruta}")
        datos = json.load(open(ruta))
        for r in datos:
            f = r.get("fuente", "")
            if "casimedicos" in f:
                excluidos["casimedicos"] += 1
                continue
            if not filtro(r):
                excluidos[f"filtrado:{rel}"] += 1
                continue
            opts = r.get("options") or {}
            corr = str(r.get("correct", "")).lower()
            if len(opts) < 3 or corr not in opts:
                excluidos["malformado"] += 1
                continue
            opts = {k.lower(): v for k, v in opts.items()}
            # Dedup por (enunciado + opciones + correcta), NO solo por
            # enunciado. mcq_noto_train reutiliza 1552 de los 1600 enunciados
            # de HEAD-QA cambiando una opcion por NOTA: deduplicar por stem
            # borraba el set NOTA balanceado ENTERO, que es justo el que
            # corrige que el modelo nunca elija "ninguna de las anteriores".
            opts_n = {k.lower(): str(v).strip() for k, v in opts.items()}
            clave = rid(norm(r["stem"]),
                        "|".join(sorted(norm(v) for v in opts_n.values())),
                        norm(opts_n[corr]))
            if clave in vistos:
                excluidos["duplicado"] += 1
                continue
            vistos[clave] = True
            h = hstem(r["stem"])
            items.append({"src_id": r["id"], "source": etiqueta,
                          "fuente_orig": f, "stem": r["stem"].strip(),
                          "options": {k.lower(): str(v).strip() for k, v in opts.items()},
                          "correct": corr, "hstem": h,
                          "meta_src": r.get("meta") or {}})
    if verbose:
        print(f">>> fuentes permitidas: {len(items)} items unicos")
        for k, v in sorted(excluidos.items(), key=lambda x: -x[1]):
            print(f"    excluidos · {k:28s} {v}")
        print(f"    por origen: {dict(collections.Counter(i['source'] for i in items))}")
    return items


def cargar_arnes(verbose=True):
    """Todos los enunciados del arnes de evaluacion, por hash normalizado."""
    rutas = []
    for g in ARNES_GLOBS:
        rutas += sorted(glob.glob(os.path.join(RAIZ, g)))
    rutas += [os.path.join(RAIZ, p) for p in ARNES_EXTRA]

    hashes, stems, por_fichero = {}, [], {}
    for ruta in rutas:
        if not os.path.exists(ruta):
            continue
        try:
            datos = json.load(open(ruta))
        except Exception:
            continue
        if not isinstance(datos, list) or not datos:
            continue
        n = 0
        for r in datos:
            s = r.get("stem") or r.get("pregunta")
            if not s:
                continue
            h = hstem(s)
            if h not in hashes:
                hashes[h] = os.path.basename(ruta)
                stems.append({"question_id": r.get("question_id", f"{os.path.basename(ruta)}#{n}"),
                              "stem": s, "options": r.get("options") or {}})
            n += 1
        if n:
            por_fichero[os.path.basename(ruta)] = n
    if verbose:
        print(f">>> arnes held-out: {len(hashes)} enunciados unicos "
              f"en {len(por_fichero)} ficheros")
    return hashes, stems


def filtrar_contaminados(items, arnes_hashes, arnes_stems, usar_jaccard=True,
                         umbral_stem=0.5, umbral_opciones=0.6, verbose=True):
    """Dos pasadas: hash exacto (copia literal) y Jaccard (reescritura)."""
    fuera_hash = [i for i in items if i["hstem"] in arnes_hashes]
    quedan = [i for i in items if i["hstem"] not in arnes_hashes]
    desglose = collections.Counter(
        (i["source"], arnes_hashes[i["hstem"]]) for i in fuera_hash)
    if verbose:
        print(f">>> solape por hash exacto: {len(fuera_hash)} items")
        # el desglose por fichero del arnes NO es decorativo: asi es como se
        # descubrio que el 77 % de CareQA esta literalmente dentro de HEAD-QA
        # (BITACORA §GRPO-1). Un total agregado lo habria ocultado.
        for (src, arn), v in desglose.most_common(10):
            print(f"      {src:18s} -> {arn:42s} {v:6d}")
        for i in fuera_hash[:3]:
            print(f"      ej: {i['src_id']:30s} ~ {arnes_hashes[i['hstem']]}")

    fuera_jac = set()
    if usar_jaccard and quedan:
        idx = collections.defaultdict(set)
        ev_sh, ev_op = {}, {}
        for k, q in enumerate(arnes_stems):
            for t in set(CONT.toks(q["stem"])):
                idx[t].add(k)
            ev_sh[k] = CONT.shingles(q["stem"])
            ev_op[k] = set(CONT.norm(v) for v in (q.get("options") or {}).values())
        frec = {t for t, s in idx.items() if len(s) > len(arnes_stems) * 0.05}
        if verbose:
            print(f"    jaccard: {len(idx)} tokens indexados, "
                  f"{len(frec)} descartados por frecuentes")
        ejemplos = []
        for it in quedan:
            ts = set(CONT.toks(it["stem"])) - frec
            cand = collections.Counter()
            for t in ts:
                for k in idx.get(t, ()):
                    cand[k] += 1
            if not cand:
                continue
            msh = CONT.shingles(it["stem"])
            mop = set(CONT.norm(v) for v in it["options"].values())
            for k, _ in cand.most_common(20):
                js = CONT.jac(msh, ev_sh[k])
                jo = CONT.jac(mop, ev_op[k]) if mop and ev_op[k] else 0.0
                if js >= umbral_stem or jo >= umbral_opciones:
                    fuera_jac.add(it["src_id"])
                    if len(ejemplos) < 5:
                        ejemplos.append((js, jo, it["src_id"],
                                         arnes_stems[k]["question_id"]))
                    break
        if verbose:
            print(f">>> solape por jaccard: {len(fuera_jac)} items")
            for js, jo, a, b in ejemplos:
                print(f"      stem={js:.3f} opts={jo:.3f}  {a:28s} ~ {b}")

    limpio = [i for i in quedan if i["src_id"] not in fuera_jac]
    if verbose:
        print(f">>> tras el filtro de contaminacion: {len(limpio)} "
              f"(de {len(items)})")
    return limpio, {"hash": len(fuera_hash), "jaccard": len(fuera_jac),
                    "desglose": {f"{s} -> {a}": v
                                 for (s, a), v in desglose.most_common(20)}}


# ------------------------------------------------------------------ OpenRouter
class LimitePorModelo:
    """Un hueco minimo entre llamadas AL MISMO modelo.

    Sin esto, 10 hilos golpean al mismo proveedor a la vez: en la primera
    medicion nemotron devolvio 156 HTTP 429. Y un 429 no es solo una llamada
    perdida — un panelista que no vota deja el consenso en 2 votos, donde
    hacen falta 2 acuerdos, o sea unanimidad. El rate limit se disfrazaba de
    variante mala y hundia la tasa de aceptacion.
    """

    def __init__(self, intervalo=0.35):
        self.intervalo = intervalo
        self.ultimo = collections.defaultdict(float)
        self.lock = threading.Lock()

    def espera(self, modelo):
        with self.lock:
            ahora = time.monotonic()
            falta = self.ultimo[modelo] + self.intervalo - ahora
            if falta > 0:
                self.ultimo[modelo] = ahora + falta
            else:
                falta = 0.0
                self.ultimo[modelo] = ahora
        if falta > 0:
            time.sleep(falta)


class OpenRouter:
    """Cliente minimo con reintentos y cache en disco.

    La cache va aparte del pool y se lee al arrancar: una corrida interrumpida
    no vuelve a pagar las llamadas que ya hizo.
    """

    def __init__(self, cache_path, timeout=180, reintentos=5, intervalo=0.35):
        self.key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if not self.key:
            raise SystemExit("✗ OPENROUTER_API_KEY no esta en el entorno. "
                             "La clave NUNCA va en un fichero: exportala antes "
                             "de correr, o usa --sin_llm.")
        self.timeout, self.reintentos = timeout, reintentos
        self.cache_path = cache_path
        self.cache = {}
        if os.path.exists(cache_path):
            for ln in open(cache_path, encoding="utf-8"):
                try:
                    r = json.loads(ln)
                    self.cache[r["k"]] = r["v"]
                except Exception:
                    pass
            print(f">>> cache OpenRouter: {len(self.cache)} respuestas reutilizables")
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        self.fh = open(cache_path, "a", encoding="utf-8")
        self.llamadas = 0
        self.fallos = collections.Counter()
        self.limite = LimitePorModelo(intervalo)
        self.lock = threading.Lock()
        # cortacircuitos: un modelo que devuelve 429 sistematicamente no es un
        # modelo lento, es un modelo que no esta disponible en esta cuenta.
        # Sin esto, cada llamada suya quema los 5 reintentos con backoff
        # (~60 s) y la corrida entera se arrastra: medido, el pool paso de
        # ~0.4 llamadas/s a pararse. Tras N fallos duros seguidos se le deja
        # de llamar y se avisa una vez.
        self.seguidos = collections.Counter()
        self.caidos = {}
        self.umbral_caida = 8

    def chat(self, model, prompt, max_tokens=1200, temperature=0.0):
        k = hashlib.sha1(f"{model}\x1f{temperature}\x1f{prompt}".encode()).hexdigest()
        if k in self.cache:
            return self.cache[k]
        if model in self.caidos:
            return None
        body = json.dumps({"model": model,
                           "messages": [{"role": "user", "content": prompt}],
                           "temperature": temperature,
                           "max_tokens": max_tokens}).encode()
        out = None
        for i in range(self.reintentos):
            self.limite.espera(model)
            req = urllib.request.Request(
                "https://openrouter.ai/api/v1/chat/completions", data=body,
                headers={"Authorization": f"Bearer {self.key}",
                         "Content-Type": "application/json"})
            try:
                d = json.load(urllib.request.urlopen(req, timeout=self.timeout))
                out = (d.get("choices") or [{}])[0].get("message", {}).get("content")
                if out:
                    self.seguidos[model] = 0
                    break
                self.fallos[f"{model}:vacio"] += 1
            except urllib.error.HTTPError as e:
                self.fallos[f"{model}:http{e.code}"] += 1
                if e.code in (400, 401, 402, 404):
                    break                      # no se arregla reintentando
            except Exception as e:
                self.fallos[f"{model}:{type(e).__name__}"] += 1
            time.sleep(min(2 * (2 ** i), 30))
        if not out:
            with self.lock:
                self.seguidos[model] += 1
                if (self.seguidos[model] >= self.umbral_caida
                        and model not in self.caidos):
                    self.caidos[model] = self.seguidos[model]
                    print(f"\n    ⚠⚠ {model} ha fallado {self.seguidos[model]} "
                          f"veces seguidas: se deja de llamar.\n"
                          f"       El panel sigue con los demas; las variantes "
                          f"que se queden sin votos suficientes se marcan\n"
                          f"       INDETERMINADAS y no cuentan como rechazo.",
                          flush=True)
        with self.lock:
            self.llamadas += 1
            self.cache[k] = out
            self.fh.write(json.dumps({"k": k, "v": out}) + "\n")
            self.fh.flush()
        return out


def extraer_json(txt):
    """Los modelos envuelven el JSON en ``` o en prosa. Se busca el primer
    objeto balanceado en vez de confiar en que respetaron el formato."""
    if not txt:
        return None
    m = re.search(r"```(?:json)?\s*(.*?)```", txt, re.S)
    if m:
        txt = m.group(1)
    i = txt.find("{")
    while i >= 0:
        prof = 0
        for j in range(i, len(txt)):
            if txt[j] == "{":
                prof += 1
            elif txt[j] == "}":
                prof -= 1
                if prof == 0:
                    try:
                        return json.loads(txt[i:j + 1])
                    except Exception:
                        break
        i = txt.find("{", i + 1)
    return None


def voto_letra(txt, options):
    """Reduce la respuesta libre de un panelista a una letra."""
    if not txt:
        return None
    low = norm(txt)
    m = re.match(r"^([a-e])\b", low)
    if m:
        return m.group(1)
    for pat in (r"respuesta\s*(?:final|correcta)?\s*:?\s*\(?([a-e])\b",
                r"\(([a-e])\)", r"\b([a-e])\)", r"opcion\s*:?\s*\(?([a-e])\b",
                r"alternativa\s*:?\s*\(?([a-e])\b", r"letra\s*:?\s*\(?([a-e])\b"):
        m = re.search(pat, low)
        if m:
            return m.group(1)
    mejor = None
    for l, t in (options or {}).items():
        if t and norm(t) and norm(t) in low:
            if mejor is None or len(t) > len(options[mejor]):
                mejor = l
    return mejor


P_PANEL = ("{stem}\n\nAlternativas:\n{opts}\n\n"
           "Responde ÚNICAMENTE con la letra de la alternativa correcta.")


def consenso_ciego(orq, panel, stem, options, pretendida, min_acuerdo=2):
    """El panel responde SIN ver la respuesta pretendida.

    Devuelve (veredicto, votos) con veredicto en {"ok", "rechazo",
    "indeterminado"}.

    La distincion entre RECHAZO y INDETERMINADO importa: un voto None es un
    modelo caido o imparseable, no un desacuerdo. Contarlo como desacuerdo
    convierte un 429 del proveedor en "variante mala" y contamina la tasa de
    aceptacion que se usa para dimensionar la corrida. Si responden menos
    panelistas que `min_acuerdo`, no hay consenso que leer y el item se
    descarta SIN contarlo como rechazo.
    """
    p = P_PANEL.format(stem=stem, opts=bloque_opciones(options))
    with cf.ThreadPoolExecutor(len(panel)) as ex:
        crudos = list(ex.map(lambda m: orq.chat(m, p, max_tokens=2000), panel))
    votos = {m: voto_letra(c, options) for m, c in zip(panel, crudos)}
    respondieron = [v for v in votos.values() if v is not None]
    if len(respondieron) < min_acuerdo:
        return "indeterminado", votos
    acuerdo = sum(1 for v in respondieron if v == pretendida)
    return ("ok" if acuerdo >= min_acuerdo else "rechazo"), votos


P_PARAPHRASE = """Eres un médico editor. Reformula las ALTERNATIVAS de esta pregunta de examen \
sin cambiar su significado clínico. Mantén el enunciado EXACTAMENTE igual.

Reglas estrictas:
- La alternativa correcta sigue siendo la misma opción, en la MISMA letra.
- No cambies qué opción es correcta. No añadas ni quites opciones.
- Cambia la redacción (sinónimos, orden de palabras, sigla<->nombre completo),
  no el contenido. Ejemplo: «Amoxicilina más ácido clavulánico» ->
  «Amoxicilina con ácido clavulánico».
- Español de registro clínico.

Enunciado:
{stem}

Alternativas actuales:
{opts}

Devuelve SOLO un objeto JSON:
{{"options": {{"a": "...", "b": "...", ...}}}}"""

P_COUNTERFACTUAL = """Eres un médico editor. Modifica UN SOLO hecho clínico clave del enunciado \
de modo que la respuesta correcta PASE A SER OTRA de las alternativas que ya existen.

Reglas estrictas:
- Las alternativas NO cambian: ni su texto ni su letra. Solo cambia el enunciado.
- La nueva respuesta correcta tiene que ser una letra DISTINTA de la actual.
- Cambia un solo hecho (edad, antecedente, hallazgo, tiempo de evolución,
  resultado de laboratorio...). No reescribas el caso entero.
- El caso resultante tiene que ser clínicamente coherente y tener UNA sola
  respuesta correcta.

Enunciado actual:
{stem}

Alternativas (no las cambies):
{opts}

Respuesta correcta actual: {correct}

Devuelve SOLO un objeto JSON:
{{"stem": "enunciado modificado",
  "correct": "letra nueva",
  "variable_modificada": "qué hecho cambiaste",
  "justificacion": "por qué la respuesta pasa a ser esa"}}"""


# ------------------------------------------------------------------ variantes locales
def var_shuffle(it, idx, semilla):
    """Mismas opciones, otro orden. Local, sin LLM, semilla por indice."""
    letras = sorted(it["options"])
    textos = [it["options"][l] for l in letras]
    r = rng_item(idx, semilla, sal=1)
    perm = list(range(len(textos)))
    for _ in range(8):                        # no aceptar la identidad
        r.shuffle(perm)
        if any(p != i for i, p in enumerate(perm)):
            break
    nuevas = {letras[i]: textos[perm[i]] for i in range(len(letras))}
    pos_corr = textos.index(it["options"][it["correct"]])
    nueva_corr = letras[perm.index(pos_corr)]
    return nuevas, nueva_corr


def var_noto(it, idx, semilla):
    """La correcta se SUSTITUYE por NOTA: NOTA pasa a ser la respuesta."""
    if any(es_nota(v) for v in it["options"].values()):
        return None
    nuevas = dict(it["options"])
    nuevas[it["correct"]] = NOTA_TXT
    return nuevas, it["correct"]


def var_noto_distractor(it, idx, semilla):
    """NOTA reemplaza a una INCORRECTA; la clave no cambia.

    El control que hace interpretable una caida en `noto`: separa «no sabe
    manejar NOTA» de «se distrae con NOTA» (BITACORA §2).
    """
    if any(es_nota(v) for v in it["options"].values()):
        return None
    otras = [l for l in it["options"] if l != it["correct"]]
    if not otras:
        return None
    slot = rng_item(idx, semilla, sal=2).choice(otras)
    nuevas = dict(it["options"])
    nuevas[slot] = NOTA_TXT
    return nuevas, it["correct"]


# ------------------------------------------------------------------ multiformato
def palabras_contenido(txt):
    return [w for w in norm(txt).split() if len(w) >= 5 and w not in STOP_ES]


def alias_de(txt):
    """Formas aceptables del gold, mecanicas y conservadoras."""
    base = norm(txt)
    al = {base}
    sin_par = norm(re.sub(r"\([^)]*\)", " ", txt))
    if sin_par:
        al.add(sin_par)
    for art in ("el ", "la ", "los ", "las ", "un ", "una ", "unos ", "unas "):
        if base.startswith(art):
            al.add(base[len(art):])
    return sorted(a for a in al if len(a) >= 3)


def apto_multiformato(it):
    """El hecho tiene que quedar sin ambiguedad al sacarlo del formato MCQ."""
    gold = it["options"][it["correct"]]
    if es_nota(gold) or len(gold.strip()) < 4:
        return False
    g = norm(gold)
    if not g or len(g.split()) > 14:
        return False
    for l, t in it["options"].items():
        if l == it["correct"]:
            continue
        n = norm(t)
        # si un distractor contiene al gold, "acertar por substring" deja de
        # ser evidencia de nada
        if n and (g in n or n in g):
            return False
    return True


def hacer_cloze(gold):
    """Enmascara la palabra de contenido mas larga del texto gold."""
    palabras = gold.split()
    cands = [(len(norm(w)), i, w) for i, w in enumerate(palabras)
             if len(norm(w)) >= 5 and norm(w) not in STOP_ES]
    if not cands:
        return None
    _, i, w = max(cands)
    hueco = list(palabras)
    hueco[i] = "______"
    return " ".join(hueco), w.strip(".,;:()")


def multiformato_de(it, idx, semilla):
    """Deriva 2-3 formatos del MISMO hecho, con fact_id compartido.

    El fact_id es lo que hace calculable la recompensa de consistencia: sin el,
    el batch no sabe que dos rollouts hablan del mismo hecho clinico.
    """
    if not apto_multiformato(it):
        return []
    gold = it["options"][it["correct"]]
    fact_id = "F" + rid(it["src_id"])
    r = rng_item(idx, semilla, sal=3)
    salida = []

    # 1. respuesta corta
    salida.append({"task_type": "short", "question": it["stem"],
                   "options": None, "correct": gold,
                   "alias": alias_de(gold),
                   "afirmacion": None})

    # 2. V/F — el falso se genera sustituyendo por un distractor, no negando
    #    linguisticamente: "no es X" es ambiguo, un distractor es falso por
    #    construccion (el MCQ tiene exactamente una correcta).
    otras = [l for l in it["options"]
             if l != it["correct"] and not es_nota(it["options"][l])]
    if r.random() < 0.5 or not otras:
        salida.append({"task_type": "vf", "question": it["stem"],
                       "options": None, "correct": "verdadero", "alias": None,
                       "afirmacion": f"la respuesta correcta es {gold}"})
    else:
        falso = it["options"][r.choice(otras)]
        salida.append({"task_type": "vf", "question": it["stem"],
                       "options": None, "correct": "falso", "alias": None,
                       "afirmacion": f"la respuesta correcta es {falso}"})

    # 3. cloze
    cz = hacer_cloze(gold)
    if cz:
        hueco, termino = cz
        salida.append({"task_type": "cloze", "question": it["stem"],
                       "options": None, "correct": termino,
                       "alias": alias_de(termino), "afirmacion": hueco})

    for s in salida:
        s["fact_id"] = fact_id
    return salida


# ------------------------------------------------------------------ registro
def registro(it, task_type, variant_type, question, options, correct, *,
             abstain=False, fact_id=None, alias=None, afirmacion=None,
             split="train", extra=None):
    if task_type == "short":
        p = prompt_short(question, abstain)
    elif task_type == "vf":
        p = prompt_vf(question, afirmacion, abstain)
    elif task_type == "cloze":
        p = prompt_cloze(question, afirmacion, abstain)
    else:
        p = prompt_mcq(question, options, abstain)
    r = {"id": rid(it["src_id"], task_type, variant_type, question,
                   json.dumps(options, sort_keys=True, ensure_ascii=False), correct),
         "prompt": p,
         "question": question,
         "options": options,
         "correct": correct,
         "task_type": task_type,
         "allow_abstain": bool(abstain),
         "fact_id": fact_id,
         "source": it["source"],
         "variant_type": variant_type,
         "split": split,
         "src_id": it["src_id"],
         "alias": alias,
         "nota_positivo": bool(options and es_nota(options.get(correct, ""))),
         "nota_presente": bool(options and any(es_nota(v) for v in options.values()))}
    if extra:
        r["meta"] = extra
    return r


# ------------------------------------------------------------------ escritura
class Escritor:
    """JSONL atomico por item: una linea completa por escritura, flush
    inmediato. Al relanzar se cargan los ids ya escritos y se saltan."""

    def __init__(self, ruta):
        os.makedirs(os.path.dirname(ruta) or ".", exist_ok=True)
        self.ruta = ruta
        self.vistos = set()
        if os.path.exists(ruta):
            malas = 0
            for ln in open(ruta, encoding="utf-8"):
                try:
                    self.vistos.add(json.loads(ln)["id"])
                except Exception:
                    malas += 1
            print(f">>> reanudando {os.path.basename(ruta)}: "
                  f"{len(self.vistos)} items ya escritos"
                  + (f" ({malas} lineas ilegibles ignoradas)" if malas else ""))
        self.fh = open(ruta, "a", encoding="utf-8")
        self.n = 0

    def escribir(self, r):
        if r["id"] in self.vistos:
            return False
        self.vistos.add(r["id"])
        self.fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        self.fh.flush()
        self.n += 1
        return True

    def cerrar(self):
        os.fsync(self.fh.fileno())
        self.fh.close()


# ------------------------------------------------------------------ reporte
def reporte(ruta, extras=None):
    if not os.path.exists(ruta):
        raise SystemExit(f"✗ no existe {ruta}")
    regs = [json.loads(l) for l in open(ruta, encoding="utf-8") if l.strip()]
    n = len(regs)
    if not n:
        raise SystemExit(f"✗ {ruta} esta vacio")

    def tabla(titulo, clave):
        c = collections.Counter(clave(r) for r in regs)
        print(f"\n  {titulo}")
        for k, v in sorted(c.items(), key=lambda x: -x[1]):
            print(f"    {str(k):26s} {v:6d}  {v/n:6.1%}")

    print("\n" + "=" * 66)
    print(f"REPORTE DE COMPOSICION · {ruta}")
    print("=" * 66)
    print(f"  total: {n} registros")
    tabla("por task_type", lambda r: r["task_type"])
    tabla("por variant_type", lambda r: r["variant_type"])
    tabla("por fuente", lambda r: r["source"])
    tabla("por split", lambda r: r["split"])

    ab = sum(1 for r in regs if r["allow_abstain"])
    mcq = [r for r in regs if r["task_type"] == "mcq"]
    mcq_std_pre = [r for r in mcq if r["variant_type"] == "original"]
    npos = sum(1 for r in regs if r.get("nota_positivo"))
    npres = sum(1 for r in regs if r.get("nota_presente"))
    # el bloque "estandar" excluye la reserva: no se entrena, y mezclarla
    # falsea la proporcion NOTA que se esta auditando
    mcq_std = [r for r in mcq if r["variant_type"] == "original"
               and r["split"] == "train"]
    npres_std = sum(1 for r in mcq_std if r.get("nota_presente"))
    npos_std = sum(1 for r in mcq_std if r.get("nota_positivo"))

    std_train = [r for r in mcq_std if r["split"] == "train"]
    ab_std = sum(1 for r in std_train if r["allow_abstain"])
    print(f"\n  abstencion permitida     {ab:6d}  {ab/n:6.1%} del pool"
          f"  ({ab_std/max(1,len(std_train)):.1%} del bloque MCQ estandar"
          f", objetivo 15%)")
    print(f"\n  NOTA — bloque MCQ estandar ({len(mcq_std)} items):")
    print(f"    con NOTA como opcion   {npres_std:6d}   (tope del proyecto: 1200)")
    print(f"    NOTA es la correcta    {npos_std:6d}  {npos_std/max(1,len(mcq_std)):6.2%}"
          f"   (EUNACOM esta en ~0.3%)")
    print(f"  NOTA — pool entero (incluye la condicion `noto`, estres deliberado):")
    print(f"    con NOTA como opcion   {npres:6d}  {npres/n:6.1%}")
    print(f"    NOTA es la correcta    {npos:6d}  {npos/n:6.1%}")

    facts = collections.Counter(r["fact_id"] for r in regs if r.get("fact_id"))
    if facts:
        d = collections.Counter(facts.values())
        emparejados = sum(v for k, v in d.items() if k >= 2)
        print(f"\n  multiformato: {len(facts)} hechos, "
              f"{sum(facts.values())} registros")
        print(f"    hechos en >=2 formatos {emparejados:6d}  "
              f"{emparejados/len(facts):6.1%}  (requisito: 100%)")
        print(f"    formatos por hecho     {dict(sorted(d.items()))}")
        if emparejados != len(facts):
            print("    ⚠ hay hechos en un solo formato: la recompensa de "
                  "consistencia no los puede usar")

    if extras:
        print("\n  aceptacion de variantes LLM (consenso ciego >=2/3):")
        for k, v in sorted(extras.get("aceptacion", {}).items()):
            acc = v["aceptadas"]
            juz = v.get("juzgadas", v["generadas"])
            extra = ""
            if v.get("indeterminadas"):
                extra += f"  sin panel {v['indeterminadas']}"
            if v.get("malformadas"):
                extra += f"  malformadas {v['malformadas']}"
            print(f"    {k:22s} {acc:5d}/{juz:<5d} = "
                  f"{acc/max(1,juz):6.1%}{extra}")
        if extras.get("contaminacion"):
            c = extras["contaminacion"]
            print(f"\n  no-solapamiento con el arnes: "
                  f"{c['hash']} por hash, {c['jaccard']} por jaccard, "
                  f"0 admitidos")
            for k, v in (c.get("desglose") or {}).items():
                print(f"    {k:58s} {v:6d}")
    print("=" * 66 + "\n")


def verificar_arnes(ruta, arnes_hashes):
    """Ultima linea de defensa: se re-verifica el fichero YA ESCRITO.
    Un filtro que se aplica a la entrada puede tener un agujero; este mira la
    salida, que es lo que de verdad va a entrar al entrenamiento."""
    malos = []
    for ln in open(ruta, encoding="utf-8"):
        if not ln.strip():
            continue
        r = json.loads(ln)
        if hstem(r["question"]) in arnes_hashes:
            malos.append((r["id"], arnes_hashes[hstem(r["question"])]))
    if malos:
        print(f"\n✗✗ {len(malos)} REGISTROS DEL POOL SOLAPAN CON EL ARNES:")
        for i, f in malos[:10]:
            print(f"     {i} -> {f}")
        raise SystemExit("✗ pool NO congelable. Arregla el filtro antes de seguir.")
    print(f"  ✓ verificacion final: 0 solapes con el arnes en {ruta}")


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(
        description="Construye el pool de prompts para GRPO (T1).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Uso:")[-1])
    ap.add_argument("--salida", default="/data/grpo/pool_v1.jsonl",
                    help="JSONL de salida. Reanudable: al relanzar se saltan "
                         "los ids ya escritos. (default: %(default)s)")
    ap.add_argument("--total", type=int, default=16000,
                    help="tamaño objetivo del pool. Con 128 prompts/step y 400 "
                         "steps son 51200 extracciones: 16000 da ~3 epocas. "
                         "(default: %(default)s)")
    ap.add_argument("--frac_mcq", type=float, default=0.40)
    ap.add_argument("--frac_multi", type=float, default=0.30)
    ap.add_argument("--frac_var", type=float, default=0.25)
    ap.add_argument("--frac_reserva", type=float, default=0.05)
    ap.add_argument("--frac_abstain", type=float, default=0.15,
                    help="fraccion del bloque MCQ que permite responder NS "
                         "(default: %(default)s)")
    ap.add_argument("--tope_nota", type=int, default=1200,
                    help="tope de items CON NOTA en el bloque MCQ estandar. "
                         "La condicion `noto` de las variantes va aparte y no "
                         "cuenta contra este tope. (default: %(default)s)")
    ap.add_argument("--nota_pos_frac", type=float, default=0.003,
                    help="fraccion del bloque MCQ donde NOTA es la CORRECTA. "
                         "Default = la tasa real de EUNACOM (~0.3%%). Subirla "
                         "entrena un prior falso. (default: %(default)s)")
    ap.add_argument("--nota_presente_frac", type=float, default=0.075,
                    help="fraccion del bloque MCQ que lleva NOTA como opcion "
                         "(correcta o no), tope --tope_nota. (default: %(default)s)")
    ap.add_argument("--heldout_frac", type=float, default=0.10,
                    help="fraccion de HECHOS multiformato reservados para la "
                         "matriz de consistencia del T5. Nunca se entrenan; van "
                         "a <salida>.heldout.jsonl (default: %(default)s)")
    ap.add_argument("--semilla", type=int, default=1234)
    ap.add_argument("--sin_llm", action="store_true",
                    help="no llama a OpenRouter: la cuota de paraphrase y "
                         "counterfactual se reparte entre las variantes locales")
    ap.add_argument("--modelo_generador", default=GENERADOR_DEFECTO,
                    help="(default: %(default)s)")
    ap.add_argument("--panel", nargs="+", default=PANEL_DEFECTO,
                    help="panel de consenso ciego. El generador NO puede estar "
                         "dentro. (default: %(default)s)")
    ap.add_argument("--min_acuerdo", type=int, default=2,
                    help="votos coincidentes necesarios (default: %(default)s de 3)")
    ap.add_argument("--variantes_local", default=None, metavar="JSONL",
                    help="cache de candidatos ya generados "
                         "(grpo/gen_variantes_local.py). Con ella el pool NO "
                         "llama al generador: solo valida por consenso ciego, "
                         "que es la parte que tiene que seguir siendo externa.")
    ap.add_argument("--hilos", type=int, default=8,
                    help="items LLM en paralelo (default: %(default)s)")
    ap.add_argument("--dificultad", default=None, metavar="JSONL",
                    help="cache de elicitacion del CHECKPOINT DE PARTIDA "
                         "(grpo/precompute_base_letters.py --repo <ckpt>). Con "
                         "ella se descartan los items que el modelo ya acierta "
                         "con confianza >= --max_conf: un grupo cuyas G rollouts "
                         "coinciden da recompensa uniforme y casi no mueve el "
                         "gradiente. Medido en el smoke: 81.2 %% de grupos "
                         "colapsados.")
    ap.add_argument("--max_conf", type=float, default=0.90,
                    help="confianza por encima de la cual un ACIERTO del modelo "
                         "de partida se considera trivial (default: %(default)s)")
    ap.add_argument("--frac_trivial", type=float, default=0.35,
                    help="proporcion de items TRIVIALES que se conservan en el "
                         "pool. NO se eliminan todos a proposito: ver la nota en "
                         "el filtro. 0.0 los quita todos. (default: %(default)s)")
    ap.add_argument("--sin_jaccard", action="store_true",
                    help="salta la pasada de Jaccard contra el arnes (solo hash). "
                         "Mas rapido; deja pasar reescrituras.")
    ap.add_argument("--catalogo", default=None, metavar="JSONL",
                    help="NO construye el pool: escribe TODAS las fuentes "
                         "limpias como registros MCQ estandar y sale. Es el "
                         "insumo de la pasada de dificultad: hay que medir cada "
                         "item ANTES de decidir si entra, y para medirlo hace "
                         "falta que ya tenga su id de pool.")
    ap.add_argument("--solo_reporte", action="store_true",
                    help="no construye nada: recalcula el reporte de un pool ya escrito")
    args = ap.parse_args()

    # ---------------- validacion dura de argumentos, antes de tocar nada ----
    if args.solo_reporte:
        reporte(args.salida)
        return

    fr = {"mcq": args.frac_mcq, "multi": args.frac_multi,
          "var": args.frac_var, "reserva": args.frac_reserva}
    s = sum(fr.values())
    if abs(s - 1.0) > 1e-6:
        raise SystemExit(f"✗ las fracciones suman {s:.4f}, no 1.0: {fr}")
    for k, v in fr.items():
        if v < 0:
            raise SystemExit(f"✗ fraccion negativa: {k}={v}")
    if not 0 <= args.frac_abstain <= 1:
        raise SystemExit(f"✗ --frac_abstain fuera de [0,1]: {args.frac_abstain}")
    for nom in ("nota_pos_frac", "nota_presente_frac"):
        v = getattr(args, nom)
        if not 0 <= v <= 1:
            raise SystemExit(f"✗ --{nom} fuera de [0,1]: {v}")
    if args.nota_pos_frac > args.nota_presente_frac:
        raise SystemExit(f"✗ --nota_pos_frac ({args.nota_pos_frac}) no puede "
                         f"superar --nota_presente_frac ({args.nota_presente_frac}): "
                         f"un item NOTA-positivo lleva NOTA por definicion")
    if not 0 <= args.heldout_frac < 1:
        raise SystemExit(f"✗ --heldout_frac fuera de [0,1): {args.heldout_frac}")
    if args.total < 20:
        raise SystemExit(f"✗ --total demasiado pequeño: {args.total}")
    if args.tope_nota < 0:
        raise SystemExit(f"✗ --tope_nota negativo: {args.tope_nota}")
    if not args.sin_llm:
        if len(args.panel) < 3:
            raise SystemExit(f"✗ el panel necesita >=3 modelos, hay {len(args.panel)}")
        if args.min_acuerdo < 2 or args.min_acuerdo > len(args.panel):
            raise SystemExit(f"✗ --min_acuerdo {args.min_acuerdo} imposible con "
                             f"{len(args.panel)} panelistas")
        if args.modelo_generador in args.panel:
            raise SystemExit(f"✗ el generador ({args.modelo_generador}) esta en el "
                             f"panel. Votar sobre lo que uno mismo escribio no es "
                             f"una segunda opinion: el consenso dejaria de ser ciego.")
        if not os.environ.get("OPENROUTER_API_KEY", "").strip():
            raise SystemExit("✗ OPENROUTER_API_KEY no esta en el entorno "
                             "(o usa --sin_llm)")
    if os.path.abspath(args.salida).startswith("/home/") or \
       os.path.abspath(args.salida).startswith("/tmp/"):
        print(f"⚠ {args.salida} no esta en /data. `/` se llena "
              f"(193G, al 79%); los artefactos pesados van a /data (19T).")

    print("=" * 66)
    print("build_grpo_pool.py — pool de prompts para GRPO")
    print("=" * 66)

    # ---------------- 1. fuentes y contaminacion ----------------------------
    items = cargar_fuentes()
    arnes_hashes, arnes_stems = cargar_arnes()
    items, cont = filtrar_contaminados(items, arnes_hashes, arnes_stems,
                                       usar_jaccard=not args.sin_jaccard)
    if not items:
        raise SystemExit("✗ no quedo ninguna fuente utilizable")

    # Lista completa ANTES del filtro de dificultad. Los bloques de variantes
    # LLM tiran de aqui, no de `items`:
    #
    # el filtro mide la dificultad del item ORIGINAL, y un counterfactual
    # cambia el caso — su dificultad es otra, y mas alta. Excluir un item de
    # ser candidato a variante porque su version original era facil es aplicar
    # el criterio equivocado, y ademas descartaba justo los que el panel puede
    # validar: en la primera version solo 576 de 2044 candidatos pregenerados
    # sobrevivian al filtro.
    items_todos = list(items)

    # --- filtrado por dificultad, si hay medicion --------------------------
    # Importante: se filtra por lo que acierta el CHECKPOINT DE PARTIDA, no el
    # base. Lo que interesa no es que la pregunta sea dificil en abstracto sino
    # que le cueste A ESTE modelo, que es de donde sale el gradiente.
    if args.dificultad:
        if not os.path.exists(args.dificultad):
            raise SystemExit(f"✗ no existe la cache de dificultad: "
                             f"{args.dificultad}")
        dif = {}
        for ln in open(args.dificultad, encoding="utf-8"):
            if not ln.strip():
                continue
            r = json.loads(ln)
            lp = r.get("logprobs") or {}
            if lp:
                import math as _m
                top = max(lp, key=lp.get)
                dif[r["id"]] = (top, _m.exp(lp[top]))
        print(f"\n>>> dificultad: {len(dif)} items medidos en {args.dificultad}")
        # la cache esta indexada por id de POOL, no de fuente: se reconstruye
        # el id que tendria cada item como MCQ estandar
        antes = len(items)
        sin_medir = 0
        informativos, triviales = [], []
        for it in items:
            pid = rid(it["src_id"], "mcq", "original", it["stem"],
                      json.dumps(it["options"], sort_keys=True,
                                 ensure_ascii=False), it["correct"])
            d = dif.get(pid)
            if d is None:
                sin_medir += 1
                informativos.append(it)
                continue
            top, conf = d
            it["_trivial"] = (top == it["correct"] and conf >= args.max_conf)
            (triviales if it["_trivial"] else informativos).append(it)

        # NO se eliminan todos los triviales, y la razon importa:
        #
        # 1. El arnes NO es dificil. En EUNACOM el checkpoint de partida saca
        #    0.8766. Un pool compuesto solo de items donde duda entrena una
        #    distribucion que no se parece a aquella en la que se le mide.
        # 2. Peor para el objetivo de esta fase: la recompensa de Brier premia
        #    declarar confianza ALTA cuando se acierta. Si el modelo nunca ve
        #    items que domina, no hay nada que le enseñe a estar seguro cuando
        #    debe, y el empujon neto es hacia la infraconfianza — justo el lado
        #    contrario de la calibracion que se busca reparar.
        # 3. Los componentes de conducta (idioma, cierre de canal, presupuesto)
        #    necesitan entradas representativas, no solo las dificiles.
        #
        # Asi que se CAPA la proporcion en vez de eliminarla. Medido aqui: el
        # 66.9 % del catalogo es trivial para `control`; se baja a
        # --frac_trivial sin dejarlo en cero.
        ft = args.frac_trivial
        if ft <= 0:
            conservados = []
        elif ft >= 1:
            conservados = triviales
        else:
            objetivo = int(round(len(informativos) * ft / (1.0 - ft)))
            r = random.Random(args.semilla * 31 + 7)
            conservados = (triviales if objetivo >= len(triviales)
                           else r.sample(triviales, objetivo))
        items = informativos + conservados
        print(f"    informativos (el modelo duda o falla): {len(informativos)}")
        print(f"    triviales (acierta con conf >= {args.max_conf}): "
              f"{len(triviales)}  -> se conservan {len(conservados)}")
        print(f"    sin medir (se conservan): {sin_medir}")
        print(f"    quedan {len(items)} de {antes} · "
              f"{len(conservados)/max(1,len(items)):.1%} triviales")
        if len(items) < 2000:
            raise SystemExit(f"✗ el filtro dejo solo {len(items)} items. "
                             f"Sube --max_conf o --frac_trivial.")

    if args.catalogo:
        esc_cat = Escritor(args.catalogo)
        for it in items:
            esc_cat.escribir(registro(it, "mcq", "original", it["stem"],
                                      it["options"], it["correct"]))
        esc_cat.cerrar()
        print(f"\n  ✓ catalogo: {esc_cat.n} registros nuevos -> {args.catalogo}")
        print(f"    siguiente: medir con el CHECKPOINT DE PARTIDA\n"
              f"      grpo/precompute_base_letters.py --pool {args.catalogo} "
              f"--repo <ckpt> --salida <dificultad.jsonl>")
        return

    rglobal = random.Random(args.semilla)
    rglobal.shuffle(items)

    # ---------------- 2. cuotas --------------------------------------------
    n_mcq = int(args.total * fr["mcq"])
    n_multi = int(args.total * fr["multi"])
    n_var = int(args.total * fr["var"])
    n_res = args.total - n_mcq - n_multi - n_var

    sub_var = {"shuffle": 0.25, "noto": 0.175, "noto_distractor": 0.175,
               "paraphrase": 0.20, "counterfactual": 0.20}
    if args.sin_llm:
        # la cuota LLM se reparte entre las tres locales, en su proporcion
        libre = sub_var.pop("paraphrase") + sub_var.pop("counterfactual")
        tot = sum(sub_var.values())
        sub_var = {k: v + libre * v / tot for k, v in sub_var.items()}
    cuota_var = {k: int(n_var * v) for k, v in sub_var.items()}

    print(f"\n>>> cuotas para --total {args.total}:")
    print(f"    MCQ estandar     {n_mcq:6d}  (abstencion: "
          f"{int(n_mcq*args.frac_abstain)})")
    print(f"    multiformato     {n_multi:6d}")
    print(f"    variantes        {n_var:6d}  {cuota_var}")
    print(f"    reserva (T6)     {n_res:6d}")

    # ---- ¿alcanzan las fuentes? Mejor saberlo antes que a mitad ----------
    n_facts = int(n_multi / 2.7)              # ~2.7 formatos por hecho
    exclusivos = n_mcq + n_facts + n_res
    print(f"\n>>> presupuesto de items unicos:")
    print(f"    bloques disjuntos (MCQ + hechos + reserva) {exclusivos:6d}")
    print(f"    disponibles tras el filtro                 {len(items):6d}")
    if exclusivos > len(items):
        raise SystemExit(
            f"✗ hacen falta {exclusivos} items disjuntos y solo hay {len(items)}.\n"
            f"  Baja --total a ~{int(len(items) / (fr['mcq'] + fr['multi']/2.7 + fr['reserva']) * 0.95)} "
            f"o reduce --frac_mcq.")
    for tipo, m in MULT_CANDIDATOS.items():
        need = int(n_var * sub_var.get(tipo, 0) * m)
        if need > len(items):
            print(f"    ⚠ {tipo} necesita {need} candidatos (aceptacion medida "
                  f"{1/m:.0%}) y solo hay {len(items)}: no llegara a cuota")

    esc = Escritor(args.salida)
    esc_ho = Escritor(args.salida.replace(".jsonl", "") + ".heldout.jsonl")
    usados = set()
    usados_var = collections.defaultdict(set)
    aceptacion = collections.defaultdict(lambda: {"generadas": 0, "aceptadas": 0})

    def toma(pred, n, reserva_para=None, fuente=None):
        """Reparte items entre bloques.

        Los bloques MCQ estandar, multiformato y reserva son DISJUNTOS entre
        si: un mismo hecho no debe estar a la vez en el bloque estandar y en el
        held-out de consistencia.

        Las VARIANTES si reutilizan (reserva_para="variantes:<tipo>"). Es
        deliberado y es como funciona la propia suite de EUNACOM: las seis
        condiciones se aplican a las MISMAS 1229 preguntas, y ese apareamiento
        es lo que hace interpretable la comparacion entre condiciones. Ademas,
        con la aceptacion medida del counterfactual (26 %) hacen falta 5.2
        candidatos por item de cuota: exigir disjuncion dejaba el pool sin
        fuentes (16 980 items necesarios contra 14 708 disponibles) y el bloque
        se quedaba corto en silencio.

        Dentro de un mismo tipo de variante no se repite item.
        """
        out = []
        marca = usados if reserva_para is None else usados_var[reserva_para]
        for it in (items if fuente is None else fuente):
            if len(out) >= n:
                break
            if it["src_id"] in marca or not pred(it):
                continue
            if reserva_para is None and it["src_id"] in usados:
                continue
            marca.add(it["src_id"])
            out.append(it)
        return out

    # ---------------- 3. bloque MCQ estandar --------------------------------
    # El tope de NOTA se aplica AQUI. Se toman primero los items sin NOTA y
    # despues se completa con NOTA hasta el tope, de modo que el bloque no
    # dependa del orden en que barajo el shuffle global.
    print("\n>>> bloque MCQ estandar")
    tiene_nota = lambda it: any(es_nota(v) for v in it["options"].values())
    nota_pos = lambda it: es_nota(it["options"][it["correct"]])
    # La proporcion NOTA-positiva se fija EXPLICITAMENTE a la de EUNACOM
    # (~0.3 %). Dejarla salir del muestreo daba 0 positivos: las fuentes traen
    # el sesgo al reves (PeruMedQA: 4004 preguntas con NOTA, correcta en 1).
    # El estres de NOTA no va aqui, va en la condicion `noto` de las variantes.
    n_pos = min(round(n_mcq * args.nota_pos_frac), args.tope_nota)
    n_pres = min(args.tope_nota, round(n_mcq * args.nota_presente_frac))
    pos = toma(nota_pos, n_pos)
    neg = toma(lambda it: tiene_nota(it) and not nota_pos(it),
               max(0, n_pres - len(pos)))
    con_nota = pos + neg
    sin_nota = toma(lambda it: not tiene_nota(it), n_mcq - len(con_nota))
    bloque_mcq = con_nota + sin_nota
    rglobal.shuffle(bloque_mcq)
    n_ab = int(len(bloque_mcq) * args.frac_abstain)
    for i, it in enumerate(bloque_mcq):
        esc.escribir(registro(it, "mcq", "original", it["stem"], it["options"],
                              it["correct"], abstain=(i < n_ab)))
    print(f"    {len(bloque_mcq)} items · NOTA presente {len(con_nota)} "
          f"(de los cuales {len(pos)} NOTA-correcta = "
          f"{len(pos)/max(1,len(bloque_mcq)):.2%}) · abstencion {n_ab}")

    # ---------------- 4. multiformato ---------------------------------------
    print("\n>>> bloque multiformato (pareado por fact_id)")
    aptos = toma(apto_multiformato, n_multi)      # ~2.5 registros por hecho
    escritos_mf, hechos_ho = 0, 0
    for it in aptos:
        if escritos_mf >= n_multi:
            break
        ie = idx_estable(it)
        formatos = multiformato_de(it, ie, args.semilla)
        if len(formatos) < 2:                     # el pareado es el requisito
            continue
        es_ho = rng_item(ie, args.semilla, sal=9).random() < args.heldout_frac
        destino, split = (esc_ho, "heldout") if es_ho else (esc, "train")
        for f in formatos:
            destino.escribir(registro(
                it, f["task_type"], "original", f["question"], f["options"],
                f["correct"], fact_id=f["fact_id"], alias=f["alias"],
                afirmacion=f["afirmacion"], split=split))
        if es_ho:
            hechos_ho += 1
        else:
            escritos_mf += len(formatos)
    print(f"    {escritos_mf} registros de entrenamiento · "
          f"{hechos_ho} hechos held-out -> {esc_ho.ruta}")

    # ---------------- 5. variantes locales ----------------------------------
    print("\n>>> variantes locales (sin LLM)")
    for tipo, fn in (("shuffle", var_shuffle), ("noto", var_noto),
                     ("noto_distractor", var_noto_distractor)):
        cuota = cuota_var.get(tipo, 0)
        cand = toma(lambda it: len(it["options"]) >= 4, cuota,
                    reserva_para=f"variantes:{tipo}")
        n = 0
        for it in cand:
            res = fn(it, idx_estable(it), args.semilla)
            if not res:
                continue
            opts, corr = res
            n += esc.escribir(registro(it, "mcq", tipo, it["stem"], opts, corr))
        aceptacion[tipo] = {"generadas": len(cand), "aceptadas": n}
        print(f"    {tipo:18s} {n:5d}/{len(cand)}")

    # ---------------- 6. variantes LLM + consenso ciego ---------------------
    if not args.sin_llm:
        print(f"\n>>> variantes LLM  generador={args.modelo_generador}")
        print(f"    panel ciego: {', '.join(args.panel)}  (>= {args.min_acuerdo}/"
              f"{len(args.panel)})")
        orq = OpenRouter(args.salida.replace(".jsonl", "") + ".llmcache.jsonl")

        # --- candidatos pregenerados, si los hay --------------------------
        PREGEN = collections.defaultdict(dict)
        if args.variantes_local:
            if not os.path.exists(args.variantes_local):
                raise SystemExit(f"✗ no existe {args.variantes_local}")
            for ln in open(args.variantes_local, encoding="utf-8"):
                if not ln.strip():
                    continue
                r = json.loads(ln)
                if r.get("estado") == "ok":
                    PREGEN[r["tipo"]][r["src_id"]] = r
            gens = collections.Counter(
                v["generador"] for d in PREGEN.values() for v in d.values())
            print(f"    candidatos pregenerados: "
                  f"{ {k: len(v) for k, v in PREGEN.items()} }")
            print(f"    por generador: {dict(gens)}")

        # Sonda del generador antes de empezar. El cortacircuitos esta pensado
        # para PANELISTAS —perder uno de tres es sobrevivible— pero aplicado al
        # generador mata el bloque entero, y en la corrida del 2026-09-09 lo
        # hizo en silencio: paraphrase 4/800, counterfactual 0/800, "4000
        # malformadas", y el pool se construyo igual sin una sola variante
        # LLM. Un fallo asi tiene que detener, no degradar.
        _sonda = "PREGENERADO" if PREGEN else orq.chat(args.modelo_generador,
                          'Devuelve SOLO este JSON: {"ok": 1}', max_tokens=100)
        if not PREGEN and not extraer_json(_sonda):
            raise SystemExit(
                f"✗ el generador {args.modelo_generador} no devuelve JSON "
                f"utilizable.\n  respuesta: {str(_sonda)[:200]}\n"
                f"  fallos: {dict(orq.fallos)}\n"
                f"  Cambia --modelo_generador o usa --sin_llm (y asume que el "
                f"pool ira sin paraphrase ni counterfactual).")
        print("    ✓ candidatos pregenerados" if PREGEN
              else "    ✓ generador responde JSON")

        def una_paraphrase(par):
            i, it = par
            pg = PREGEN.get("paraphrase", {}).get(it["src_id"])
            if pg:
                d = {"options": pg["options"]}
                _gen = pg["generador"]
            else:
                if PREGEN:
                    return None          # solo se usa lo pregenerado
                d = extraer_json(orq.chat(args.modelo_generador, P_PARAPHRASE.format(
                    stem=it["stem"], opts=bloque_opciones(it["options"]))))
                _gen = args.modelo_generador
            if not d or not isinstance(d.get("options"), dict):
                return None
            opts = {str(k).lower(): str(v).strip() for k, v in d["options"].items()}
            if set(opts) != set(it["options"]) or any(not v for v in opts.values()):
                return None
            if all(norm(opts[k]) == norm(it["options"][k]) for k in opts):
                return None                       # no reformulo nada
            ver, votos = consenso_ciego(orq, args.panel, it["stem"], opts,
                                        it["correct"], args.min_acuerdo)
            if ver != "ok":
                return (ver, votos)
            return ("ok", registro(it, "mcq", "paraphrase", it["stem"], opts,
                                   it["correct"],
                                   extra={"votos": votos, "generador": _gen}))

        def una_counterfactual(par):
            i, it = par
            pg = PREGEN.get("counterfactual", {}).get(it["src_id"])
            if pg:
                d = {"stem": pg["stem"], "correct": pg["correct"],
                     "variable_modificada": pg.get("variable_modificada"),
                     "justificacion": pg.get("justificacion")}
                _gen = pg["generador"]
            else:
                if PREGEN:
                    return None
                d = extraer_json(orq.chat(args.modelo_generador,
                    P_COUNTERFACTUAL.format(stem=it["stem"],
                        opts=bloque_opciones(it["options"]),
                        correct=it["correct"])))
                _gen = args.modelo_generador
            if not d:
                return None
            nstem = str(d.get("stem", "")).strip()
            ncorr = str(d.get("correct", "")).strip().lower()[:1]
            if len(nstem) < 40 or ncorr not in it["options"]:
                return None
            if ncorr == it["correct"]:
                return None                       # la clave TIENE que cambiar
            if norm(nstem) == norm(it["stem"]):
                return None                       # no cambio el caso
            if hstem(nstem) in arnes_hashes:
                return None                       # reescribio hacia el arnes
            ver, votos = consenso_ciego(orq, args.panel, nstem, it["options"],
                                        ncorr, args.min_acuerdo)
            if ver != "ok":
                return (ver, votos)
            return ("ok", registro(it, "mcq", "counterfactual", nstem,
                                   it["options"], ncorr,
                                   extra={"votos": votos,
                                          "variable_modificada": d.get("variable_modificada"),
                                          "justificacion": d.get("justificacion"),
                                          "correct_original": it["correct"],
                                          "generador": _gen}))

        for tipo, fn in (("paraphrase", una_paraphrase),
                         ("counterfactual", una_counterfactual)):
            cuota = cuota_var.get(tipo, 0)
            if cuota <= 0:
                continue
            # El multiplicador de candidatos sale de la aceptacion MEDIDA
            # (smoke del 2026-09-09: paraphrase 0.73, counterfactual 0.26), no
            # de un 2.2x a ojo — con 2.2x el counterfactual se quedaba al 26 %
            # de su cuota y el pool salia descompensado sin avisar.
            mult = MULT_CANDIDATOS[tipo]
            # Los candidatos a variante LLM salen PREFERENTEMENTE de los items
            # que el modelo de partida ya domina, y no es una concesion: es el
            # arreglo de un choque de diseno entre dos piezas.
            #
            # El filtro de dificultad deja un pool sesgado hacia lo dificil. Un
            # counterfactual sobre un item que los modelos ya no saben responder
            # NO se puede validar: el panel ciego tiene que coincidir en la
            # respuesta de la reescritura, y si no coincidian en la original,
            # menos aun. Medido: 44 % de aceptacion sobre items normales frente
            # a ~8 % sobre el pool filtrado.
            #
            # Y ademas es lo correcto conceptualmente. El valor de un
            # counterfactual es que cambia UN hecho del caso y con el la
            # respuesta: coger un item que el modelo acierta con los ojos
            # cerrados y romperlo es EXACTAMENTE la prueba de si razona sobre el
            # caso o reconoce el patron. Un item ya dificil no gana nada con la
            # reescritura, y encima no se puede verificar.
            _base = lambda it: (4 <= len(it["options"]) <= 5
                                and not any(es_nota(v) for v in it["options"].values()))
            if PREGEN.get(tipo):
                # se busca en items_todos: ver la nota de `items_todos`
                # Si hay candidatos PREGENERADOS, los candidatos salen DE AHI y
                # no de una seleccion propia. La primera version elegia por su
                # cuenta y solo 260 de 1760 coincidian con lo pregenerado: el
                # resto se contaba como "malformada" cuando en realidad era
                # "no estaba en la cache". Dos scripts eligiendo por separado
                # sobre la misma lista no eligen lo mismo.
                disponibles = PREGEN[tipo]
                cand = toma(lambda it: _base(it) and it["src_id"] in disponibles,
                            int(cuota * mult), reserva_para=f"variantes:{tipo}",
                            fuente=items_todos)
                print(f"    {tipo}: {len(cand)} candidatos con generacion "
                      f"pregenerada (de {len(disponibles)} disponibles)")
            else:
                cand = toma(lambda it: _base(it) and it.get("_trivial"),
                            int(cuota * mult), reserva_para=f"variantes:{tipo}")
                if len(cand) < int(cuota * mult):
                    cand += toma(lambda it: _base(it) and not it.get("_trivial"),
                                 int(cuota * mult) - len(cand),
                                 reserva_para=f"variantes:{tipo}")

            gen = acc = rech = indet = malf = 0
            with cf.ThreadPoolExecutor(args.hilos) as ex:
                for res in ex.map(fn, list(enumerate(cand))):
                    gen += 1
                    if res is None:
                        malf += 1
                    elif res[0] == "ok":
                        if esc.escribir(res[1]):
                            acc += 1
                    elif res[0] == "indeterminado":
                        indet += 1
                    else:
                        rech += 1
                    if acc >= cuota:
                        break
            # la tasa de aceptacion se calcula sobre los que el panel PUDO
            # juzgar: los indeterminados son fallos de API, no variantes malas
            juzgadas = acc + rech
            aceptacion[tipo] = {"generadas": gen, "aceptadas": acc,
                                "juzgadas": juzgadas, "rechazadas": rech,
                                "indeterminadas": indet, "malformadas": malf,
                                "cuota": cuota}
            if args.modelo_generador in orq.caidos:
                raise SystemExit(
                    f"✗ el generador {args.modelo_generador} se cayo a mitad de "
                    f"'{tipo}' ({acc}/{cuota}).\n  fallos: {dict(orq.fallos)}\n"
                    f"  El pool NO se congela a medias: relanza (es reanudable) "
                    f"o cambia --modelo_generador.")
            if gen >= 20 and acc == 0:
                raise SystemExit(
                    f"✗ {tipo}: 0 aceptadas de {gen} candidatos. Algo esta roto "
                    f"(generador, prompt o panel), no es mala suerte.\n"
                    f"  malformadas={malf} rechazadas={rech} sin_panel={indet}")
            print(f"    {tipo:18s} {acc:5d}/{cuota} de cuota · "
                  f"aceptacion {acc}/{juzgadas} = {acc/max(1,juzgadas):.1%} · "
                  f"malformadas {malf} · sin panel {indet}")
            if acc < cuota:
                print(f"      ⚠ {tipo} quedo {cuota-acc} por debajo de cuota. "
                      f"Sube MULT_CANDIDATOS[{tipo!r}] (ahora {mult}) o baja la "
                      f"cuota.")
        if orq.fallos:
            print(f"    ⚠ fallos de API: {dict(orq.fallos)}")
        print(f"    llamadas nuevas a OpenRouter: {orq.llamadas}")

    # ---------------- 7. reserva --------------------------------------------
    print("\n>>> reserva (T6)")
    res = toma(lambda it: len(norm(it["stem"]).split()) >= 25, n_res)
    for it in res:
        esc.escribir(registro(it, "mcq", "original", it["stem"], it["options"],
                              it["correct"], split="reserva"))
    print(f"    {len(res)} items")

    esc.cerrar()
    esc_ho.cerrar()

    # ---------------- 8. verificacion y reporte -----------------------------
    print("\n>>> verificacion final contra el arnes held-out")
    verificar_arnes(args.salida, arnes_hashes)
    if os.path.exists(esc_ho.ruta) and os.path.getsize(esc_ho.ruta):
        verificar_arnes(esc_ho.ruta, arnes_hashes)

    reporte(args.salida, {"aceptacion": dict(aceptacion), "contaminacion": cont})
    if os.path.getsize(esc_ho.ruta):
        print(">>> held-out (matriz de consistencia del T5, NUNCA entrenar):")
        reporte(esc_ho.ruta)


if __name__ == "__main__":
    main()
