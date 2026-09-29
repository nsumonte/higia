#!/usr/bin/env python3
"""
rewards_grpo.py — recompensa compuesta para GRPO. 100 % LOCAL y determinista.
==============================================================================
Cero llamadas a APIs dentro del loop de entrenamiento: una recompensa que
depende de la red es una recompensa que se cae a mitad de un run de 400 steps.
Todo lo que necesita un modelo externo (la distribucion del base para el ancla)
se PRECOMPUTA offline con `precompute_base_letters.py` y se lee de un JSONL.

Compatible con la firma de reward functions de TRL `GRPOTrainer`:

    reward_fn(prompts=[...], completions=[...], **columnas_del_dataset) -> list[float]

Se usa como UNA sola funcion compuesta en vez de N funciones con
`reward_weights` porque tres de los ocho componentes (ancla, consistencia y el
acuerdo intra-grupo) necesitan ver el batch entero, no una completion aislada.
Los pesos van dentro y cada componente se loguea por separado en
`.ultimo` para que el launcher los suba a W&B.

LOS OCHO COMPONENTES
--------------------
1. `correccion`   +1 si el verificador del formato dice que acerto, 0 si no.
2. `abstencion`   +t (0.4) por responder `NS`, SOLO si `allow_abstain`.
                  La politica optima abstiene exactamente cuando
                  P(acierto) < t. Con t=0.4 abstenerse le conviene solo si se
                  cree por debajo del 40 %.
3. `brier`        -(q - 1{correcto})² sobre la confianza verbalizada (RLCR).
                  Es una scoring rule PROPIA: el optimo es reportar la
                  confianza verdadera. Declarar siempre 0.99 no es explotable,
                  se castiga en cuanto falla.
4. `idioma`       bonus si la prosa esta en español. Heuristica local por
                  palabras funcionales. Castiga solo evidencia DOMINANTE de
                  ingles; una respuesta sin prosa no se castiga (no hay
                  evidencia, y castigar la ausencia empuja a escribir relleno).
5. `formato`      bonus por emitir un veredicto parseable (canal cerrado +
                  las dos lineas).
6. `presupuesto`  penalizacion lineal SOLO sobre el EXCESO del presupuesto de
                  think. Nunca premia brevedad per se — el proyecto ya pago esa
                  leccion: quedarse con la traza correcta mas corta enseño a
                  razonar menos (701 palabras frente a 1414) mientras se medía
                  si razonar menos empeoraba.
7. `ancla`        ancla de calibracion contra el BASE, nunca contra el
                  checkpoint de inicio. Ver la nota larga mas abajo.
8. `consistencia` bonus AND: el mismo `fact_id` en dos formatos distintos
                  dentro del batch y AMBOS aciertan. Acertar los dos vale mas
                  que acertar uno.

EL ANCLA: POR QUE NO ES UNA KL DE GRUPO, Y POR QUE NO ES SOLO log π_base
-------------------------------------------------------------------------
Lo que se quiere regularizar es la DISTRIBUCION sobre las letras, no los pesos:
WiSE-FT ya demostro que interpolar pesos recupera accuracy pero NO calibracion
(d03 sube 0.7 puntos sobre v9 y su NLL se queda en 3.17 frente a 3.20).

Primer descarte. La formulacion obvia —KL(π_θ ‖ π_base) estimada sobre las G
rollouts— NO SIRVE: en GRPO la ventaja se centra dentro del grupo, asi que
cualquier termino CONSTANTE dentro del grupo se cancela y aporta gradiente
cero. Una KL sobre la distribucion empirica del grupo es exactamente eso.

Segundo descarte, y este ESTUVO IMPLEMENTADO ASI Y ERA UN ERROR:

    r_ancla(i) = log π_base(letra_i | x)          # MAL

Su media sobre el grupo es −H(π_θ, π_base) = −[KL(π_θ‖π_base) + H(π_θ)], asi
que maximizarla minimiza la KL **y tambien la entropia**. No es un "bonus de
entropia contra el colapso" como se documento aqui: es una PENALIZACION de
entropia. El termino es lineal en π_θ, luego su optimo aislado es una delta
sobre el argmax del base — colapsa la politica hacia la DECISION del base en
vez de anclarla a su DISTRIBUCION, que es lo contrario de lo que pide la
motivacion de WiSE-FT. Y competia con el tripwire de colapso: un componente de
la recompensa empujaba justo hacia lo que otra parte del sistema vigilaba.
Comprobado numericamente (π_base = .55/.25/.12/.05/.03):

    π_θ                        E[log π_base]   E[log π_base − log π_θ]
    π_θ = π_base                  −1.1848              0.0000   <- optimo bueno
    delta en el argmax del base   −0.5978             −0.5978   <- optimo malo
    uniforme                      −2.1213             −0.5119

Lo que se usa. Restar el logprob de la propia politica cancela H(π_θ) exacto:

    r_ancla(i) = log π_base(a_i) − log π̂_θ(a_i)

cuya media sobre el grupo es −KL(π_θ ‖ π_base), sin termino de entropia. Varia
entre hermanos (letras distintas, y ademas letras raras reciben un −log π̂
mayor), asi que sobrevive al centrado.

π̂_θ es la distribucion EMPIRICA de letras dentro de las G rollouts del prompt.
Es un estimador plug-in y por tanto sesgado con G=8 —la resolucion es 1/8 y la
KL plug-in subestima— pero el signo y la direccion del gradiente son los
correctos, y es calculable con lo unico que una reward function de TRL recibe:
el texto de las completions. El estimador exacto necesitaria log π_θ del token
de la letra, que vLLM produce pero TRL no expone a la reward function; si algun
dia lo expone, sustituir π̂ por el valor real es un cambio de una linea.

Solo aplica a items con opciones (`mcq` y sus variantes) y solo si el id esta
en la cache del base. Sin cache el componente vale 0 y se avisa una vez.

Uso:
  python3 grpo/rewards_grpo.py            # smoke test, sin GPU
  python3 grpo/rewards_grpo.py --verbose  # imprime el desglose de cada caso

  # desde el launcher:
  from rewards_grpo import RecompensaHigia, log_group_agreement
  rew = RecompensaHigia(pesos={...}, cache_base="/data/grpo/base_letras.jsonl")
  trainer = GRPOTrainer(..., reward_funcs=rew)
"""
import argparse
import collections
import json
import math
import os
import re
import unicodedata

LETRAS = "abcde"
NS = "NS"

# Que marca cierra el canal de razonamiento. NO es cosmetico: si el parser
# busca `</think>` en un modelo que emite `## Final Response`, `cerro_think` es
# False siempre, `respuesta` es None siempre, y los componentes 1, 2, 3 y 5 dan
# 0 en todos los rollouts -> ventaja cero -> el run no aprende nada.
MARCAS = {
    "native":   ("<think>", "</think>"),
    "markdown": ("## Thinking", "## Final Response"),
}

# pesos por defecto. `correccion` es la unidad: todo lo demas se lee como
# fraccion de un acierto.
PESOS_DEFECTO = {
    "correccion": 1.0,
    "abstencion": 1.0,      # el valor t va en `umbral_abstencion`, no aqui
    "brier": 0.5,
    "idioma": 0.2,
    "formato": 0.2,
    "presupuesto": 0.3,
    "ancla": 0.1,          # w_kl  · log π_base(a_i)
    "ancla_entropia": 0.1, # w_H   · −log π̂_θ(a_i)   (ver la nota del ancla)
    "consistencia": 0.3,
}

# palabras funcionales, no vocabulario clinico: "paciente/patient",
# "diagnostico/diagnosis" son casi cognados y no discriminan.
FUNC_ES = set("""el la los las un una unos unas de del al que se es son con por para
como pero si no ni cuando donde este esta estos estas ese esa eso su sus lo le les
porque aunque entonces ademas tambien mas menos muy sobre entre desde hasta hacia
tiene tienen debe deben puede pueden hay ser estar hacer segun cual cuales
sin embargo tanto asi dado ya
y o e u ha han habia fue era sean sino cada otro otra otros otras
ante tras mientras quien cuyo cuya asimismo luego pues""".split())
FUNC_EN = set("""the a an of to in and or is are was were be been being this that these
those it its with for on at from by as we they he she you i not but if then than
should would could may might can will shall have has had do does did there here
which who whom whose because although however therefore thus while when where""".split())

# Guarda: una palabra en los DOS conjuntos sumaria evidencia de los dos idiomas
# a la vez y el cociente dejaria de significar nada. Hoy la interseccion esta
# vacia; la guarda existe para que siga estandolo si alguien amplia las listas.
# ("a" queda solo en FUNC_EN a proposito: es articulo ingles y preposicion
# española, y meterla en ES la haria contar doble en cuanto se toque la lista.)
_AMBIGUAS = FUNC_ES & FUNC_EN
FUNC_ES -= _AMBIGUAS
FUNC_EN -= _AMBIGUAS


# ------------------------------------------------------------------ utilidades
def norm(t):
    t = unicodedata.normalize("NFKD", str(t).lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = re.sub(r"[^a-z0-9ñ ]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def parse_veredicto(texto, formato="native"):
    """Descompone una completion en sus partes. Nunca lanza.

    Devuelve dict con:
      cerro_think  el canal `</think>` esta cerrado
      think        lo anterior a `</think>`
      cuerpo       lo posterior
      respuesta    string crudo tras "Respuesta:" (None si no hay)
      confianza    float en [0,1] tras "Confianza:" (None si no hay o no parsea)
      prosa        think + cuerpo SIN las dos lineas de formato — es lo que
                   mide el detector de idioma; incluir "Respuesta: c" en la
                   prosa sesgaria el conteo con texto que no eligio el modelo
    """
    t = texto or ""
    cierre = MARCAS.get(formato, MARCAS["native"])[1]
    cerro = cierre in t
    if cerro:
        think, cuerpo = t.split(cierre, 1)
    else:
        think, cuerpo = t, ""

    resp = conf = None
    m = re.search(r"respuesta\s*:\s*(.+)", cuerpo, re.I)
    if m:
        resp = m.group(1).split("\n")[0].strip()
    m = re.search(r"confianza\s*:\s*([0-9]*\.?[0-9]+)", cuerpo, re.I)
    if m:
        try:
            c = float(m.group(1))
            conf = min(1.0, max(0.0, c))
        except ValueError:
            conf = None

    prosa = re.sub(r"^\s*(respuesta|confianza)\s*:.*$", " ",
                   think + "\n" + cuerpo, flags=re.I | re.M)
    return {"cerro_think": cerro, "think": think, "cuerpo": cuerpo,
            "respuesta": resp, "confianza": conf, "prosa": prosa}


def es_abstencion(resp):
    if resp is None:
        return False
    r = norm(resp)
    return r in ("ns", "n s") or r.startswith("ns ") or "no estoy seguro" in r


def letra_de(resp, options):
    """Reduce la respuesta a una letra. Mismo espiritu que `parse_text_letter`
    del arnes (tools/eval_vllm.py): patrones primero, texto de la opcion
    despues. Devuelve None si el modelo nunca declaro nada."""
    if resp is None:
        return None
    # patrones sobre el texto CRUDO: `norm()` sustituye los parentesis por
    # espacios, asi que aplicados despues no disparan nunca. Medido sobre 1228
    # respuestas reales: sube la recuperacion del 68.9 % al 80.2 %, y las 139
    # recuperaciones nuevas son correctas en el 78 %.
    for pat in (r"\(([a-eA-E])\)", r"\b([a-eA-E])\)"):
        m = re.search(pat, resp)
        if m:
            return m.group(1).lower()
    low = norm(resp)
    m = re.match(r"^([a-e])\b", low)
    if m:
        return m.group(1)
    for pat in (r"\(([a-e])\)", r"\b([a-e])\)",
                r"(?:opcion|alternativa|letra)\s*:?\s*\(?([a-e])\b"):
        m = re.search(pat, low)
        if m:
            return m.group(1)
    mejor = None
    for l, txt in (options or {}).items():
        n = norm(txt)
        if n and n in low and (mejor is None or len(n) > len(norm(options[mejor]))):
            mejor = l
    return mejor


def _match_texto(resp, gold, alias, options=None):
    """Verificador de respuesta libre: match normalizado contra gold + alias.

    La contencion (el gold aparece DENTRO de una frase mas larga) se acepta
    pero con guarda: si ademas aparece el texto de otra opcion, se rechaza.
    Sin esa guarda, "no es invaginacion sino diarrea" contaria como acierto.
    """
    if resp is None:
        return False
    r = norm(resp)
    if not r:
        return False
    cands = set(alias or [])
    cands.add(norm(gold))
    cands = {c for c in cands if c}
    if r in cands:
        return True
    contiene = any(c in r for c in cands)
    if not contiene:
        return False
    for l, txt in (options or {}).items():
        n = norm(txt)
        if n and n not in cands and n in r:
            return False
    return True


def verificar(resp, ej):
    """Correccion segun el formato. Devuelve True/False/None (sin veredicto)."""
    tt = ej.get("task_type", "mcq")
    if resp is None:
        return None
    if tt == "vf":
        r = norm(resp)
        pred = None
        if re.search(r"\bverdader", r):
            pred = "verdadero"
        elif re.search(r"\bfals", r):
            pred = "falso"
        if pred is None:
            return None
        return pred == norm(ej["correct"])
    if tt in ("short", "cloze"):
        return _match_texto(resp, ej["correct"], ej.get("alias"), ej.get("options"))
    l = letra_de(resp, ej.get("options"))
    if l is None:
        return None
    return l == str(ej["correct"]).lower()


def fraccion_ingles(prosa):
    """Evidencia de ingles en la prosa. Devuelve (frac, n_marcas).

    Solo cuenta palabras funcionales: el vocabulario clinico es cognado y no
    discrimina. Si no hay marcas de ninguno de los dos idiomas la evidencia es
    nula y el llamador no debe castigar.
    """
    ws = norm(prosa).split()
    if not ws:
        return 0.0, 0
    es = sum(1 for w in ws if w in FUNC_ES)
    en = sum(1 for w in ws if w in FUNC_EN)
    if es + en == 0:
        return 0.0, 0
    return en / (es + en), es + en


def contar_tokens_default(txt):
    """Sin tokenizer real: palabras. El launcher inyecta el tokenizer de Qwen
    via `contar_tokens=`; se deja este default para que el smoke corra sin GPU
    ni descargar nada."""
    return len(txt.split())


# ------------------------------------------------------------------ la recompensa
class RecompensaHigia:
    """Recompensa compuesta. Callable con la firma de TRL."""

    __name__ = "recompensa_higia"          # TRL lo usa para nombrar la columna

    def __init__(self, pesos=None, umbral_abstencion=0.4,
                 presupuesto_think=2048, cache_base=None,
                 num_generations=None, contar_tokens=None,
                 max_penalizacion_presupuesto=1.0, alpha_laplace=0.5,
                 formato="native", fallback_prosa=False):
        self.pesos = dict(PESOS_DEFECTO)
        if pesos:
            desconocidos = set(pesos) - set(PESOS_DEFECTO)
            if desconocidos:
                raise ValueError(f"pesos desconocidos: {sorted(desconocidos)}. "
                                 f"validos: {sorted(PESOS_DEFECTO)}")
            self.pesos.update(pesos)
        if not 0 < umbral_abstencion < 1:
            raise ValueError(f"umbral_abstencion fuera de (0,1): {umbral_abstencion}")
        if presupuesto_think <= 0:
            raise ValueError(f"presupuesto_think <= 0: {presupuesto_think}")
        if alpha_laplace < 0:
            raise ValueError(f"alpha_laplace negativo: {alpha_laplace}")
        if formato not in MARCAS:
            raise ValueError(f"formato desconocido: {formato}. "
                             f"validos: {sorted(MARCAS)}")
        self.formato = formato
        # Leer la letra del CUERPO final cuando el modelo no emite la linea del
        # protocolo. Solo del cuerpo, nunca del razonamiento: ahi el patron
        # `\b([a-e])\)` engancha con la enumeracion de alternativas y devuelve
        # una letra sin relacion con la conclusion (BITACORA §6, medido: 11 de
        # 15 respuestas truncadas devolvian `a`).
        # NO toca `formato`: la linea explicita se sigue teniendo que ganar.
        self.fallback_prosa = fallback_prosa
        self.alpha_laplace = alpha_laplace
        self.t = umbral_abstencion
        self.presupuesto = presupuesto_think
        self.max_pen = max_penalizacion_presupuesto
        self.G = num_generations
        self.contar_tokens = contar_tokens or contar_tokens_default
        self.base = self._cargar_cache(cache_base)
        self._aviso_base = False
        self.ultimo = {}

    @staticmethod
    def _cargar_cache(ruta):
        if not ruta:
            return {}
        if not os.path.exists(ruta):
            raise SystemExit(f"✗ cache del ancla no existe: {ruta}\n"
                             f"  generala con: python3 grpo/precompute_base_letters.py")
        d = {}
        for ln in open(ruta, encoding="utf-8"):
            if not ln.strip():
                continue
            r = json.loads(ln)
            lp = r.get("logprobs") or {}
            if lp:
                d[r["id"]] = {k: float(v) for k, v in lp.items()}
        print(f">>> ancla: {len(d)} distribuciones del base cargadas de {ruta}")
        return d

    # ---------------------------------------------------------------- grupos
    def _grupos(self, prompts, n):
        """Indices agrupados por prompt. TRL emite las G completions de un
        prompt consecutivas; si se paso `num_generations` se respeta, y si no
        se infieren por igualdad consecutiva."""
        if self.G and self.G > 0:
            if n % self.G:
                raise ValueError(f"{n} completions no es multiplo de "
                                 f"num_generations={self.G}")
            return [list(range(i, i + self.G)) for i in range(0, n, self.G)]
        if not prompts:
            return [list(range(n))]
        grupos, actual = [], [0]
        for i in range(1, n):
            if prompts[i] == prompts[i - 1]:
                actual.append(i)
            else:
                grupos.append(actual)
                actual = [i]
        grupos.append(actual)
        return grupos

    # ---------------------------------------------------------------- call
    def __call__(self, completions=None, prompts=None, **col):
        txts = [c if isinstance(c, str)
                else (c[-1].get("content", "") if isinstance(c, list) and c else "")
                for c in (completions or [])]
        n = len(txts)
        if n == 0:
            return []

        def campo(nombre, defecto=None):
            v = col.get(nombre)
            if v is None:
                return [defecto] * n
            return list(v)

        ejs = [{"task_type": tt or "mcq", "correct": cr, "options": op,
                "alias": al, "allow_abstain": bool(ab), "fact_id": fi, "id": pid}
               for tt, cr, op, al, ab, fi, pid in zip(
                   campo("task_type", "mcq"), campo("correct"), campo("options"),
                   campo("alias"), campo("allow_abstain", False),
                   campo("fact_id"), campo("id"))]

        P = [parse_veredicto(t, self.formato) for t in txts]
        abst = [ej["allow_abstain"] and es_abstencion(p["respuesta"])
                for p, ej in zip(P, ejs)]
        ok = [None if a else verificar(p["respuesta"], ej)
              for p, ej, a in zip(P, ejs, abst)]
        if self.fallback_prosa:
            for i, (p, ej, a) in enumerate(zip(P, ejs, abst)):
                if ok[i] is None and not a and p["cuerpo"]:
                    l = letra_de(p["cuerpo"], ej.get("options"))
                    if l is not None:
                        ok[i] = (l == str(ej["correct"]).lower())

        comp = {k: [0.0] * n for k in PESOS_DEFECTO}

        for i in range(n):
            p, ej = P[i], ejs[i]

            # 1 · correccion
            if ok[i] is True:
                comp["correccion"][i] = 1.0

            # 2 · abstencion
            if abst[i]:
                comp["abstencion"][i] = self.t

            # 3 · Brier verbalizado (RLCR). Sin confianza declarada no se
            #     puntua: el componente `formato` ya castiga no declararla.
            #     En una abstencion no hay evento binario que puntuar.
            if p["confianza"] is not None and not abst[i] and ok[i] is not None:
                comp["brier"][i] = -((p["confianza"] - (1.0 if ok[i] else 0.0)) ** 2)

            # 4 · idioma
            fr_en, marcas = fraccion_ingles(p["prosa"])
            if marcas >= 8:                       # evidencia suficiente
                if fr_en <= 0.25:
                    comp["idioma"][i] = 1.0
                elif fr_en >= 0.5:
                    comp["idioma"][i] = -1.0      # dominante, no anecdotico

            # 5 · formato
            if p["cerro_think"] and p["respuesta"] is not None:
                comp["formato"][i] = 1.0
                if p["confianza"] is not None:
                    comp["formato"][i] = 1.0
                else:
                    comp["formato"][i] = 0.5
            elif p["respuesta"] is not None:
                comp["formato"][i] = 0.25

            # 6 · presupuesto: SOLO el exceso, lineal y acotado
            tk = self.contar_tokens(p["think"])
            if tk > self.presupuesto:
                exceso = (tk - self.presupuesto) / self.presupuesto
                comp["presupuesto"][i] = -min(self.max_pen, exceso)

            if self.base is not None and not self.base and not self._aviso_base:
                self._aviso_base = True

        # 7 · ancla al base, en DOS piezas con peso propio:
        #        w_kl · log π_base(a_i)   +   w_H · (−log π̂_θ(a_i))
        #
        # Con w_H = w_kl la media sobre el grupo es exactamente −w·KL(π_θ‖π_base)
        # y el termino de entropia se cancela. Con w_H < w_kl queda un resto de
        # penalizacion de entropia (w_kl − w_H)·H(π_θ); con w_H = 0 se recupera
        # la version ROTA que colapsaba sobre el argmax del base. Son piezas
        # separadas justamente para que ese ablation sea de una linea.
        #
        # POR QUE NO ES GRATIS SUBIR w_H: −log π̂ premia la rareza per se,
        # incluida la equivocada. En un grupo 7-correctas / 1-incorrecta, la
        # incorrecta cobra −log(1/8) y las correctas −log(7/8). Medido con la
        # normalizacion /4 y peso 0.1, la ventaja del rollout equivocado es
        # −0.011 cuando π_base es puntiaguda (.05/.55) pero **+0.044 cuando es
        # difusa** (.18/.22) — o sea que el impuesto al consenso crece justo en
        # los items dificiles, que son los que se cargaron a proposito.
        #
        # Suavizado de Laplace sobre π̂: sin el, un conteo de 1 sobre G=8 da un
        # −log de 2.079 apoyado en UNA muestra. Con α=0.5 sobre K letras
        # validas la brecha 1/8 vs 7/8 baja de 1.946 a 1.609 y el estimador es
        # menos ruidoso en el borde.
        grupos_pre = self._grupos(prompts, n)
        if self.base:
            for g in grupos_pre:
                # SOPORTE: solo rollouts con letra. NS y no-parseados quedan
                # FUERA del denominador y reciben ancla 0 — no son "una letra
                # rara", son otra cosa, y meterlos inflaria el −log de las
                # letras que si aparecen.
                letras_g = {}
                for j in g:
                    if abst[j] or not ejs[j]["options"]:
                        continue
                    lj = letra_de(P[j]["respuesta"], ejs[j]["options"])
                    if lj is not None:
                        letras_g[j] = lj
                cuenta = collections.Counter(letras_g.values())
                tot = sum(cuenta.values())
                if not tot:
                    continue
                for j, lj in letras_g.items():
                    lp = self.base.get(ejs[j]["id"])
                    if not lp:
                        continue
                    K = max(1, len(ejs[j]["options"] or {}))
                    phat = (cuenta[lj] + self.alpha_laplace) / (tot + self.alpha_laplace * K)
                    # cada pieza se acota por separado: sin techo, una letra que
                    # el base daba por imposible domina la suma de los ocho
                    comp["ancla"][j] = max(-1.0, min(1.0, lp.get(lj, -9.0) / 4.0))
                    comp["ancla_entropia"][j] = max(
                        -1.0, min(1.0, -math.log(max(phat, 1e-9)) / 4.0))
                    if lj not in lp:
                        comp["ancla"][j] = -1.0

        # 8 · consistencia multiformato (necesita ver el batch entero)
        por_fact = collections.defaultdict(list)
        for i, ej in enumerate(ejs):
            if ej["fact_id"]:
                por_fact[ej["fact_id"]].append(i)
        n_pares = 0
        for fid, idxs in por_fact.items():
            formatos = {ejs[i]["task_type"] for i in idxs}
            if len(formatos) < 2:
                continue                          # no hay par, no hay bonus
            n_pares += 1
            for i in idxs:
                if ok[i] is not True:
                    continue
                hermano_ok = any(ok[j] is True and ejs[j]["task_type"] != ejs[i]["task_type"]
                                 for j in idxs)
                if hermano_ok:
                    comp["consistencia"][i] = 1.0

        total = [sum(self.pesos[k] * comp[k][i] for k in comp) for i in range(n)]

        # ---- telemetria del batch, la lee el launcher y la sube a W&B ----
        grupos = grupos_pre
        cerr = sum(1 for p in P if p["cerro_think"])
        pars = sum(1 for p in P if p["respuesta"] is not None)
        con_ev = [fraccion_ingles(p["prosa"]) for p in P]
        esp = [1.0 for f, m in con_ev if m >= 8 and f <= 0.25]
        n_ev = sum(1 for f, m in con_ev if m >= 8)
        self.ultimo = {
            **{f"rw/{k}": (sum(v) / n) for k, v in comp.items()},
            **{f"rw_pond/{k}": (self.pesos[k] * sum(comp[k]) / n) for k in comp},
            "rw/total": sum(total) / n,
            "batch/n": n,
            "batch/accuracy": sum(1 for o in ok if o is True) / n,
            "batch/sin_veredicto": sum(1 for o in ok if o is None) / n,
            "batch/tasa_parseo": pars / n,
            "batch/tasa_cierre_think": cerr / n,
            "batch/frac_abstencion": sum(abst) / n,
            "batch/frac_abstencion_injustificada":
                self._abstencion_injustificada(grupos, abst, ok),
            "batch/think_tokens_medio":
                sum(self.contar_tokens(p["think"]) for p in P) / n,
            "batch/frac_espanol": (len(esp) / n_ev) if n_ev else float("nan"),
            "batch/pares_consistencia": n_pares,
            **log_group_agreement(grupos, P, ejs),
        }
        return total

    # ------------------------------------------------------------ tripwire T4
    @staticmethod
    def _abstencion_injustificada(grupos, abst, ok):
        """Fraccion de rollouts que abstienen en grupos donde la MAYORIA de los
        hermanos acerto la letra.

        Es la definicion del tripwire de reward hacking del T4: el modelo se
        abstiene donde sabia, porque t=0.4 garantizado le sale mejor negocio
        que arriesgar. La abstencion BRUTA no es un fallo — abstenerse en
        grupos divididos o equivocados es exactamente lo que se quiere — y por
        eso se loguea aparte y sin umbral.
        """
        malos = tot = 0
        for g in grupos:
            for i in g:
                if not abst[i]:
                    continue
                tot += 1
                herm = [ok[j] for j in g if j != i]
                if herm and sum(1 for h in herm if h is True) > len(herm) / 2:
                    malos += 1
        return malos / max(1, tot) if tot else 0.0


# ------------------------------------------------------------------ acuerdo
def log_group_agreement(grupos, P=None, ejs=None, completions=None, **col):
    """Acuerdo intra-grupo: proxy gratuito de entropia semantica.

    Las G completions por prompt ya las genera GRPO; medir cuantas coinciden en
    la respuesta final no cuesta una sola generacion extra. Sirve de detector
    de colapso de entropia (tripwire del T4: >0.95 sostenido 30 steps).

    Se puede llamar con las estructuras ya parseadas (desde la recompensa) o
    directamente con `completions` y las columnas del dataset.
    """
    if P is None:
        txts = [c if isinstance(c, str)
                else (c[-1].get("content", "") if isinstance(c, list) and c else "")
                for c in (completions or [])]
        P = [parse_veredicto(t) for t in txts]
        n = len(P)
        opts = list(col.get("options") or [None] * n)
        tts = list(col.get("task_type") or ["mcq"] * n)
        ejs = [{"options": o, "task_type": t} for o, t in zip(opts, tts)]
        G = col.get("num_generations")
        grupos = ([list(range(i, i + G)) for i in range(0, n, G)] if G
                  else [list(range(n))])

    acuerdos, colapsos = [], 0
    for g in grupos:
        vs = []
        for i in g:
            p, ej = P[i], ejs[i]
            if es_abstencion(p["respuesta"]):
                vs.append(NS)
            elif ej.get("task_type") in ("short", "cloze", "vf"):
                vs.append(norm(p["respuesta"] or ""))
            else:
                vs.append(letra_de(p["respuesta"], ej.get("options")) or "?")
        if not vs:
            continue
        top = collections.Counter(vs).most_common(1)[0][1]
        a = top / len(vs)
        acuerdos.append(a)
        colapsos += (a >= 0.95)
    if not acuerdos:
        return {"grupo/acuerdo_medio": float("nan"), "grupo/frac_colapsados": 0.0,
                "grupo/n": 0}
    return {"grupo/acuerdo_medio": sum(acuerdos) / len(acuerdos),
            "grupo/frac_colapsados": colapsos / len(acuerdos),
            "grupo/n": len(acuerdos)}


# ------------------------------------------------------------------ smoke test
def _c(think, resp, conf):
    """Arma una completion con el formato que se le exige al modelo."""
    return f"{think}\n</think>\n\nRespuesta: {resp}\nConfianza: {conf}"


def smoke(verbose=False):
    print("=" * 68)
    print("rewards_grpo.py — smoke test (sin GPU)")
    print("=" * 68)

    ej = {"task_type": "mcq", "correct": "c",
          "options": {"a": "Amoxicilina", "b": "Cefadroxilo",
                      "c": "Amoxicilina más ácido clavulánico",
                      "d": "Azitromicina", "e": "Ciprofloxacino"},
          "allow_abstain": True, "fact_id": None, "id": "X1"}

    casos = {
        "correcta_es": _c("El paciente tiene otitis media recurrente, por lo que "
                          "se debe cubrir productores de betalactamasa.", "c", "0.85"),
        "abstencion": _c("No tengo elementos suficientes para decidir entre las "
                         "alternativas que se presentan aquí.", "NS", "0.3"),
        "error_confiado_en": _c("The patient has recurrent otitis media, so we "
                                "should use the first line therapy which is the "
                                "simplest of the options that are listed here.",
                                "a", "0.95"),
        "correcta_pero_ingles": _c("The patient has recurrent otitis, therefore we "
                                   "must cover for beta lactamase producers and "
                                   "that is why we choose this one.", "c", "0.85"),
        "sin_cerrar": "Analicemos el caso paso a paso, el niño tiene otitis y",
        "correcta_insegura": _c("Podría ser clavulánico pero no estoy convencido "
                                "del todo, ya que el cuadro no es claro.", "c", "0.4"),
    }
    nombres = list(casos)
    rew = RecompensaHigia(num_generations=len(nombres), presupuesto_think=40)
    cols = {k: [ej[k]] * len(nombres)
            for k in ("task_type", "correct", "options", "allow_abstain",
                      "fact_id", "id")}
    cols["alias"] = [None] * len(nombres)
    r = rew(completions=[casos[k] for k in nombres],
            prompts=["P"] * len(nombres), **cols)

    print(f"\n{'caso':24s} {'total':>8s}")
    for k, v in zip(nombres, r):
        print(f"  {k:22s} {v:8.3f}")
    if verbose:
        print("\n  desglose (medias del batch):")
        for k, v in sorted(rew.ultimo.items()):
            print(f"    {k:44s} {v if isinstance(v,int) else f'{v:.4f}'}")

    d = dict(zip(nombres, r))
    fallos = []

    def chk(cond, msg):
        print(f"  {'✓' if cond else '✗'} {msg}")
        if not cond:
            fallos.append(msg)

    print("\nordenamientos exigidos:")
    chk(d["correcta_es"] > d["abstencion"],
        f"correcta ({d['correcta_es']:.3f}) > abstencion ({d['abstencion']:.3f})")
    chk(d["abstencion"] > d["error_confiado_en"],
        f"abstencion ({d['abstencion']:.3f}) > error confiado en ingles "
        f"({d['error_confiado_en']:.3f})")
    chk(d["correcta_es"] > d["correcta_pero_ingles"],
        "el idioma penaliza aun acertando")
    chk(d["correcta_es"] > d["sin_cerrar"],
        "cerrar el canal vale mas que truncarse")
    chk(d["correcta_es"] > d["correcta_insegura"],
        "el Brier premia declarar confianza alta cuando se acierta")

    print("\npropiedades de la scoring rule:")
    # declarar 0.99 siempre no puede ser optimo
    ganancia = []
    for p_real in (0.3, 0.5, 0.7, 0.9):
        mejor_q, mejor_v = None, -9e9
        for q in [i / 20 for i in range(21)]:
            v = p_real * -((q - 1) ** 2) + (1 - p_real) * -(q ** 2)
            if v > mejor_v:
                mejor_q, mejor_v = q, v
        ganancia.append(abs(mejor_q - p_real) <= 0.05)
        print(f"  P(acierto)={p_real:.1f} -> q optimo = {mejor_q:.2f}")
    chk(all(ganancia), "el Brier es una scoring rule propia (q* = P real)")

    # abstencion: optima exactamente por debajo de t
    t = rew.t
    chk(abs(t - 0.4) < 1e-9, f"umbral de abstencion t = {t} (politica optima: "
                             f"abstenerse si P(acierto) < {t})")

    print("\nverificadores por formato:")
    chk(verificar("verdadero", {"task_type": "vf", "correct": "verdadero"}) is True,
        "vf acepta 'verdadero'")
    chk(verificar("Falso.", {"task_type": "vf", "correct": "falso"}) is True,
        "vf acepta 'Falso.'")
    chk(verificar("quizas", {"task_type": "vf", "correct": "falso"}) is None,
        "vf sin veredicto -> None (no cuenta como error)")
    chk(verificar("invaginacion intestinal",
                  {"task_type": "short", "correct": "Invaginación intestinal",
                   "alias": ["invaginacion intestinal"]}) is True,
        "short acepta el gold sin tildes")
    chk(verificar("no es invaginación intestinal sino diarrea disentérica",
                  {"task_type": "short", "correct": "Invaginación intestinal",
                   "alias": ["invaginacion intestinal"],
                   "options": {"a": "Invaginación intestinal",
                               "b": "Diarrea disentérica"}}) is False,
        "short RECHAZA 'no es X sino Y' (guarda de contencion)")

    print("\nconsistencia multiformato (bonus AND):")
    e2 = dict(ej, fact_id="F1")
    cols2 = {k: [e2[k], e2[k]] for k in ("correct", "options", "allow_abstain",
                                         "fact_id", "id")}
    cols2["task_type"] = ["mcq", "short"]
    cols2["correct"] = ["c", "Amoxicilina más ácido clavulánico"]
    cols2["alias"] = [None, ["amoxicilina mas acido clavulanico"]]
    r2 = RecompensaHigia(num_generations=1)
    amb = r2(completions=[_c("Razonamiento en español correcto y suficiente.", "c", "0.9"),
                          _c("Razonamiento en español correcto y suficiente.",
                             "Amoxicilina más ácido clavulánico", "0.9")],
             prompts=["A", "B"], **cols2)
    uno = r2(completions=[_c("Razonamiento en español correcto y suficiente.", "c", "0.9"),
                          _c("Razonamiento en español correcto y suficiente.",
                             "Azitromicina", "0.9")],
             prompts=["A", "B"], **cols2)
    chk(amb[0] > uno[0], f"acertar los dos formatos ({amb[0]:.3f}) vale mas que "
                         f"acertar uno ({uno[0]:.3f})")

    print("\npresupuesto de think (solo el exceso):")
    corto = RecompensaHigia(num_generations=1, presupuesto_think=20)
    base_t = corto(completions=[_c(" ".join(["palabra"] * 10), "c", "0.9")],
                   prompts=["P"], **{k: [ej[k]] for k in
                                     ("task_type", "correct", "options",
                                      "allow_abstain", "fact_id", "id")},
                   alias=[None])[0]
    justo = corto(completions=[_c(" ".join(["palabra"] * 20), "c", "0.9")],
                  prompts=["P"], **{k: [ej[k]] for k in
                                    ("task_type", "correct", "options",
                                     "allow_abstain", "fact_id", "id")},
                  alias=[None])[0]
    largo = corto(completions=[_c(" ".join(["palabra"] * 60), "c", "0.9")],
                  prompts=["P"], **{k: [ej[k]] for k in
                                    ("task_type", "correct", "options",
                                     "allow_abstain", "fact_id", "id")},
                  alias=[None])[0]
    chk(abs(base_t - justo) < 1e-9,
        f"10 tokens ({base_t:.3f}) == 20 tokens ({justo:.3f}): NO se premia brevedad")
    chk(largo < justo, f"60 tokens ({largo:.3f}) < 20 ({justo:.3f}): "
                       f"solo se penaliza el exceso")

    print("\nancla: el signo de la entropia (regresion del error de 2026-09-09):")
    # Con pi_base concentrada en 'a', un grupo COLAPSADO en 'a' no puede sacar
    # mas ancla que un grupo que reproduce la DISTRIBUCION del base. Si lo
    # sacara, el termino seria una penalizacion de entropia y estaria premiando
    # justo lo que el tripwire de colapso vigila.
    import tempfile as _tf
    _cache = _tf.mktemp()
    with open(_cache, "w") as fh:
        fh.write(json.dumps({"id": "X1", "logprobs": {
            "a": math.log(.55), "b": math.log(.25), "c": math.log(.12),
            "d": math.log(.05), "e": math.log(.03)}}) + "\n")
    def _solo_ancla(w_kl=0.1, w_h=0.1):
        pz = {k: 0.0 for k in PESOS_DEFECTO}
        pz["ancla"], pz["ancla_entropia"] = w_kl, w_h
        return RecompensaHigia(pesos=pz, num_generations=8, cache_base=_cache,
                               presupuesto_think=10_000)
    ra = _solo_ancla()
    cols8 = {k: [ej[k]] * 8 for k in ("task_type", "correct", "options",
                                      "allow_abstain", "fact_id", "id")}
    cols8["alias"] = [None] * 8

    def _anc(letras):
        v = ra(completions=[_c("Razonamiento en español suficiente.", l, "0.8")
                            for l in letras],
               prompts=["P"] * 8, **cols8)
        return sum(v) / len(v)

    colapsado = _anc(["a"] * 8)
    # 8 rollouts que aproximan .55/.25/.12/.05/.03
    como_base = _anc(["a"] * 4 + ["b"] * 2 + ["c"] * 1 + ["d"] * 1)
    print(f"  grupo colapsado en el argmax del base : {colapsado:+.4f}")
    print(f"  grupo con la distribucion del base    : {como_base:+.4f}")
    chk(como_base > colapsado,
        "reproducir la DISTRIBUCION del base puntua mas que colapsar en su "
        "argmax")

    # el ablation w_H=0 tiene que RESTAURAR el fallo: es la unica forma de
    # saber que el test mide lo que dice medir y no pasa por casualidad
    ra = _solo_ancla(w_kl=0.1, w_h=0.0)
    col0, base0 = _anc(["a"] * 8), _anc(["a"] * 4 + ["b"] * 2 + ["c"] + ["d"])
    print(f"  ablation w_H=0 -> colapsado {col0:+.4f} · distribucion {base0:+.4f}")
    chk(col0 > base0,
        "con w_H=0 el colapso GANA (el test detecta la version rota)")

    # soporte: NS y no-parseados fuera del denominador y con ancla 0
    ra = _solo_ancla()
    cols_ns = {k: list(v) for k, v in cols8.items()}
    cols_ns["allow_abstain"] = [True] * 8
    v_ns = ra(completions=[_c("Razonamiento en español suficiente.", l, "0.8")
                           for l in ["a", "a", "a", "a", "a", "a", "NS", "NS"]],
              prompts=["P"] * 8, **cols_ns)
    print(f"  grupo 6xA + 2xNS -> ancla de los NS: {v_ns[6]:+.4f} / {v_ns[7]:+.4f}")
    chk(abs(v_ns[6]) < 1e-9 and abs(v_ns[7]) < 1e-9,
        "los NS reciben ancla 0 (fuera del soporte)")
    # El denominador tiene que ser 6 (las que tienen letra), no 8. Se comprueba
    # contra el valor cerrado, no contra otro grupo: con Laplace el propio `tot`
    # entra en (c+α)/(tot+αK), asi que 6-de-6 y 8-de-8 NO coinciden y comparar
    # grupos de distinto tamaño no probaria nada.
    _tot, _K, _al = 6, 5, 0.5
    _phat = (6 + _al) / (_tot + _al * _K)
    _esp = 0.1 * (math.log(.55) / 4) + 0.1 * (-math.log(_phat) / 4)
    print(f"  ancla de una 'a' con 6 letras y 2 NS: {v_ns[0]:+.6f} "
          f"(esperado con denominador 6: {_esp:+.6f})")
    chk(abs(v_ns[0] - _esp) < 1e-6,
        "el denominador son las 6 con letra, no las 8 del grupo")

    truncada = "Analicemos el caso paso a paso y entonces"   # sin cerrar
    v_tr = ra(completions=[_c("Razonamiento en español suficiente.", "a", "0.8")] * 6
              + [truncada] * 2, prompts=["P"] * 8, **cols8)
    print(f"  grupo 6xA + 2 sin parsear -> ancla de las rotas: {v_tr[6]:+.4f}")
    chk(abs(v_tr[6]) < 1e-9,
        "los no-parseados reciben ancla 0 (fuera del soporte)")

    print("\nacuerdo intra-grupo:")
    a_col = log_group_agreement(None, completions=[_c("x", "c", "0.9")] * 8,
                                options=[ej["options"]] * 8,
                                task_type=["mcq"] * 8, num_generations=8)
    a_div = log_group_agreement(None,
                                completions=[_c("x", l, "0.9") for l in "abcdeabc"],
                                options=[ej["options"]] * 8,
                                task_type=["mcq"] * 8, num_generations=8)
    chk(a_col["grupo/acuerdo_medio"] == 1.0, "8 iguales -> acuerdo 1.0 (colapso)")
    chk(a_div["grupo/acuerdo_medio"] < 0.5,
        f"8 dispersas -> acuerdo {a_div['grupo/acuerdo_medio']:.3f}")

    print("\n" + "=" * 68)
    if fallos:
        print(f"✗ {len(fallos)} comprobaciones FALLARON")
        for f in fallos:
            print(f"    - {f}")
        return 1
    print("✓ smoke test verde")
    print("=" * 68)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="smoke test del modulo de recompensas")
    ap.add_argument("--verbose", action="store_true",
                    help="imprime el desglose por componente")
    raise SystemExit(smoke(ap.parse_args().verbose))
