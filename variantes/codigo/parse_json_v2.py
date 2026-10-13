"""parse_json_v2 — criterio corregido de «JSON válido» para la generación abierta.

VERSION = "v2.0" (13-oct-2026). No reemplaza al parser de `eval_ner_clinico.py`
(@cdd58ed, v1), que sigue siendo el que produjo todas las salidas archivadas.
Sirve para RE-CLASIFICARLAS sin generar nada nuevo.

Por qué existe (§GRPO-11, sorpresa 3): el v1 busca `\\{.*\\}` en todo el texto
cuando el modelo no cierra el canal de razonamiento, y recupera el JSON de
ejemplo que el modelo copia de la instrucción mientras razona
(`{"menciones": ["mención literal", ...]}`). Ese «rescate» cuenta como JSON
válido y no es una respuesta.

Criterio v2: es JSON válido solo el objeto con clave "menciones" que el modelo
EMITE COMO RESPUESTA:
  1. si el modelo tiene canal de razonamiento (`canal` = su marca de cierre),
     solo cuenta lo que viene DESPUÉS de cerrarlo; canal sin cerrar = no válido;
  2. se descarta el eco de la plantilla: un objeto cuyas menciones son todas
     marcadores de la instrucción ("mención literal", "...");
  3. entre los objetos que quedan se toma el ÚLTIMO (la respuesta final, no un
     borrador intermedio); si ninguno parsea, se intenta el rescate de un JSON
     truncado al final (`salvar_json` de v1) — una respuesta cortada por el tope
     sigue siendo una respuesta emitida;
  4. `{"menciones": []}` es una respuesta válida (abstención genuina).
"""
import json
import re
import unicodedata

VERSION = "v2.0"

# marcadores de la plantilla de PROMPT en eval_ner_clinico.py
_PLANTILLA = {"mencion literal", ""}


def _norm(t):
    t = unicodedata.normalize("NFKD", str(t).lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", t).strip()


def es_eco(menciones):
    """True si la lista es la plantilla de la instrucción (no vacía y toda marcadores)."""
    n = [_norm(m).strip(" .…") for m in menciones]
    return bool(n) and all(x in _PLANTILLA for x in n) and "mencion literal" in n


def _salvar(s):
    """Rescate de un JSON truncado (idéntico a `salvar_json` de v1)."""
    cands = [i + 1 for i, c in enumerate(s) if c in '"]}']
    for corte in reversed(cands):
        t = s[:corte].rstrip().rstrip(",")
        for suf in ("", "]}", '"]}', "}", "]"):
            try:
                j = json.loads(t + suf)
            except Exception:
                continue
            if isinstance(j, dict) and "menciones" in j:
                return j
    return None


def _objetos(cuerpo):
    """Todos los objetos JSON completos con clave "menciones", en orden de aparición."""
    dec, out = json.JSONDecoder(), []
    for i, c in enumerate(cuerpo):
        if c != "{":
            continue
        try:
            j, _ = dec.raw_decode(cuerpo, i)
        except Exception:
            continue
        if isinstance(j, dict) and "menciones" in j and isinstance(j["menciones"], list):
            out.append(j)
    return out


def parse_json_v2(texto, canal=None):
    """Devuelve {"ok": bool, "menciones": list[str], "motivo": str, "version": VERSION}.

    canal: marca de cierre del razonamiento ("</think>", "## Final Response") o
    None si el modelo no tiene canal y todo el texto es respuesta.
    motivo ∈ {"ok", "vacia", "canal_sin_cerrar", "eco", "sin_json", "rescate_truncado"}.
    """
    r = lambda ok, men, mot: {"ok": ok, "menciones": men, "motivo": mot, "version": VERSION}
    if not texto or not texto.strip():
        return r(False, [], "vacia")
    if canal:
        if canal not in texto:
            return r(False, [], "canal_sin_cerrar")
        cuerpo = texto.split(canal, 1)[1]
    else:
        cuerpo = texto
    objs = _objetos(cuerpo)
    genuinos = [o for o in objs if not es_eco([str(x) for x in o["menciones"]])]
    if genuinos:
        return r(True, [str(x) for x in genuinos[-1]["menciones"]], "ok")
    if objs:
        return r(False, [], "eco")
    k = cuerpo.rfind('{"menciones"')
    if k < 0:
        k = cuerpo.rfind("{")
    if k >= 0:
        j = _salvar(cuerpo[k:])
        if j is not None:
            # v1 puede cerrar la cadena cortada como "" (el arnés la descarta al puntuar)
            men = [str(x) for x in (j.get("menciones") or []) if str(x).strip()]
            if es_eco(men):
                return r(False, [], "eco")
            return r(True, men, "rescate_truncado")
    return r(False, [], "sin_json")
