#!/usr/bin/env python3
"""
generar_harness.py — genera el harness local con el corte de bucle.
===================================================================
Lee `~/higia/shared/tools/eval_accuracy.py`, le aplica los parches y escribe
`tools/eval_accuracy_variantes.py`. **El harness compartido NO se toca**: lo
usan también `higia-uq` y `eunacom_eval`, y parchearlo cambiaría `pred_text`
y `agree_elic_text` de todas sus mediciones.

El archivo generado es un ARTEFACTO: no se edita a mano, se regenera. Si el
harness compartido cambia, hay que volver a correr esto; el script verifica
los anclajes y aborta si el original se movió.

Idempotente, verifica anclajes, compila antes de escribir. DRY-RUN por defecto.

QUÉ ARREGLA
-----------
Los modelos de SFT parcial (top20/top25) muchas veces no emiten EOS y entran
en bucle repitiendo el bloque "## Final Response" hasta agotar `max_new`.
Medido en el checkpoint top25, condición `original`: solo 11/40 respuestas
terminaron, el 47% traía el bucle y el bloque final se repetía hasta 10 veces.

Eso produce dos daños distintos, y se corrigen los dos:

1. GENERACIÓN. Criterio de parada que corta en cuanto aparece un segundo
   "## Final Response" o cualquier "## Thinking" (el prompt ya abre el bloque
   de razonamiento, así que uno nuevo es un reinicio). Además se trunca el
   texto guardado al final del primer bloque, de modo que `response` queda
   limpio. Efecto colateral bienvenido: se dejan de gastar cientos de tokens
   por pregunta generando basura.

2. PARSER DE TEXTO. `parse_text_letter` hacía
       seg = gtxt.split("## Final Response", 1)[1] if ... else gtxt
   así que si la generación se cortó ANTES de declarar la respuesta final,
   buscaba la letra en el razonamiento completo, y el patrón `\\b([a-e])\\)`
   enganchaba con la enumeración de alternativas ("Veamos las opciones: a) ..."),
   devolviendo `a` sin relación con la conclusión. Medido en el top25:

       subgrupo                        acuerdo elicit/texto
       CON "## Final Response"                 1.000
       SIN  "## Final Response"                0.357   <- artefacto del parser

   Una respuesta que nunca declaró su conclusión es IMPARSEABLE, y eso es un
   `None` que el harness ya excluye del estadístico, no una letra inventada.

QUÉ **NO** CAMBIA
-----------------
* La elicitación. Se verificó que el bucle no la contamina: recalculando 51
  respuestas con la generación completa y truncada, 0 cambiaron de letra y la
  accuracy fue idéntica (0.8431). El modelo repite la MISMA conclusión, así
  que el bucle es redundante, no contradictorio.
* La semántica de `finished`, que sigue significando "emitió EOS". Se agrega
  un campo nuevo `stop_reason` (eos | bucle | max_new) para distinguir.
* Con `--sin_corte_bucle` el harness generado se comporta como el original,
  para poder medir el antes/después con el mismo binario.

PRESUPUESTO DE RAZONAMIENTO (budget forcing)
--------------------------------------------
Segundo bloque de parches, independiente del corte de bucle. Medido sobre las
1229 `original`: el base razona 1414 palabras de media y el top25_3ep_native
387, con el corpus de entrenamiento en 357 (p10=264, p90=465). Y estratificando
por dificultad, el largo del top25 está CONGELADO (329 -> 415 palabras de Q1 a
Q5) mientras el base escala (691 -> 2316), justo donde pierde 13 puntos.

Para poder atribuir esa pérdida al presupuesto —y no al idioma, a las 8 capas o
a los 369 pasos— hace falta mover el largo sin reentrenar. Dos flags:

  --think_budget N   TECHO. Genera en dos fases: hasta N tokens, y si el
                     razonamiento no se cerró solo, se INYECTA el cierre
                     ("</think>" o "## Final Response") y se deja que responda.
                     El resultado es un think corto **con respuesta bien
                     formada**, no un corte a media frase — que es lo que haría
                     bajar `max_new` a secas, y contaminaría la elicitación.

  --think_min N      PISO. Cuando el modelo cierra el razonamiento antes de N
                     tokens, se le BORRA el "</think>" y en su lugar se le
                     inyecta `--espera_texto`, que le da un motivo para seguir
                     razonando; hasta `--espera_max` veces. Es el mecanismo de
                     s1. Solo `native`: ahí "</think>" es un token único
                     (248069), así que el corte es exacto. En `markdown` la
                     frontera es multi-token y no se puede cortar limpio.

                     PRIMERA VERSIÓN, DESCARTADA: prohibir el token de cierre y
                     los EOS con un LogitsProcessor hasta llegar a N. No
                     funciona, y el modo de fallo es instructivo: el modelo
                     TERMINA su razonamiento real ("...amaurosis izquierda.
                     ¡Tiene sentido!") y como no puede cerrar ni parar, rellena.
                     Medido en 131 preguntas del top25 con piso 1200:

                         respuestas con caracteres CJK   93.8%  (baseline 0%)
                         repeticion de 5-gramas   media  0.584  (baseline 0.027)
                         pred_text imparseable       82/131  (baseline 2/131)
                         prediccion identica al baseline  129/131

                     O sea: cero efecto sobre la respuesta y una generacion
                     degenerada. No mide "deliberar mas", mide "emitir tokens
                     de mas". El reemplazo por "Espera" ataca justo eso: el
                     modelo sigue porque tiene algo que revisar, no porque se
                     le prohiba callarse.

Dos campos nuevos en la salida: `think_tokens` (tokens de razonamiento, para
verificar que el techo se respetó) y `cierre_forzado`. `stop_reason` gana el
valor `presupuesto`.

`think_tokens` se mide re-tokenizando el TEXTO anterior a la marca, no contando
ids, así que con el cierre inyectado da techo+1: el "\\n" con que empieza CIERRE
queda del lado del razonamiento. Verificado en smoke: --think_budget 24 ->
think_tokens 25. Es el largo efectivo, no una fuga del techo.

Y ojo con --respuesta_max: si queda corto, la respuesta se corta antes de
declarar la letra y `pred_text` sale None (el parser hace lo correcto, la
excluye). La decisión es por elicitación así que la accuracy no se mueve, pero
se pierde la señal de auditoría. La respuesta media del corpus son 112 tokens;
el default de 256 tiene holgura.

Advertencia de interpretación, que va en el análisis y no en el código: truncar
al base en N tokens NO equivale a que el SFT razone N nativamente. Los primeros
400 tokens del base son la apertura de un argumento de 2300, no un razonamiento
corto autocontenido. El número que sale es una COTA INFERIOR del base con
presupuesto corto.

Uso:
  python3 tools/generar_harness.py              # dry-run, muestra el diff
  python3 tools/generar_harness.py --generar
"""
import argparse
import difflib
import os
import py_compile
import tempfile

import rutas

ORIGEN_DEFAULT = os.path.expanduser("~/higia/shared/tools/eval_accuracy.py")
DESTINO = rutas.TOOLS / "eval_accuracy_variantes.py"

CABECERA = '''# ==========================================================================
#  ARCHIVO GENERADO — no editar a mano.
#
#  Se genera con:  python3 tools/generar_harness.py --generar
#  Origen        :  ~/higia/shared/tools/eval_accuracy.py
#
#  Es una copia del harness compartido con el corte de bucle de generación
#  aplicado. El compartido NO se modifica: lo usan higia-uq y eunacom_eval,
#  y el parche cambia pred_text y agree_elic_text de toda medición.
#
#  Si el harness compartido cambia, hay que regenerar este archivo. El
#  generador verifica los anclajes y aborta si el original se movió.
# ==========================================================================
'''

# ---------------------------------------------------------------- bloque 1
ANCLA_IMPORTS = "from transformers import AutoModelForCausalLM, AutoTokenizer"
NUEVO_IMPORTS = '''from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers import StoppingCriteria, StoppingCriteriaList

# [corte-de-bucle] ---------------------------------------------------------
# Los modelos de SFT parcial a veces no emiten EOS y repiten el bloque de
# respuesta hasta agotar max_new. Se corta en la primera repetición.
#
# Las marcas dependen del formato con que se entrenó el modelo:
#
#   markdown : el razonamiento va como secciones markdown dentro del content y
#              el canal <think> queda vacío. La frontera es la cadena
#              "## Final Response", que el modelo tiene que reproducir carácter
#              a carácter.
#   native   : el razonamiento va DENTRO del canal <think> de Qwen. La frontera
#              es "</think>", que es un token ÚNICO (248069) y no es token
#              especial, así que sobrevive a skip_special_tokens=True.
#
# En ambos casos el prompt deja el bloque de razonamiento ABIERTO, así que una
# marca de apertura nueva en la generación es un reinicio, y una segunda marca
# de cierre es el bucle.
MARCAS = {
    "markdown": {"final": "## Final Response", "apertura": "## Thinking"},
    "native": {"final": "</think>", "apertura": "<think>"},
}
FORMATO = "markdown"   # lo fija main() según --response_format


def _marcas():
    m = MARCAS[FORMATO]
    return m["final"], m["apertura"]


class DetenerEnRepeticion(StoppingCriteria):
    """Corta cuando la generación empieza a repetir el bloque de respuesta.

    Se decodifica cada `cada` pasos: decodificar ~1000 tokens es despreciable
    frente a un forward de un 9B, y así el chequeo es robusto a los límites de
    tokenización.
    """

    def __init__(self, tok, largo_prompt, cada=8):
        self.tok = tok
        self.largo_prompt = largo_prompt
        self.cada = cada
        self.pasos = 0
        self.cortado = False

    def __call__(self, input_ids, scores, **kw):
        self.pasos += 1
        if self.pasos % self.cada:
            return False
        final, apertura = _marcas()
        txt = self.tok.decode(input_ids[0][self.largo_prompt:], skip_special_tokens=True)
        if apertura in txt or txt.count(final) >= 2:
            self.cortado = True
            return True
        return False


def truncar_bucle(texto):
    """Deja solo hasta el final del PRIMER bloque de respuesta.

    Devuelve (texto_limpio, hubo_bucle). Si nunca apareció la marca final no
    hay nada que cortar: la generación se quedó a medio razonar y se devuelve
    tal cual.
    """
    final, apertura = _marcas()
    i = texto.find(final)
    if i < 0:
        return texto, False
    resto = texto[i + len(final):]
    cortes = [c for c in (resto.find(m) for m in (final, apertura)) if c >= 0]
    if not cortes:
        return texto, False
    return texto[: i + len(final) + min(cortes)].rstrip(), True
# [/corte-de-bucle] --------------------------------------------------------


# [presupuesto] ------------------------------------------------------------
# Control del largo del razonamiento sin reentrenar (budget forcing).
#
# CIERRE es la cadena que se INYECTA para cerrar el razonamiento cuando se
# agota el techo. No es la marca de busqueda de MARCAS[...]["final"], sino esa
# marca con su envoltorio de saltos de linea, tal como aparece en el target de
# entrenamiento:
#
#   markdown : ... {cot}\\n\\n## Final Response\\n\\n{resp}
#   native   : <think>\\n{cot}\\n</think>\\n\\n{resp}
CIERRE = {
    "markdown": "\\n\\n## Final Response\\n\\n",
    "native": "\\n</think>\\n\\n",
}


# El piso NO se implementa prohibiendo el cierre. Esa version se probo y
# degenera: el modelo concluye igual y despues rellena con repeticion y texto
# chino, sin mover una sola prediccion (129/131 identicas). Ver el docstring de
# generar_harness.py para los numeros. El piso se implementa reemplazando el
# cierre por ESPERA_DEFAULT, que le da al modelo algo que hacer con los tokens
# extra: revisar las alternativas que descarto.
ESPERA_DEFAULT = "\\n\\nEspera, antes de concluir voy a revisar las otras alternativas."
# [/presupuesto] -----------------------------------------------------------'''

# ---------------------------------------------------------------- bloque 2
ANCLA_FLAG = 'ap.add_argument("--shard", default="0/1",'
NUEVO_FLAG = '''ap.add_argument("--sin_corte_bucle", action="store_true",
                help="[corte-de-bucle] se comporta como el harness compartido: "
                     "no corta la repeticion del bloque de respuesta. Sirve para "
                     "medir el antes/despues con el mismo binario.")
ap.add_argument("--response_format", choices=["markdown", "native"], default="markdown",
                help="[corte-de-bucle] formato con que se entreno el modelo. "
                     "markdown = ## Thinking / ## Final Response dentro del "
                     "content; native = razonamiento dentro del canal <think> de "
                     "Qwen, frontera = </think>. DEBE coincidir con el "
                     "--response_format del entrenamiento, o el parser y el "
                     "corte de bucle buscan marcas que no existen.")
ap.add_argument("--think_budget", type=int, default=0,
                help="[presupuesto] TECHO del razonamiento, en tokens. 0 = sin "
                     "techo (comportamiento normal). Con N>0 genera en dos "
                     "fases: N tokens de razonamiento y, si no se cerro solo, "
                     "se inyecta el cierre y se deja que responda. Da un think "
                     "corto CON respuesta bien formada, a diferencia de bajar "
                     "--max_new, que corta a media frase.")
ap.add_argument("--think_min", type=int, default=0,
                help="[presupuesto] PISO del razonamiento, en tokens. 0 = sin "
                     "piso. Si el modelo cierra antes de N, se le borra el "
                     "'</think>' y se le inyecta --espera_texto para que siga "
                     "razonando (mecanismo de s1). Solo con --response_format "
                     "native, donde '</think>' es un token unico.")
ap.add_argument("--espera_max", type=int, default=4,
                help="[presupuesto] cuantas veces como maximo se reemplaza el "
                     "cierre por --espera_texto antes de rendirse. Sin tope el "
                     "modelo puede quedarse dando vueltas.")
ap.add_argument("--espera_texto", default=ESPERA_DEFAULT,
                help="[presupuesto] lo que se inyecta en lugar del cierre. "
                     "Tiene que darle al modelo algo concreto que hacer con "
                     "los tokens extra, o degenera igual que con el "
                     "LogitsProcessor.")
ap.add_argument("--respuesta_max", type=int, default=256,
                help="[presupuesto] tokens para la fase 2 (la respuesta final "
                     "despues del cierre inyectado). Solo aplica con "
                     "--think_budget.")
ap.add_argument("--shard", default="0/1",'''

# ---------------------------------------------------------------- bloque 3
ANCLA_GEN = '''    inp = tok(p, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        g = model.generate(**inp, max_new_tokens=args.max_new, do_sample=False,
                            eos_token_id=eos_ids, pad_token_id=tok.pad_token_id)
    gen_ids = g[0][inp["input_ids"].shape[1]:]
    finished = bool(len(gen_ids) and gen_ids[-1].item() in eos_ids)
    gtxt = tok.decode(gen_ids, skip_special_tokens=True)'''

NUEVO_GEN = '''    inp = tok(p, return_tensors="pt", add_special_tokens=False).to(model.device)
    largo_prompt = inp["input_ids"].shape[1]
    # [corte-de-bucle] criterio de parada ante la primera repeticion
    crit = None
    kw_gen = {}
    if not args.sin_corte_bucle:
        crit = DetenerEnRepeticion(tok, largo_prompt)
        kw_gen["stopping_criteria"] = StoppingCriteriaList([crit])
    # [presupuesto] techo: la fase 1 se corta en --think_budget tokens
    n_fase1 = args.think_budget or args.max_new
    with torch.no_grad():
        g = model.generate(**inp, max_new_tokens=n_fase1, do_sample=False,
                            eos_token_id=eos_ids, pad_token_id=tok.pad_token_id,
                            **kw_gen)
    gen_ids = g[0][largo_prompt:]
    marca_final, _ = _marcas()

    # [presupuesto] PISO por reemplazo del cierre (mecanismo de s1). Mientras el
    # modelo cierre el razonamiento antes de --think_min, se corta EXACTAMENTE
    # en el token '</think>', se pega --espera_texto en su lugar y se sigue
    # generando desde ahi. El modelo continua porque tiene algo que revisar, no
    # porque se le prohiba callarse -- que es lo que hacia la version anterior
    # y degeneraba en repeticion y texto chino sin mover una sola prediccion.
    esperas = 0
    while args.think_min and esperas < args.espera_max:
        pos = (gen_ids == ID_CIERRE).nonzero()
        if not len(pos):
            break                              # nunca cerro: se agoto max_new
        n_think = int(pos[0].item())           # tokens generados antes del cierre
        if n_think >= args.think_min:
            break                              # el piso ya se cumple
        corte = torch.cat([
            g[0][:largo_prompt + n_think],
            torch.tensor(IDS_ESPERA, device=g.device, dtype=g.dtype),
        ]).unsqueeze(0)
        restante = args.max_new - (corte.shape[1] - largo_prompt)
        if restante <= 0:
            break                              # no queda presupuesto de max_new
        kw_e = {}
        if not args.sin_corte_bucle:
            crit = DetenerEnRepeticion(tok, largo_prompt)
            kw_e["stopping_criteria"] = StoppingCriteriaList([crit])
        with torch.no_grad():
            g = model.generate(input_ids=corte,
                                attention_mask=torch.ones_like(corte),
                                max_new_tokens=restante, do_sample=False,
                                eos_token_id=eos_ids, pad_token_id=tok.pad_token_id,
                                **kw_e)
        gen_ids = g[0][largo_prompt:]
        esperas += 1

    # [presupuesto] si se agoto el techo sin cerrar el razonamiento, se inyecta
    # el cierre y se deja responder. Asi el think queda corto PERO la respuesta
    # bien formada; bajar --max_new a secas cortaria a media frase y la
    # elicitacion leeria una conclusion que el modelo nunca declaro.
    cierre_forzado = False
    crit2 = None
    if (args.think_budget
            and marca_final not in tok.decode(gen_ids, skip_special_tokens=True)
            and not (len(gen_ids) and gen_ids[-1].item() in eos_ids)):
        seq_ids = torch.cat(
            [g[0], torch.tensor(IDS_CIERRE, device=g.device, dtype=g.dtype)]
        ).unsqueeze(0)
        kw2 = {}
        if not args.sin_corte_bucle:
            crit2 = DetenerEnRepeticion(tok, largo_prompt)
            kw2["stopping_criteria"] = StoppingCriteriaList([crit2])
        with torch.no_grad():
            g = model.generate(input_ids=seq_ids,
                                attention_mask=torch.ones_like(seq_ids),
                                max_new_tokens=args.respuesta_max, do_sample=False,
                                eos_token_id=eos_ids, pad_token_id=tok.pad_token_id,
                                **kw2)
        gen_ids = g[0][largo_prompt:]
        cierre_forzado = True

    finished = bool(len(gen_ids) and gen_ids[-1].item() in eos_ids)
    gtxt = tok.decode(gen_ids, skip_special_tokens=True)
    # [corte-de-bucle] el texto guardado queda sin la repeticion
    hubo_bucle = False
    if not args.sin_corte_bucle:
        gtxt, hubo_bucle = truncar_bucle(gtxt)
        hubo_bucle = (hubo_bucle or bool(crit and crit.cortado)
                      or bool(crit2 and crit2.cortado))
    # [presupuesto] tokens de razonamiento efectivos, para verificar el techo /
    # el piso sobre el resultado y no sobre la intencion.
    _pre = gtxt.split(marca_final, 1)[0] if marca_final in gtxt else gtxt
    think_tokens = len(tok(_pre, add_special_tokens=False).input_ids)
    stop_reason = ("presupuesto" if cierre_forzado else
                   "eos" if finished else
                   "bucle" if hubo_bucle else
                   "max_new")'''

# ---------------------------------------------------------------- bloque 3b
ANCLA_IDS = '''LID = build_letter_ids(tok, args.elicit_suffix)
print(">>> letter ids:", {k: v for k, v in LID.items()}, flush=True)'''

NUEVO_IDS = '''LID = build_letter_ids(tok, args.elicit_suffix)
print(">>> letter ids:", {k: v for k, v in LID.items()}, flush=True)

# [presupuesto] ids del cierre del razonamiento: para inyectarlo (techo) o para
# prohibirlo (piso). Se resuelven una sola vez, con el tokenizer ya cargado.
IDS_CIERRE = tok(CIERRE[FORMATO], add_special_tokens=False).input_ids
ID_CIERRE = None
IDS_ESPERA = []
if args.think_min:
    _c = tok("</think>", add_special_tokens=False).input_ids
    if len(_c) != 1:
        raise SystemExit(f"✗ '</think>' no es un token unico en este tokenizer "
                         f"({_c}); no se puede cortar el cierre limpio.")
    ID_CIERRE = _c[0]
    IDS_ESPERA = tok(args.espera_texto, add_special_tokens=False).input_ids
    print(f">>> [presupuesto] piso={args.think_min} tok  cierre={ID_CIERRE}  "
          f"espera_max={args.espera_max}  espera={args.espera_texto!r} "
          f"({len(IDS_ESPERA)} tok)", flush=True)
if args.think_budget:
    print(f">>> [presupuesto] techo={args.think_budget} tok  "
          f"cierre={CIERRE[FORMATO]!r} -> {IDS_CIERRE}  "
          f"respuesta_max={args.respuesta_max}", flush=True)'''

# ---------------------------------------------------------------- bloque 4
ANCLA_PARSER = '''def parse_text_letter(gtxt, options):
    seg = gtxt.split("## Final Response", 1)[1] if "## Final Response" in gtxt else gtxt'''
NUEVO_PARSER = '''def parse_text_letter(gtxt, options):
    # [corte-de-bucle] si el modelo nunca declaro su respuesta final, la
    # generacion es IMPARSEABLE. Antes se caia a `seg = gtxt` y el patron
    # r"\\b([a-e])\\)" enganchaba con la enumeracion de alternativas del
    # razonamiento ("Veamos las opciones: a) ..."), devolviendo `a` sin relacion
    # con la conclusion. Medido en top25: acuerdo 1.000 en las respuestas que si
    # llegaron al bloque final, 0.357 en las que no.
    final, _ = _marcas()
    if final not in gtxt:
        return None
    seg = gtxt.split(final, 1)[1]'''

# ---------------------------------------------------------------- bloque 5
ANCLA_SALIDA = '        "finished": finished,'
NUEVO_SALIDA = '''        "finished": finished,
        "stop_reason": stop_reason,   # eos | bucle | max_new | presupuesto
        "think_tokens": think_tokens, # [presupuesto] tokens de razonamiento
        "cierre_forzado": cierre_forzado,  # [presupuesto] se inyecto el cierre
        "esperas": esperas,           # [presupuesto] reemplazos por --espera_texto'''

# ---------------------------------------------------------------- bloque 6
ANCLA_FORMATO = """args = ap.parse_args()

# --- sharding del dataset (data-parallel: 1 modelo completo por GPU) ---"""
NUEVO_FORMATO = """args = ap.parse_args()

# [corte-de-bucle] las marcas del parser y del corte de bucle dependen del
# formato con que se entreno el modelo. Se fija una sola vez, aqui.
FORMATO = args.response_format
print(f"[formato] response_format={FORMATO}  marca final={MARCAS[FORMATO]['final']!r}")

# [presupuesto] se valida ACA, antes de cargar 9B de pesos en la GPU.
if args.think_budget and args.think_budget > args.max_new:
    raise SystemExit(f"✗ --think_budget {args.think_budget} > --max_new "
                     f"{args.max_new}: el techo nunca se alcanzaria.")
if args.think_min and FORMATO != "native":
    raise SystemExit("✗ --think_min solo funciona con --response_format native.\\n"
                     "  En markdown la frontera es '## Final Response', una cadena "
                     "multi-token; suprimir su primer token reventaria cualquier "
                     "'##' del texto y el piso no seria exacto.")
if args.think_min and args.think_budget and args.think_min >= args.think_budget:
    raise SystemExit(f"✗ --think_min {args.think_min} >= --think_budget "
                     f"{args.think_budget}: el piso no cabe bajo el techo.")

# --- sharding del dataset (data-parallel: 1 modelo completo por GPU) ---"""

PARCHES = [
    ("imports y utilidades", ANCLA_IMPORTS, NUEVO_IMPORTS),
    ("flags --sin_corte_bucle / --think_*", ANCLA_FLAG, NUEVO_FLAG),
    ("fijar FORMATO + validar presupuesto", ANCLA_FORMATO, NUEVO_FORMATO),
    ("ids del cierre del razonamiento", ANCLA_IDS, NUEVO_IDS),
    ("generacion: parada, truncado y presupuesto", ANCLA_GEN, NUEVO_GEN),
    ("parser de texto", ANCLA_PARSER, NUEVO_PARSER),
    ("campos stop_reason / think_tokens", ANCLA_SALIDA, NUEVO_SALIDA),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--origen", default=ORIGEN_DEFAULT)
    ap.add_argument("--destino", default=str(DESTINO))
    ap.add_argument("--generar", action="store_true")
    args = ap.parse_args()

    if not os.path.isfile(args.origen):
        raise SystemExit(f"✗ no existe el harness de origen: {args.origen}")

    original = open(args.origen).read()

    if "[corte-de-bucle]" in original:
        raise SystemExit(f"✗ el harness COMPARTIDO ({args.origen}) está parcheado.\n"
                         "  Este proyecto no debe modificarlo. Revertilo primero.")

    faltan = [nombre for nombre, ancla, _ in PARCHES if original.count(ancla) != 1]
    if faltan:
        raise SystemExit("✗ anclajes ausentes o ambiguos, el harness compartido cambió: "
                         + ", ".join(faltan) + "\n  aborto sin escribir nada.")

    nuevo = CABECERA + original
    for _, ancla, reemplazo in PARCHES:
        nuevo = nuevo.replace(ancla, reemplazo, 1)

    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tmp:
        tmp.write(nuevo)
        ruta_tmp = tmp.name
    try:
        py_compile.compile(ruta_tmp, doraise=True, cfile=ruta_tmp + "c")
    except py_compile.PyCompileError as e:
        os.unlink(ruta_tmp)
        raise SystemExit(f"✗ el resultado no compila, no se escribe nada:\n{e}")
    finally:
        for f in (ruta_tmp, ruta_tmp + "c"):
            if os.path.exists(f):
                os.unlink(f)

    previo = open(args.destino).read() if os.path.isfile(args.destino) else ""
    if previo == nuevo:
        print(f"✓ {args.destino} ya está al día, no se reescribe (idempotente)")
        return

    diff = list(difflib.unified_diff(original.splitlines(True), nuevo.splitlines(True),
                                     fromfile="harness compartido", tofile="harness local",
                                     n=1))
    nuevas = sum(1 for l in diff if l.startswith("+") and not l.startswith("+++"))
    print(f"--- {len(PARCHES)} bloques, {nuevas} líneas nuevas")
    print(f"    origen  : {args.origen}   (NO se modifica)")
    print(f"    destino : {args.destino}")

    if not args.generar:
        print("\n(DRY-RUN: nada se escribió. Agrega --generar)")
        return

    with open(args.destino, "w") as fh:
        fh.write(nuevo)
    print(f"\n✓ generado {args.destino}")


if __name__ == "__main__":
    main()
