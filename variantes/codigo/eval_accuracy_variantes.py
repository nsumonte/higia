# ==========================================================================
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
import json, os, re, torch, argparse
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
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
#   markdown : ... {cot}\n\n## Final Response\n\n{resp}
#   native   : <think>\n{cot}\n</think>\n\n{resp}
CIERRE = {
    "markdown": "\n\n## Final Response\n\n",
    "native": "\n</think>\n\n",
}


# El piso NO se implementa prohibiendo el cierre. Esa version se probo y
# degenera: el modelo concluye igual y despues rellena con repeticion y texto
# chino, sin mover una sola prediccion (129/131 identicas). Ver el docstring de
# generar_harness.py para los numeros. El piso se implementa reemplazando el
# cierre por ESPERA_DEFAULT, que le da al modelo algo que hacer con los tokens
# extra: revisar las alternativas que descarto.
ESPERA_DEFAULT = "\n\nEspera, antes de concluir voy a revisar las otras alternativas."
# [/presupuesto] -----------------------------------------------------------

ap = argparse.ArgumentParser()
ap.add_argument("--repo", required=True)
ap.add_argument("--questions", required=True)          # el _v3_formatted.json que corresponda
ap.add_argument("--n", type=int, default=0)
ap.add_argument("--max_new", type=int, default=1024)
ap.add_argument("--out", default="eval_out.jsonl")
ap.add_argument("--strip_think", action="store_true")  # SOLO 70B LatamGPT, NO para los v3
ap.add_argument("--elicit_suffix", default="\n\nRespuesta: (")
ap.add_argument("--decide", choices=["elicit", "text", "prefer_text"], default="elicit",
                help="qué señal usar como pred final (elicit = tu pipeline robusto)")
ap.add_argument("--sin_corte_bucle", action="store_true",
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
ap.add_argument("--shard", default="0/1",
                help="i/N: este proceso evalúa solo el trozo i de N (data-parallel). "
                     "Ej: --shard 3/8 procesa la porción 3 de 8.")
args = ap.parse_args()

# [corte-de-bucle] las marcas del parser y del corte de bucle dependen del
# formato con que se entreno el modelo. Se fija una sola vez, aqui.
FORMATO = args.response_format
print(f"[formato] response_format={FORMATO}  marca final={MARCAS[FORMATO]['final']!r}")

# [presupuesto] se valida ACA, antes de cargar 9B de pesos en la GPU.
if args.think_budget and args.think_budget > args.max_new:
    raise SystemExit(f"✗ --think_budget {args.think_budget} > --max_new "
                     f"{args.max_new}: el techo nunca se alcanzaria.")
if args.think_min and FORMATO != "native":
    raise SystemExit("✗ --think_min solo funciona con --response_format native.\n"
                     "  En markdown la frontera es '## Final Response', una cadena "
                     "multi-token; suprimir su primer token reventaria cualquier "
                     "'##' del texto y el piso no seria exacto.")
if args.think_min and args.think_budget and args.think_min >= args.think_budget:
    raise SystemExit(f"✗ --think_min {args.think_min} >= --think_budget "
                     f"{args.think_budget}: el piso no cabe bajo el techo.")

# --- sharding del dataset (data-parallel: 1 modelo completo por GPU) ---
shard_i, shard_n = (int(x) for x in args.shard.split("/"))
assert 0 <= shard_i < shard_n, f"--shard i/N inválido: {args.shard}"

tok = AutoTokenizer.from_pretrained(args.repo, token=os.environ.get("HF_TOKEN"))
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token

# Con CUDA_VISIBLE_DEVICES=N este proceso ve UNA sola GPU (cuda:0) y carga el
# modelo COMPLETO ahí (un 7-9B cabe en una A100-80GB). NO usamos device_map=auto
# porque eso repartiría 1 modelo entre GPUs; aquí queremos 1 modelo entero por GPU.
dev = "cuda:0" if torch.cuda.is_available() else "cpu"
print(f">>> cargando modelo completo en {dev} (shard {shard_i}/{shard_n})...", flush=True)
model = AutoModelForCausalLM.from_pretrained(
    args.repo, dtype=torch.bfloat16,
    token=os.environ.get("HF_TOKEN")).to(dev)
model.eval()

# ---- token(es) de parada: eos nativo + <|im_end|> si existe ----
eos_ids = set()
if tok.eos_token_id is not None:
    eos_ids.add(tok.eos_token_id)
_im = tok.convert_tokens_to_ids("<|im_end|>")
if _im is not None and _im != tok.unk_token_id:
    eos_ids.add(_im)
eos_ids = sorted(eos_ids)
print(">>> eos_ids:", eos_ids, flush=True)


# ---- ids de letra ROBUSTOS: el token real tras el sufijo de elicitación ----
def build_letter_ids(tok, context):
    ctx = tok.encode(context, add_special_tokens=False)
    out = {}
    for l in "abcde":
        ids = set()
        # (1) el token que de verdad sigue al contexto "...Respuesta: ("
        for cand in (l, l.upper()):
            full = tok.encode(context + cand, add_special_tokens=False)
            if len(full) > len(ctx) and full[:len(ctx)] == ctx:
                ids.add(full[len(ctx)])
        # (2) fallbacks (por si el tokenizer fusiona distinto)
        for f in (l, l.upper(), " " + l, " " + l.upper()):
            e = tok.encode(f, add_special_tokens=False)
            if e:
                ids.add(e[0])
        out[l] = sorted(ids)
    return out

LID = build_letter_ids(tok, args.elicit_suffix)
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
          f"respuesta_max={args.respuesta_max}", flush=True)


# ---- parser de texto (segunda señal): letra desde ## Final Response ----
def parse_text_letter(gtxt, options):
    # [corte-de-bucle] si el modelo nunca declaro su respuesta final, la
    # generacion es IMPARSEABLE. Antes se caia a `seg = gtxt` y el patron
    # r"\b([a-e])\)" enganchaba con la enumeracion de alternativas del
    # razonamiento ("Veamos las opciones: a) ..."), devolviendo `a` sin relacion
    # con la conclusion. Medido en top25: acuerdo 1.000 en las respuestas que si
    # llegaron al bloque final, 0.357 en las que no.
    final, _ = _marcas()
    if final not in gtxt:
        return None
    seg = gtxt.split(final, 1)[1]
    low = seg.lower()
    for pat in [
        r'\(([a-e])\)',                                   # (c)
        r'respuesta\s*(?:final|correcta)?\s*:\s*\(?([a-e])\b',  # Respuesta: c
        r'\b([a-e])\)',                                   # c)
        r'alternativa\s*:?\s*\(?([a-e])\b',
        r'opci[oó]n\s*:?\s*\(?([a-e])\b',
        r'letra\s*:?\s*\(?([a-e])\b',
    ]:
        m = re.search(pat, low)
        if m:
            return m.group(1)
    # match del texto de la alternativa contra las opciones: preferir la MÁS LARGA
    # que aparezca (evita que "Amoxicilina" gane sobre "Amoxicilina más ácido...").
    best = None
    for l, txt in (options or {}).items():
        if txt and txt.strip().lower() in low:
            if best is None or len(txt) > len(options[best]):
                best = l
    return best


Q = json.load(open(args.questions))
if args.n:
    Q = Q[:args.n]
# quedarse solo con la porción de este proceso (round-robin -> trozos balanceados)
if shard_n > 1:
    Q = [q for idx, q in enumerate(Q) if idx % shard_n == shard_i]
print(f">>> este shard procesa {len(Q)} preguntas", flush=True)

os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
fout = open(args.out, "w", encoding="utf-8")

ok_elic = ok_text = agree = n = 0
for k, q in enumerate(Q):
    p = q["prompt"]
    if args.strip_think:
        p = p.rsplit("## Thinking", 1)[0]

    inp = tok(p, return_tensors="pt", add_special_tokens=False).to(model.device)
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
                   "max_new")

    # --- elicitación ---
    seq = p + gtxt + args.elicit_suffix
    i2 = tok(seq, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        pr = F.softmax(model(**i2).logits[0, -1].float(), dim=-1)
    sc = {l: float(pr[LID[l]].sum()) for l in LID}
    total = sum(sc.values()) or 1.0
    conf = {l: sc[l] / total for l in sc}           # confianza normalizada sobre a-e
    pred_elic = max(sc, key=sc.get)

    # --- parser de texto ---
    pred_text = parse_text_letter(gtxt, q.get("options"))

    # --- decisión final ---
    if args.decide == "text":
        pred = pred_text or pred_elic
    elif args.decide == "prefer_text":
        pred = pred_text if pred_text else pred_elic
    else:  # elicit (por defecto, tu método robusto)
        pred = pred_elic

    corr = str(q["correct_letter"]).lower()
    n += 1
    ok_elic += (pred_elic == corr)
    if pred_text is not None:
        ok_text += (pred_text == corr)
        agree += (pred_text == pred_elic)

    fout.write(json.dumps({
        "qid": q["question_id"],
        "correct": corr,
        "pred": pred,
        "pred_elicit": pred_elic,
        "pred_text": pred_text,
        "ok": (pred == corr),
        "agree_elic_text": (pred_text == pred_elic) if pred_text else None,
        "finished": finished,
        "stop_reason": stop_reason,   # eos | bucle | max_new | presupuesto
        "think_tokens": think_tokens, # [presupuesto] tokens de razonamiento
        "cierre_forzado": cierre_forzado,  # [presupuesto] se inyecto el cierre
        "esperas": esperas,           # [presupuesto] reemplazos por --espera_texto
        "confidence": round(conf[pred_elic], 4),
        "scores": {l: round(sc[l], 5) for l in sc},
        "response": gtxt,            # <-- respuesta completa del modelo, guardada
    }, ensure_ascii=False) + "\n")

    if k % 20 == 0:
        print(f"  {k+1}/{len(Q)} | acc_elicit={ok_elic/n:.3f} | "
              f"fin={'Y' if finished else 'N'}", flush=True)

fout.close()
print(f"\n=== {args.repo} · shard {shard_i}/{shard_n} ===")
print(f"accuracy (elicit) [shard] = {ok_elic}/{n} = {ok_elic/n if n else 0:.4f}")
if ok_text or agree:
    print(f"accuracy (texto)  [shard] = {ok_text}/{n} = {ok_text/n if n else 0:.4f}")
    print(f"acuerdo elic/text [shard] = {agree}/{n} = {agree/n if n else 0:.4f}")
print(f"-> {args.out}", flush=True)