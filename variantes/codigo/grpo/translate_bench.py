#!/usr/bin/env python3
"""
translate_bench.py — traduce benchmarks MCQ ingleses al español y los deja en
el formato del arnés, sin tocar nada de lo que ya existe.
==============================================================================
POR QUE ESTO EXISTE
El proyecto se quedo sin vara limpia de generalizacion en MCQ: el 76.8 % de
CareQA esta literalmente dentro de HEAD-QA, que es fuente del corpus SFT (ver
BITACORA §GRPO-1.1). No hay ningun examen medico latinoamericano de tamaño util
publicado; se busco y no existe. Asi que se traduce.

QUE SE TRADUCE, Y POR QUE ESOS
------------------------------
Los tres pasaron la comprobacion cruzada contra HEAD-QA-en (`EleutherAI/headqa`
trae en/es paralelos, lo que permite comparar LITERALMENTE un examen ingles
contra la fuente española que esta en el corpus, en vez de suponer que no se
solapan):

    medqa       1 273 · 5 opciones · viñeta clinica USMLE     · 0 solapes
    medbullets    308 · 5 opciones · USMLE dificil, 2024      · 0 solapes
    medxpertqa  2 450 · 10 opciones · nivel experto, 2025     · 0 solapes

`medqa` es el sustituto principal: 1 273 contra las 1 229 de EUNACOM y 5
opciones contra 5, o sea que el arnes de elicitacion lo lee sin cambiar nada.

ADVERTENCIA QUE VA PEGADA A ESTOS NUMEROS: MedQA es uno de los benchmarks
medicos mas usados del mundo y casi con certeza esta en el preentrenamiento de
Qwen3.5. Eso es contaminacion A NIVEL DE MODELO: no se puede medir ni quitar, y
traducir al español no la elimina. Es "limpio respecto a NUESTRO corpus", no
"limpio". `medbullets` (2024) y `medxpertqa` (2025) se añaden precisamente
porque son posteriores y se diseñaron como sucesores dificiles de MedQA.

LA VALIDACION JUZGA LA TRADUCCION, NO LA MEDICINA
--------------------------------------------------
La tentacion es validar como se validan las variantes del pool: que un panel
responda la version española y aceptar si acierta el gold. **Para esto esta
mal.** MedXpertQA esta diseñado para que los modelos fallen; exigir que el
panel acierte rechazaria las traducciones BUENAS por ser preguntas dificiles, y
el sesgo no seria aleatorio: se quedaria justo con lo facil, que es lo contrario
de para lo que se trae un benchmark dificil.

Asi que se valida la FIDELIDAD, en dos capas:

  1. Deterministas y gratis (pillan casi toda la rotura real):
     · las claves de las opciones se conservan exactamente
     · ningun campo vacio
     · TODOS los numeros del original aparecen en la traduccion. Las viñetas
       clinicas van llenas de edades, tensiones y valores de laboratorio, y una
       traduccion que se come "3.5 mg/dL" esta rota aunque suene perfecta.
     · el resultado esta de verdad en español (mismo detector local que la
       recompensa, validado contra las trazas reales del proyecto)
     · la razon de longitud no se dispara
  2. Consenso de fidelidad: el panel ve original y traduccion y juzga si
     preserva el significado clinico y las opciones. >= 2/3.

Uso:
  # smoke: 30 items, mide aceptacion por capa y proyecta coste
  python3 grpo/translate_bench.py --dataset medqa --n 30 --smoke

  # completo
  python3 grpo/translate_bench.py --dataset medqa
  python3 grpo/translate_bench.py --dataset medbullets
  python3 grpo/translate_bench.py --dataset medxpertqa

  # solo el reporte de un fichero ya hecho
  python3 grpo/translate_bench.py --dataset medqa --solo_reporte
"""
import argparse
import ast
import collections
import concurrent.futures as cf
import json
import os
import re
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(AQUI)
sys.path.insert(0, AQUI)
from build_grpo_pool import (OpenRouter, extraer_json, norm, rid, rng_item,   # noqa
                             PANEL_DEFECTO, GENERADOR_DEFECTO)
from rewards_grpo import fraccion_ingles                                      # noqa

# Traductor y panel de fidelidad elegidos por COSTE POR ITEM MEDIDO sobre 10
# items reales de MedQA (2026-09-09), no por precio de lista por token — que
# engaña: `qwen3.7-flash` cuesta $0.030/M (de los mas baratos) y sale a $0.39
# por 1000 items, 8x mas que nova-micro, porque razona de mas y quema salida.
#
#   amazon/nova-micro-v1                 10/10   $0.05/1k    1.3 s/item
#   mistralai/mistral-small-24b-...      10/10   $0.05/1k   14.6 s/item
#   qwen/qwen-2.5-72b-instruct           10/10   $0.07/1k   10.6 s/item
#   inclusionai/ling-3.0-flash            8/10   $0.07/1k    3.2 s/item
#   openai/gpt-oss-20b                    6/10   $0.22/1k   35.0 s/item
#   qwen/qwen3.7-flash                    4/10   $0.39/1k   29.4 s/item
TRADUCTOR_DEFECTO = "amazon/nova-micro-v1"
# Juzgar FIEL/INFIEL es comparar dos textos, no medicina: el panel de fidelidad
# no necesita los modelos caros del panel del pool. El traductor NO puede estar
# dentro (se valida y aborta): juzgaria su propia traduccion.
PANEL_FIDELIDAD = ["mistralai/mistral-small-24b-instruct-2501",
                   "inclusionai/ling-3.0-flash",
                   "google/gemini-2.5-flash"]

# ---------------------------------------------------------------- registro
# Un adaptador por dataset. Devuelve (stem_en, {letra: texto_en}, letra_correcta).
def _medqa(r):
    opts = {o["key"].lower(): o["value"] for o in r["options"]}
    return r["question"].strip(), opts, r["answer_idx"].lower()


def _medbullets(r):
    o = r["options"]
    if isinstance(o, str):
        o = ast.literal_eval(o)
    return (r["question"].strip(),
            {k.lower(): v for k, v in o.items()},
            str(r["answer"]).strip().lower())


def _medxpert(r):
    q = r["question"]
    # el enunciado trae las opciones pegadas: "... Answer Choices: (A) ... (B) ..."
    q = re.split(r"\bAnswer Choices?\s*:", q)[0].strip()
    return (q, {k.lower(): v for k, v in r["options"].items()},
            str(r["label"]).strip().lower())


def _ultramedical(r):
    """UltraMedical trae la pregunta y las opciones pegadas en un solo string
    dentro de conversations[0]["value"]:

        {enunciado}\n\nA. ...\nB. ...\nC. ...\nD. ...

    Se parte por la primera marca de opcion. Si no parsea, se descarta: un
    enunciado que se lleve dentro media lista de opciones envenenaria el
    prompt.
    """
    q = r["conversations"][0]["value"]
    ans = str(r.get("answer", "")).strip().lower()
    m = re.search(r"\n\s*A[\.\)]\s", q)
    if not m:
        return None
    stem = q[:m.start()].strip()
    opts = {}
    for mm in re.finditer(r"^\s*([A-J])[\.\)]\s*(.+?)(?=\n\s*[A-J][\.\)]|\Z)",
                          q[m.start():], re.S | re.M):
        opts[mm.group(1).lower()] = " ".join(mm.group(2).split())
    if len(opts) < 3 or ans not in opts or len(stem) < 25:
        return None
    return stem, opts, ans


REGISTRO = {
    "medqa": {"hf": ("bigbio/med_qa", "med_qa_en_source", "test"),
              "adapt": _medqa, "salida": "medqa_es", "letras": "abcde"},
    "medbullets": {"hf": ("mkieffer/Medbullets", None, "op5_test"),
                   "adapt": _medbullets, "salida": "medbullets_es",
                   "letras": "abcde"},
    # MedXpertQA Text trae 10 opciones (A-J). Se RECORTA a 5 (la correcta +
    # 4 distractores, semilla por indice) para que encaje en el arnes de
    # elicitacion tal cual, sin tocar `build_letter_ids`.
    # El coste de esa decision, dicho entero: los numeros dejan de ser
    # comparables con los publicados de MedXpertQA, y el azar sube de 1/10 a
    # 1/5. Sigue siendo un benchmark valido para comparar NUESTROS modelos
    # entre si, que es para lo que se trae; no para citar contra la literatura.
    "medxpertqa": {"hf": ("TsinghuaC3I/MedXpertQA", "Text", "test"),
                   "adapt": _medxpert, "salida": "medxpertqa_es",
                   "letras": "abcde", "recorta_a": 5},

    # --- fuentes para el POOL de RL, no para el arnes -------------------
    # Salen de UltraMedical. Se eligieron estas dos porque son MCQ
    # verificables y estilisticamente DISTINTAS de lo que ya tenemos: el pool
    # actual es 100 % estilo examen y TextBookQA es de libro de texto.
    # Se deja fuera PubMedQA a proposito: nuestro `incorpus` (arnes) y
    # `mcq_v6_limpio` salen de abstracts PubMed, UltraMedical no publica DOI
    # ni PMID, y el solape a nivel de articulo NO es verificable con lo que
    # hay. Aceptarlo sin medirlo seria repetir el error de CareQA.
    "um_textbook": {"hf": ("TsinghuaC3I/UltraMedical", None, "train"),
                    "adapt": _ultramedical, "salida": "um_textbook_es",
                    "letras": "abcde", "modo": "pool",
                    "prefijo_id": "TextBookQA"},
    "um_evol": {"hf": ("TsinghuaC3I/UltraMedical", None, "train"),
                "adapt": _ultramedical, "salida": "um_evol_es",
                "letras": "abcde", "modo": "pool",
                "prefijo_id": "MedQA-Evol"},
}

P_TRADUCE = """Traduce al español de registro clínico esta pregunta de examen médico.

Reglas estrictas:
- Traduce el enunciado y TODAS las opciones. No añadas, quites ni reordenes opciones.
- Conserva las claves de las opciones EXACTAMENTE como están.
- Conserva TODOS los números, unidades y valores de laboratorio tal cual
  (edades, mm Hg, mg/dL, %, dosis). No conviertas unidades ni redondees.
- Mantén los nombres de fármacos y términos técnicos en su forma española
  habitual; si no existe, deja el término original.
- No resuelvas la pregunta ni añadas explicaciones.

Enunciado:
{stem}

Opciones:
{opts}

Devuelve SOLO un objeto JSON:
{{"stem": "...", "options": {{{ejemplo}}}}}"""

P_FIDELIDAD = """Compara esta pregunta de examen médico con su traducción al español.

ORIGINAL (inglés):
{stem_en}
{opts_en}

TRADUCCIÓN (español):
{stem_es}
{opts_es}

¿La traducción preserva el significado clínico del enunciado y de todas las
opciones, sin cambiar datos numéricos ni añadir u omitir información?

Responde ÚNICAMENTE con una palabra: FIEL o INFIEL."""


# ---------------------------------------------------------------- validacion
RE_NUM = re.compile(r"\d+(?:[.,]\d+)?")


def numeros(t):
    """Multiset de numeros normalizados (la coma decimal española cuenta como
    punto: 3.5 y 3,5 son el mismo valor)."""
    out = collections.Counter()
    for m in RE_NUM.findall(str(t)):
        v = m.replace(",", ".")
        try:
            out[float(v)] += 1
        except ValueError:
            pass
    return out


def valida_local(stem_en, opts_en, stem_es, opts_es):
    """Capa 1: determinista y gratis. Devuelve (ok, motivo)."""
    if set(opts_es) != set(opts_en):
        return False, "claves de opciones alteradas"
    if not stem_es.strip() or any(not str(v).strip() for v in opts_es.values()):
        return False, "campo vacio"
    # los numeros del original tienen que estar TODOS en la traduccion
    n_en = numeros(stem_en) + sum((numeros(v) for v in opts_en.values()),
                                  collections.Counter())
    n_es = numeros(stem_es) + sum((numeros(v) for v in opts_es.values()),
                                  collections.Counter())
    faltan = n_en - n_es
    if faltan:
        return False, f"numeros perdidos: {sorted(faltan)[:4]}"
    # ¿esta de verdad en español?
    fr_en, marcas = fraccion_ingles(stem_es + " " + " ".join(map(str, opts_es.values())))
    if marcas >= 8 and fr_en >= 0.5:
        return False, f"sigue en ingles (frac_en={fr_en:.2f})"
    r = len(stem_es) / max(1, len(stem_en))
    if not 0.6 <= r <= 2.0:
        return False, f"razon de longitud {r:.2f}"
    # una opcion identica al original en TODAS las opciones = no tradujo
    iguales = sum(1 for k in opts_en if norm(opts_en[k]) == norm(opts_es[k]))
    if iguales == len(opts_en) and len(opts_en) > 2:
        return False, "no tradujo ninguna opcion"
    return True, ""


def bloque(opts):
    return "\n".join(f"{k}) {opts[k]}" for k in sorted(opts))


def recorta(opts, gold, n, idx, semilla):
    """Deja la correcta + (n-1) distractores, con semilla derivada del INDICE.

    Se recorta ANTES de traducir: traducir 10 opciones para tirar 5 seria pagar
    el doble por nada. Las claves se reasignan a las primeras n letras y la
    correcta se recoloca; el rebarajado posterior de `escribe` vuelve a mover
    la clave, asi que la posicion no hereda el sesgo del original.
    """
    if len(opts) <= n:
        return opts, gold
    otras = [k for k in sorted(opts) if k != gold]
    r = rng_item(idx, semilla, sal=13)
    elegidas = sorted(r.sample(otras, n - 1) + [gold])
    letras = "abcdefghij"[:n]
    nuevas = {letras[i]: opts[k] for i, k in enumerate(elegidas)}
    return nuevas, letras[elegidas.index(gold)]


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(
        description="Traduce benchmarks MCQ ingleses al español (formato del arnes).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Uso:")[-1])
    ap.add_argument("--dataset", required=True, choices=sorted(REGISTRO))
    ap.add_argument("--salida_dir", default=os.path.join(RAIZ, "prompts"),
                    help="donde se escribe el .json del arnes (default: %(default)s)")
    ap.add_argument("--cache_dir", default="/data/grpo/traduccion",
                    help="cache y auditoria, reanudable (default: %(default)s)")
    ap.add_argument("--modelo", default=TRADUCTOR_DEFECTO,
                    help="traductor. Elegido por coste por ITEM medido, no por "
                         "precio por token. (default: %(default)s)")
    ap.add_argument("--panel", nargs="+", default=PANEL_FIDELIDAD,
                    help="panel de fidelidad (default: %(default)s)")
    ap.add_argument("--min_acuerdo", type=int, default=2)
    ap.add_argument("--hilos", type=int, default=8,
                    help="items en paralelo (default: %(default)s)")
    ap.add_argument("--intervalo", type=float, default=0.10,
                    help="hueco minimo entre llamadas AL MISMO modelo, en "
                         "segundos. Con 0.35 el techo eran ~170 items/min; "
                         "0.10 lo sube a ~600. (default: %(default)s)")
    ap.add_argument("--n", type=int, default=0, help="limita a N items")
    ap.add_argument("--smoke", action="store_true",
                    help="no escribe en prompts/: solo mide y proyecta coste")
    ap.add_argument("--sin_fidelidad", action="store_true",
                    help="salta la capa 2 (consenso). Solo validacion local.")
    ap.add_argument("--semilla", type=int, default=1234)
    ap.add_argument("--solo_reporte", action="store_true")
    args = ap.parse_args()

    spec = REGISTRO[args.dataset]
    os.makedirs(args.cache_dir, exist_ok=True)
    aud_path = os.path.join(args.cache_dir, f"{args.dataset}.auditoria.jsonl")
    if spec.get("modo") == "pool":
        out_path = os.path.join(RAIZ, "data", f"mcq_{spec['salida']}.json")
    else:
        out_path = os.path.join(args.salida_dir,
                                f"{spec['salida']}_original_formatted.json")

    if args.solo_reporte:
        return reporte(aud_path, out_path)

    if args.modelo in args.panel:
        raise SystemExit(f"✗ el traductor ({args.modelo}) esta en el panel de "
                         f"fidelidad: juzgaria su propia traduccion.")
    if not os.environ.get("OPENROUTER_API_KEY", "").strip():
        raise SystemExit("✗ OPENROUTER_API_KEY no esta en el entorno")
    if not os.path.isdir(args.salida_dir):
        raise SystemExit(f"✗ no existe {args.salida_dir}")

    os.environ.setdefault("HF_HOME", "/data/hf_cache")
    from datasets import load_dataset
    repo, cfg, split = spec["hf"]
    ds = load_dataset(repo, cfg, split=split) if cfg else load_dataset(repo, split=split)
    if spec.get("prefijo_id"):
        pref = spec["prefijo_id"]
        ds = ds.filter(lambda r: str(r["id"]).split(",")[0] == pref,
                       num_proc=8)
        print(f">>> filtrado a {pref}: {len(ds)} filas")
    filas = list(ds)
    if args.n:
        # muestreo con paso uniforme, no los N primeros: UltraMedical viene
        # ordenado por fuente y los primeros N serian todos del mismo libro
        if args.n < len(filas):
            paso = len(filas) / args.n
            filas = [filas[int(i * paso)] for i in range(args.n)]
    # los que no parsean se caen aqui, antes de pagar ninguna llamada
    filas = [r for r in filas if spec["adapt"](r) is not None]
    print(f">>> {len(filas)} items parseables")
    print("=" * 70)
    print(f"translate_bench.py · {args.dataset} · {len(filas)} items")
    print(f"  origen    {repo} [{cfg or 'default'}/{split}]")
    print(f"  traductor {args.modelo}")
    print(f"  panel     {', '.join(args.panel)} (>= {args.min_acuerdo})")
    print(f"  salida    {out_path}" + ("   [SMOKE: no se escribe]" if args.smoke else ""))
    print("=" * 70)

    orq = OpenRouter(os.path.join(args.cache_dir, f"{args.dataset}.llmcache.jsonl"),
                     intervalo=args.intervalo)
    # Estados DEFINITIVOS: no se reintentan nunca.
    #   ok            ya esta
    #   local         el validador determinista lo rechazo; reintentar con el
    #                 mismo modelo y temperatura 0 daria lo mismo
    #   infiel        el panel lo juzgo y dijo que no
    #   no_parseable  el item de origen no era MCQ
    # Estados TRANSITORIOS: se reintentan al reanudar.
    #   indeterminada  el panel no pudo votar (429, timeout): es un fallo de
    #                  infraestructura, no un veredicto sobre la traduccion
    #   malformada     el traductor devolvio algo que no era JSON; con varias
    #                  corridas en paralelo suele ser un truncado por carga
    # Esta distincion es la que hace seguro subir la concurrencia: lo que se
    # pierda por 429 lo recupera la siguiente pasada en vez de quedar fuera.
    DEFINITIVOS = {"ok", "local", "infiel", "no_parseable"}
    hechos = {}
    reintentar = 0
    if os.path.exists(aud_path):
        for ln in open(aud_path, encoding="utf-8"):
            try:
                r = json.loads(ln)
            except Exception:
                continue
            if r.get("estado") in DEFINITIVOS:
                hechos[r["id"]] = r
            else:
                reintentar += 1
        print(f">>> reanudando: {len(hechos)} definitivos"
              + (f", {reintentar} transitorios que se REINTENTAN" if reintentar else ""))

    ejemplo = ", ".join(f'"{l}": "..."'
                        for l in list(spec["letras"])[:3]) + ", ..."

    def una(par):
        i, r = par
        ad = spec["adapt"](r)
        if ad is None:
            return {"id": rid(args.dataset, str(i)), "idx": i,
                    "estado": "no_parseable"}
        stem_en, opts_en, gold = ad
        if spec.get("recorta_a"):
            opts_en, gold = recorta(opts_en, gold, spec["recorta_a"], i, args.semilla)
        iid = rid(args.dataset, stem_en)
        if iid in hechos:
            return hechos[iid]
        base = {"id": iid, "idx": i, "gold": gold, "stem_en": stem_en,
                "opts_en": opts_en}
        txt = orq.chat(args.modelo, P_TRADUCE.format(
            stem=stem_en, opts=bloque(opts_en), ejemplo=ejemplo), max_tokens=3000)
        d = extraer_json(txt)
        if not d or not isinstance(d.get("options"), dict) or not d.get("stem"):
            return {**base, "estado": "malformada"}
        stem_es = str(d["stem"]).strip()
        opts_es = {str(k).lower(): str(v).strip() for k, v in d["options"].items()}
        ok, motivo = valida_local(stem_en, opts_en, stem_es, opts_es)
        if not ok:
            return {**base, "estado": "local", "motivo": motivo,
                    "stem_es": stem_es, "opts_es": opts_es}
        if args.sin_fidelidad:
            return {**base, "estado": "ok", "stem_es": stem_es, "opts_es": opts_es,
                    "votos": None}
        p = P_FIDELIDAD.format(stem_en=stem_en, opts_en=bloque(opts_en),
                               stem_es=stem_es, opts_es=bloque(opts_es))
        with cf.ThreadPoolExecutor(len(args.panel)) as ex:
            crudos = list(ex.map(lambda m: orq.chat(m, p, max_tokens=1200), args.panel))
        votos = {}
        for m, c in zip(args.panel, crudos):
            if not c:
                votos[m] = None
            else:
                n = norm(c)
                votos[m] = ("fiel" if re.search(r"\bfiel\b", n) and
                            not re.search(r"\binfiel\b", n)
                            else ("infiel" if "infiel" in n else None))
        respondieron = [v for v in votos.values() if v is not None]
        if len(respondieron) < args.min_acuerdo:
            est = "indeterminada"
        elif sum(1 for v in respondieron if v == "fiel") >= args.min_acuerdo:
            est = "ok"
        else:
            est = "infiel"
        return {**base, "estado": est, "stem_es": stem_es, "opts_es": opts_es,
                "votos": votos}

    fh = open(aud_path, "a", encoding="utf-8")
    res = []
    with cf.ThreadPoolExecutor(args.hilos) as ex:
        for k, r in enumerate(ex.map(una, list(enumerate(filas)))):
            res.append(r)
            if r["id"] not in hechos:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                fh.flush()
            if (k + 1) % 100 == 0:
                print(f"    {k+1}/{len(filas)} · "
                      f"ok {sum(1 for x in res if x['estado']=='ok')}", flush=True)
    fh.close()
    if orq.fallos:
        print(f"  ⚠ fallos de API: {dict(orq.fallos)}")
    print(f"  llamadas nuevas: {orq.llamadas}")

    if spec.get("modo") == "pool":
        escribe_pool(res, spec, out_path, args)
    else:
        escribe(res, spec, out_path, args)
    reporte(aud_path, out_path)


def escribe_pool(res, spec, out_path, args):
    """Salida en el esquema de los `data/mcq_*.json` del repo (verificado en
    disco, no supuesto): id, fuente, stem, options, correct, explicacion, meta.

    Asi `build_grpo_pool.py` lo carga como una fuente mas y le aplica LO MISMO
    que a las demas: exclusion de CasiMedicos, dedup por enunciado+opciones+
    correcta, y el filtro de no-solapamiento contra todo el arnes por hash y
    por Jaccard. No se salta ningun control por venir de fuera.
    """
    buenos = [r for r in res if r["estado"] == "ok"]
    if not buenos:
        print("✗ ningun item sobrevivio: no se escribe nada")
        return
    salida = []
    for r in buenos:
        letras = sorted(r["opts_es"])
        textos = [r["opts_es"][l] for l in letras]
        rr = rng_item(r["idx"], args.semilla, sal=11)
        perm = list(range(len(textos)))
        rr.shuffle(perm)
        nuevas = {letras[i]: textos[perm[i]] for i in range(len(letras))}
        corr = letras[perm.index(letras.index(r["gold"]))]
        salida.append({
            "id": f"{spec['salida']}_{r['idx']:06d}",
            "fuente": spec["salida"],
            "stem": r["stem_es"],
            "options": nuevas,
            "correct": corr,
            "explicacion": "",
            "meta": {"origen": "UltraMedical", "subset": spec.get("prefijo_id"),
                     "gold_en": r["gold"], "traductor": args.modelo},
        })
    if args.smoke:
        print(f"\n[SMOKE] {len(salida)} items listos; NO se escribe {out_path}")
        print("  " + json.dumps(salida[0], ensure_ascii=False)[:500])
        return
    json.dump(salida, open(out_path, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"\n  ✓ {len(salida)} items -> {out_path}")
    c = collections.Counter(s["correct"] for s in salida)
    print(f"    clave rebarajada: {dict(sorted(c.items()))}")


def escribe(res, spec, out_path, args):
    """Formato del arnes, IDENTICO al de prompts/preguntas_original_formatted.json.

    El prompt NO lleva bloque de instrucciones: el arnes decide por ELICITACION
    y cualquier texto extra cambiaria la medida frente a todo lo ya corrido.
    """
    buenos = [r for r in res if r["estado"] == "ok"]
    if not buenos:
        print("✗ ningun item sobrevivio: no se escribe nada")
        return
    salida = []
    for r in buenos:
        letras = sorted(r["opts_es"])
        # Rebarajado por item con semilla derivada del INDICE (convencion del
        # proyecto): toda fuente trae la clave cargada, y una semilla global
        # trasladaria el sesgo en vez de romperlo.
        textos = [r["opts_es"][l] for l in letras]
        rr = rng_item(r["idx"], args.semilla, sal=11)
        perm = list(range(len(textos)))
        rr.shuffle(perm)
        nuevas = {letras[i]: textos[perm[i]] for i in range(len(letras))}
        pos = letras.index(r["gold"])
        corr = letras[perm.index(pos)]
        stem = r["stem_es"]
        prompt = (f"<|im_start|>user\n{stem}\n\nAlternativas:\n"
                  + "\n".join(f"{l}) {nuevas[l]}" for l in letras)
                  + "<|im_end|>\n<|im_start|>assistant\n<think>\n")
        salida.append({
            "question_id": f"{spec['salida']}_{r['idx']:05d}",
            "parent_numero": r["idx"], "variant_type": "original",
            "especialidad": "", "stem": stem, "options": nuevas,
            "correct_letter": corr, "answer_text": nuevas[corr],
            "format": "mcq", "prompt": prompt,
            "meta": {"fuente_en": r["id"], "gold_en": r["gold"],
                     "n_opciones": len(letras)},
        })
    if args.smoke:
        print(f"\n[SMOKE] {len(salida)} items listos; NO se escribe {out_path}")
        print("  ejemplo:")
        print("  " + json.dumps(salida[0], ensure_ascii=False)[:600])
        return
    json.dump(salida, open(out_path, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"\n  ✓ {len(salida)} items -> {out_path}")
    d = collections.Counter(len(s["options"]) for s in salida)
    print(f"    opciones por item: {dict(d)}")
    c = collections.Counter(s["correct_letter"] for s in salida)
    print(f"    clave rebarajada:  {dict(sorted(c.items()))}")


def reporte(aud_path, out_path):
    if not os.path.exists(aud_path):
        raise SystemExit(f"✗ no existe {aud_path}")
    rs = [json.loads(l) for l in open(aud_path, encoding="utf-8") if l.strip()]
    n = len(rs)
    c = collections.Counter(r["estado"] for r in rs)
    print("\n" + "=" * 70)
    print(f"REPORTE · {aud_path}")
    print("=" * 70)
    print(f"  {n} items procesados")
    for k in ("ok", "local", "infiel", "malformada", "indeterminada",
              "no_parseable"):
        if c.get(k):
            print(f"    {k:16s} {c[k]:6d}  {c[k]/n:6.1%}")
    juz = c.get("ok", 0) + c.get("infiel", 0)
    if juz:
        print(f"\n  fidelidad (sobre las que el panel juzgo): "
              f"{c.get('ok',0)}/{juz} = {c.get('ok',0)/juz:.1%}")
    mot = collections.Counter(r.get("motivo", "").split(":")[0]
                              for r in rs if r["estado"] == "local")
    if mot:
        print("\n  rechazos de la capa local:")
        for k, v in mot.most_common():
            print(f"    {k:32s} {v}")
    if os.path.exists(out_path):
        print(f"\n  escrito: {out_path} "
              f"({len(json.load(open(out_path)))} items)")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
