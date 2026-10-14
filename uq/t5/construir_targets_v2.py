#!/usr/bin/env python3
"""construir_targets_v2.py — targets trilingües (es/en/zh) del logit lens, DESDE CERO y con procedencia.

FUENTE (nombrada, no los pkl): Wikidata, ítems con descriptor MeSH (P486); por idioma (es, en, zh) su
etiqueta (rdfs:label) y sus alias (skos:altLabel), descargados por SPARQL el día de
`fuente/fecha_descarga.txt` (consultas literales en `PROVENANCE["consultas"]`; sha256 de los CSV en
`fuente/sha256.txt`). La alineación es/en/zh la da el propio ítem: las formas nombran el mismo concepto
MeSH. De cada idioma se toma UNA forma: la etiqueta si cumple los criterios, si no el primer alias que
los cumpla. zh es opcional (el arnés lo admite ausente).

DOMINIO: los números de árbol NO se toman de Wikidata (P672 cubre menos de la mitad de los ítems)
sino del archivo oficial de NLM, MeSH 2026 (desc2026.gz → fuente/mesh2026_trees.csv), por el
descriptor MeSH (P486) del ítem.

CRITERIO DE INCLUSIÓN (en este orden; cada descarte se cuenta en el JSON):
  1. dominio clínico: el descriptor tiene al menos un número de árbol MeSH 2026 en anatomía humana
     (A01–A12, A14–A17), enfermedades (C), fármacos y sustancias (D, sin D01 inorgánicos ni D20 mezclas),
     diagnóstico/terapéutica/cirugía/anestesia/odontología (E01–E04, E06) o trastornos mentales (F03), y
     ninguno en I, J, K, L, V, Z. Ohio y la guerra de Secesión también tienen descriptor MeSH; el oro,
     la madera y la fotografía también, y quedan fuera por este criterio.
  2. forma: una sola palabra, solo letras, sin mayúsculas internas (siglas fuera); es/en en
     minúsculas. es == en, o que compartan un id (cognado) → fuera.
  3. tokenización, POR FAMILIA (los tokenizers de Qwen y Llama parten distinto). La forma principal
     debe ser UN token: es/en " w" (con espacio, como en el texto corrido), zh "w". Mapeo a ids:
     el id de cada variante que el arnés considera (es/en " w", "w", " W", "W"; zh "w", " w") entra
     al bucket SOLO si esa variante es exactamente un token, es decir, una palabra completa.
     MOTIVO: logit_lens_v2.load_targets_as_token_ids mete el PRIMER id de cada variante aunque sea un
     trozo: "F" de "Fiebre", "fe" de "fever", y el token de espacio (id 220) de " 发热". Con los
     targets del exp. 5 eso puso las letras A–E de las alternativas en los buckets es y en, y el
     espacio en zh. Por eso T5 NO usa esa función: construye targets_info desde estos ids
     (t5_lens.py), y el resto del lens (compute_logit_lens_per_position, probe) va sin modificar.
  4. disyunción: un id no puede estar en dos buckets. Se descarta el término (o el zh del par)
     cuyo id choque con otro bucket; en particular es∩en∩zh = ∅ (y también las intersecciones de a dos).
  5. dedup: un id aparece en un solo par por bucket (primer ítem por QID).
Pares sin zh válido se conservan (zh es opcional en el arnés); un zh sin par es/en no puede existir.

Salida: targets_v2_{qwen,llama}.json = {"provenance": {...}, "targets": [...]} con, por par, el QID,
el descriptor MeSH, las categorías de árbol y los ids ya resueltos con ese tokenizer (documentación;
el arnés vuelve a tokenizar y debe obtener exactamente los mismos — se verifica con --verificar).
El arnés recibe la lista `targets` (exp5_lens.py carga json.load(...) → hay que pasarle la lista:
se escribe además targets_v2_{fam}.lista.json, que es lo que va en --targets).
"""
import argparse, csv, hashlib, json, os, re, sys, unicodedata
from collections import Counter, defaultdict

AQUI = os.path.dirname(os.path.abspath(__file__))
# dominio clínico (prefijos de número de árbol MeSH 2026). Fuera: A13 (estructuras animales), A18–A21
# (plantas, hongos…), D01 (inorgánicos: oro, sal, agua), D20 (mezclas complejas: arena, café), E05
# (técnicas de investigación: fotografía, registro), E07 (equipos: cama, casco).
CATS = ("A01", "A02", "A03", "A04", "A05", "A06", "A07", "A08", "A09", "A10", "A11", "A12", "A14", "A15", "A16", "A17",
        "C", "D02", "D03", "D04", "D05", "D06", "D08", "D09", "D10", "D12", "D13", "D23", "D25", "D26", "D27",
        "E01", "E02", "E03", "E04", "E06", "F03")
# y fuera cualquier descriptor que además esté en I (humanidades), J (tecnología, alimentos), K, L, V, Z
NO_CLINICO = ("I", "J", "K", "L", "V", "Z")
CONSULTAS = {   # una por idioma L ∈ {es, en, zh}
    "wd_label_L.csv": 'SELECT ?i ?mesh ?l WHERE { ?i wdt:P486 ?mesh . ?i rdfs:label ?l FILTER(lang(?l)="L") }',
    "wd_alias_L.csv": 'SELECT ?i ?mesh ?a WHERE { ?i wdt:P486 ?mesh . ?i skos:altLabel ?a FILTER(lang(?a)="L") }',
}
PAL = re.compile(r"^[^\W\d_]+$")
# palabras funcionales: las del clasificador de idioma del GRPO (grpo/rewards_grpo.py, vía analiza_exp4) + extras
VACIAS = set("""el la los las un una unos unas de del al que se es son con por para como pero si no ni cuando donde
este esta estos estas ese esa eso su sus lo le les porque aunque entonces ademas también tambien mas más menos muy sobre
entre desde hasta hacia tiene tienen debe deben puede pueden hay ser estar hacer segun según cual cuales sin embargo tanto
asi así dado ya y o e u ha han habia había fue era sean sino cada otro otra otros otras ante tras mientras quien cuyo cuya
asimismo luego pues the a an of to in and or is are was were be been being this that these those it its with for on at
from by as we they he she you i not but if then than should would could may might can will shall have has had do does
did there here which who whom whose because although however therefore thus while when where all any some one two""".split())


def sha(f):
    return hashlib.sha256(open(f, "rb").read()).hexdigest()


def forma_ok(w, zh=False):
    if not w or " " in w or not PAL.match(w):
        return False
    if zh:
        return all("一" <= c <= "鿿" for c in w)
    return not any(c.isupper() for c in w[1:])


def un_token(tok, variantes):
    """variantes[0] es la forma principal: si no es 1 token → None. Del resto se toman solo las
    que son exactamente 1 token (palabra completa); las que se parten no aportan id."""
    ids = []
    for k, v in enumerate(variantes):
        t = tok.encode(v, add_special_tokens=False)
        if len(t) != 1:
            if k == 0:
                return None
            continue
        ids.append(t[0])
    return sorted(set(ids))


def construir(fam, tok_dirs, out_dir):
    from transformers import AutoTokenizer
    toks = [AutoTokenizer.from_pretrained(d) for d in tok_dirs]
    tok = toks[0]
    F = os.path.join(AQUI, "fuente")
    tree = {r["mesh"]: set(filter(None, r["trees"].split("|"))) for r in csv.DictReader(open(os.path.join(F, "mesh2026_trees.csv")))}
    D = Counter()
    formas = defaultdict(lambda: {"es": [], "en": [], "zh": [], "mesh": None})
    for k in ("es", "en", "zh"):              # etiqueta primero, luego alias (orden del CSV)
        for f in (f"wd_label_{k}.csv", f"wd_alias_{k}.csv"):
            for r in csv.DictReader(open(os.path.join(F, f))):
                it = formas[r["i"].rsplit("/", 1)[1]]
                it["mesh"] = r["mesh"]
                w = (r.get("l") or r.get("a") or "").strip()
                if w and w not in it[k]:
                    it[k].append(w)
    cand = []
    for q, it in sorted(formas.items(), key=lambda x: int(x[0][1:])):
        if not it["es"] or not it["en"]:
            D["0_sin_es_o_en"] += 1; continue
        trees = tree.get(it["mesh"], ())
        cats = sorted({c for t in trees for c in CATS if t.startswith(c)})
        if not cats:
            D["1_sin_arbol_clinico"] += 1; continue
        if any(t.startswith(NO_CLINICO) for t in trees):
            D["1_tambien_en_arbol_no_clinico"] += 1; continue
        def elegir(lista, zh=False):
            """primera forma (etiqueta, luego alias) con forma válida y forma principal de 1 token.
            es/en: ≥ 3 letras la etiqueta, ≥ 4 un alias (los alias cortos son símbolos: K, Pb, Se…),
            nunca una palabra funcional; un alias con mayúscula no inicial (sigla) ya cae en forma_ok."""
            for n, w in enumerate(lista):
                if not forma_ok(w, zh=zh):
                    continue
                if not zh and (len(w) < (3 if n == 0 else 4) or w.lower() in VACIAS):
                    continue
                w = w if zh else w.lower()
                v = [w, " " + w] if zh else [" " + w, w, " " + w.capitalize(), w.capitalize()]
                ids = un_token(tok, v)
                if ids is not None:
                    return w, ids
            return None, None
        if not any(forma_ok(w) for w in it["es"]) or not any(forma_ok(w) for w in it["en"]):
            D["2_forma_es_en"] += 1; continue
        es, e_ids = elegir(it["es"]); en, n_ids = elegir(it["en"])
        if es is None or en is None:
            D["3_es_o_en_no_es_un_token"] += 1; continue
        if unicodedata.normalize("NFKD", es) == unicodedata.normalize("NFKD", en) or set(e_ids) & set(n_ids):
            D["2_cognado_identico"] += 1; continue
        zh, z_ids = elegir(it["zh"], zh=True)
        if zh is None:
            D["3_sin_zh_de_1_token_(par_se_conserva)"] += 1
        cand.append({"qid": q, "mesh": it["mesh"], "arbol": cats, "es": es, "en": en,
                     "zh": [zh] if zh else [], "es_ids": e_ids, "en_ids": n_ids, "zh_ids": z_ids or []})
    # 4. disyunción entre buckets (iterativa hasta punto fijo)
    while True:
        cnt = {k: Counter(i for c in cand for i in c[f"{k}_ids"]) for k in ("es", "en", "zh")}
        malos = {k: {i for i in cnt[k] if any(i in cnt[o] for o in cnt if o != k)} for k in cnt}
        if not any(malos.values()):
            break
        nuevo = []
        for c in cand:
            if set(c["es_ids"]) & malos["es"] or set(c["en_ids"]) & malos["en"]:
                D["4_choque_es_en_con_otro_bucket"] += 1; continue
            if set(c["zh_ids"]) & malos["zh"]:
                c["zh"], c["zh_ids"] = [], []; D["4_zh_choca_(par_se_conserva)"] += 1
            nuevo.append(c)
        cand = nuevo
    # 5. dedup por id dentro de cada bucket
    usados = {"es": set(), "en": set(), "zh": set()}
    final = []
    for c in cand:
        if set(c["es_ids"]) & usados["es"] or set(c["en_ids"]) & usados["en"]:
            D["5_dedup_es_en"] += 1; continue
        if set(c["zh_ids"]) & usados["zh"]:
            c["zh"], c["zh_ids"] = [], []; D["5_dedup_zh"] += 1
        for k in usados:
            usados[k] |= set(c[f"{k}_ids"])
        final.append(c)
    # chequeos
    S = {k: set(i for c in final for i in c[f"{k}_ids"]) for k in ("es", "en", "zh")}
    assert not (S["es"] & S["en"] & S["zh"]) and not (S["es"] & S["en"]) and not (S["es"] & S["zh"]) and not (S["en"] & S["zh"])
    for t2, d in zip(toks[1:], tok_dirs[1:]):   # misma tokenización en toda la familia
        for c in final:
            for k in ("es", "en"):
                w = c[k]
                assert un_token(t2, [" " + w, w, " " + w.capitalize(), w.capitalize()]) == c[f"{k}_ids"], (d, w)
            if c["zh"]:
                assert un_token(t2, [c["zh"][0], " " + c["zh"][0]]) == c["zh_ids"], (d, c["zh"])
    prov = {
        "version": "targets_v2", "familia": fam,
        "fuente": "Wikidata (SPARQL, query.wikidata.org): ítems con P486 (MeSH descriptor ID) y rdfs:label es/en/zh. "
                  "Dominio: números de árbol de NLM MeSH 2026 (desc2026.gz, nlmpubs.nlm.nih.gov/projects/mesh/MESH_FILES/xmlmesh/)",
        "consultas": CONSULTAS, "fecha_descarga": open(os.path.join(F, "fecha_descarga.txt")).read().strip(),
        "sha256_fuente": {f: sha(os.path.join(F, f)) for f in sorted(os.listdir(F)) if f.endswith(".csv")},
        "criterio": ["dominio: árbol MeSH 2026 en " + ", ".join(CATS) + "; y ninguno en " + ", ".join(NO_CLINICO),
                     "forma: una palabra, solo letras, sin siglas; es/en en minúsculas; es≠en y sin id compartido; "
                     "≥3 letras (etiqueta) o ≥4 (alias); fuera las palabras funcionales (lista VACIAS)",
                     "tokenización: forma principal (es/en ' w', zh 'w') = 1 token; de las demás variantes del arnés "
                     "(es/en 'w',' W','W'; zh ' w') solo entran las que son 1 token (nunca un trozo)",
                     "disyunción: ningún id en dos buckets (es∩en∩zh = ∅ y de a dos)",
                     "dedup: un id en un solo par por bucket"],
        "mapeo_a_ids": "ids = token único de cada variante que es palabra completa, con el tokenizer de la familia "
                       "(verificado idéntico en todos los checkpoints de la familia). NO se usa "
                       "logit_lens_v2.load_targets_as_token_ids (mete trozos: letras A–E, espacio id 220); "
                       "t5_lens.py arma targets_info desde es_ids/en_ids/zh_ids de este archivo",
        "tokenizers": {d: sha(os.path.join(d, "tokenizer.json")) for d in tok_dirs},
        "descartes": dict(sorted(D.items())),
        "tamano": {"pares": len(final), "pares_con_zh": sum(1 for c in final if c["zh"]),
                   "ids_es": len(S["es"]), "ids_en": len(S["en"]), "ids_zh": len(S["zh"]),
                   "por_arbol": dict(Counter(a for c in final for a in c["arbol"]))},
        "generador": {"script": "uq/t5/construir_targets_v2.py", "sha256": sha(os.path.abspath(__file__))},
    }
    out = {"provenance": prov, "targets": final}
    p = os.path.join(out_dir, f"targets_v2_{fam}.json")
    json.dump(out, open(p, "w"), ensure_ascii=False, indent=0)
    lista = [{"es": c["es"], "en": c["en"], "zh": c["zh"], "category": "/".join(c["arbol"]), "qid": c["qid"]} for c in final]
    json.dump(lista, open(os.path.join(out_dir, f"targets_v2_{fam}.lista.json"), "w"), ensure_ascii=False)
    print(fam, json.dumps(prov["tamano"]), json.dumps(prov["descartes"], ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--familia", required=True, choices=["qwen", "llama"])
    ap.add_argument("--tokenizers", nargs="+", required=True, help="dirs de TODOS los checkpoints de la familia")
    ap.add_argument("--out", default=AQUI)
    a = ap.parse_args()
    construir(a.familia, a.tokenizers, a.out)
