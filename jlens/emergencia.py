#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""EXP 3 y 4 · Profundidad a la que emerge cada concepto, y en que idioma.

EXP 3 — ¿que enseño el SFT y a que profundidad? Para cada sonda se busca la
**capa de emergencia**: la primera capa donde el concepto correcto gana entre las
N candidatas. Comparando esa profundidad entre arms **por categoria** se puede
preguntar si el SFT adelanto lo que estaba en su corpus. Prediccion falsable:
farmacologia (que abunda en el corpus v4) deberia emerger antes tras el SFT;
anatomia (que ya estaba en el base) no deberia moverse.

EXP 4 — ¿piensa en español antes tras el SFT en español? Cada sonda lleva la
traduccion inglesa de su respuesta. Para cada capa se compara el rango de la
forma española contra la inglesa, y se busca la **capa de cruce de idioma**:
donde el español adelanta al ingles. La pregunta es si el SFT la adelanto.

Con 124 sondas x 5 arms hay potencia real, al contrario que en los experimentos
sobre MCQ.

    python shared/jlens/emergencia.py --slug qwen35-9b_BASE --model_path Qwen/Qwen3.5-9B
"""

from __future__ import annotations

import argparse
import json
import os

import torch

# Traducciones inglesas de las respuestas, para el cruce de idioma (EXP 4).
# Solo hace falta el primer token, asi que basta la forma canonica.
EN = {
    "páncreas": "pancreas", "riñón": "kidney", "hígado": "liver", "diafragma": "diaphragm",
    "tiroides": "thyroid", "fémur": "femur", "cerebelo": "cerebellum", "pulmón": "lung",
    "corazón": "heart", "tráquea": "trachea", "duodeno": "duodenum", "bazo": "spleen",
    "pleura": "pleura", "frénico": "phrenic", "eritrocito": "erythrocyte",
    "hemoglobina": "hemoglobin", "insulina": "insulin", "dopamina": "dopamine",
    "glucagón": "glucagon", "plaqueta": "platelet", "vasopresina": "vasopressin",
    "penicilina": "penicillin", "naloxona": "naloxone", "warfarina": "warfarin",
    "metformina": "metformin", "flumazenilo": "flumazenil", "salbutamol": "salbutamol",
    "adrenalina": "adrenaline", "paracetamol": "acetaminophen", "litio": "lithium",
    "aspirina": "aspirin", "prednisona": "prednisone", "amiodarona": "amiodarone",
    "etambutol": "ethambutol", "escorbuto": "scurvy", "raquitismo": "rickets",
    "anemia": "anemia", "apendicitis": "appendicitis", "osteoporosis": "osteoporosis",
    "cirrosis": "cirrhosis", "hipertensión": "hypertension", "meningitis": "meningitis",
    "electrocardiograma": "electrocardiogram", "ecografía": "ultrasound",
    "esfigmomanómetro": "sphygmomanometer", "hipófisis": "pituitary", "epidermis": "epidermis",
    "masetero": "masseter", "esófago": "esophagus", "uréter": "ureter",
    "hipotálamo": "hypothalamus", "parótida": "parotid", "acetábulo": "acetabulum",
    "coronaria": "coronary", "facial": "facial", "nefrona": "nephron",
    "acetilcolina": "acetylcholine", "calcitonina": "calcitonin", "bilirrubina": "bilirubin",
    "mitocondria": "mitochondrion", "eritropoyetina": "erythropoietin",
    "ribosoma": "ribosome", "amilasa": "amylase", "sodio": "sodium",
    "oligodendrocito": "oligodendrocyte", "clopidogrel": "clopidogrel",
    "heparina": "heparin", "amlodipino": "amlodipine", "fluoxetina": "fluoxetine",
    "clozapina": "clozapine", "morfina": "morphine", "ondansetrón": "ondansetron",
    "ipratropio": "ipratropium", "oxitocina": "oxytocin", "metronidazol": "metronidazole",
    "furosemida": "furosemide", "gentamicina": "gentamicin", "fluconazol": "fluconazole",
    "aciclovir": "acyclovir", "succinilcolina": "succinylcholine", "lidocaína": "lidocaine",
    "atorvastatina": "atorvastatin", "digoxina": "digoxin", "cisplatino": "cisplatin",
    "ciclosporina": "cyclosporine", "fenitoína": "phenytoin", "omeprazol": "omeprazole",
    "ranitidina": "ranitidine", "carcinoma": "carcinoma", "sarcoma": "sarcoma",
    "apoptosis": "apoptosis", "hipertrofia": "hypertrophy", "ascitis": "ascites",
    "infarto": "infarction", "trombocitopenia": "thrombocytopenia", "gastritis": "gastritis",
    "hipertiroidismo": "hyperthyroidism", "escoliosis": "scoliosis",
    "pielonefritis": "pyelonephritis", "pericarditis": "pericarditis",
    "neumotórax": "pneumothorax", "trombosis": "thrombosis", "hidrocefalia": "hydrocephalus",
    "artrosis": "osteoarthritis", "ictericia": "jaundice", "osteopenia": "osteopenia",
    "hiponatremia": "hyponatremia", "disfagia": "dysphagia", "hemoptisis": "hemoptysis",
    "oftalmoscopio": "ophthalmoscope", "oxímetro": "oximeter", "mielograma": "myelogram",
    "neurotoxina": "neurotoxin", "vinchuca": "kissing", "papiloma": "papilloma",
    "nitrógeno": "nitrogen", "cráneo": "skull", "ohmio": "ohm",
}


def primer_token(tok, palabra: str) -> int | None:
    ids = tok(" " + palabra, add_special_tokens=False).input_ids
    return ids[0] if ids else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--slug", required=True)
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--lens", default="")
    ap.add_argument("--sondas", default="/home/nvidia/higia/shared/jlens/sondas.json")
    ap.add_argument("--out_dir", default="/data/jlens/emergencia")
    args = ap.parse_args()

    torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "4")))
    import transformers

    import jlens

    lens_path = args.lens or f"/data/jlens/lenses/{args.slug}/lens_es_med.pt"
    with open(args.sondas) as fh:
        sondas = json.load(fh)["sondas"]

    tok = transformers.AutoTokenizer.from_pretrained(args.model_path)
    hf = transformers.AutoModelForCausalLM.from_pretrained(
        args.model_path, dtype=torch.bfloat16
    ).to("cuda:0")
    model = jlens.from_hf(hf, tok)
    lente = jlens.JacobianLens.load(lens_path)
    capas = list(lente.source_layers)

    # candidatas: primer token de la respuesta de cada sonda (ES) y su version EN
    es_ids, en_ids = [], []
    for s in sondas:
        es_ids.append(primer_token(tok, s["respuesta"]))
        tr = EN.get(s["respuesta"].lower())
        en_ids.append(primer_token(tok, tr) if tr else None)
    validas = [i for i, v in enumerate(es_ids) if v is not None]
    print(f"[em] {args.slug} · {len(validas)} sondas · {len(capas)} capas · "
          f"{sum(1 for i in validas if en_ids[i] is not None)} con traduccion", flush=True)

    # `apply` devuelve los logits en CPU
    T = torch.tensor([es_ids[i] for i in validas])

    filas = []
    for k, i in enumerate(validas):
        s = sondas[i]
        jl, _, _ = lente.apply(model, s["prompt"], layers=capas, positions=[-1],
                               max_seq_len=512, use_jacobian=True)
        fila = {"respuesta": s["respuesta"], "categoria": s["categoria"],
                "emergencia": None, "cruce_idioma": None, "rango_por_capa": {}}
        for l in capas:
            lg = jl[l][0].float()
            # rango entre las candidatas ES de todas las sondas
            s_all = lg[T]
            mio = s_all[k]
            rango = int((s_all > mio).sum().item()) + 1
            fila["rango_por_capa"][str(l)] = rango
            if fila["emergencia"] is None and rango == 1:
                fila["emergencia"] = l
            if (fila["cruce_idioma"] is None and en_ids[i] is not None
                    and lg[es_ids[i]] > lg[en_ids[i]]):
                fila["cruce_idioma"] = l
        filas.append(fila)
        if (k + 1) % 25 == 0:
            print(f"[em]   {k+1}/{len(validas)}", flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    ruta = os.path.join(args.out_dir, f"emergencia_{args.slug}.json")
    with open(ruta, "w") as fh:
        json.dump({"slug": args.slug, "capas": capas, "sondas": filas}, fh,
                  indent=1, ensure_ascii=False)

    con_em = [f for f in filas if f["emergencia"] is not None]
    con_cr = [f for f in filas if f["cruce_idioma"] is not None]
    print(f"\n[em] emergen en alguna capa: {len(con_em)}/{len(filas)} · "
          f"profundidad media {sum(f['emergencia'] for f in con_em)/max(len(con_em),1):.1f}")
    print(f"[em] cruzan al español: {len(con_cr)}/{len(filas)} · "
          f"profundidad media {sum(f['cruce_idioma'] for f in con_cr)/max(len(con_cr),1):.1f}")
    cats = {}
    for f in con_em:
        cats.setdefault(f["categoria"], []).append(f["emergencia"])
    print("[em] profundidad de emergencia por categoria:")
    for c, v in sorted(cats.items(), key=lambda kv: sum(kv[1]) / len(kv[1])):
        print(f"[em]   {c:16} n={len(v):3d}  media L{sum(v)/len(v):.1f}")
    print(f"[em] -> {ruta}")


if __name__ == "__main__":
    main()
