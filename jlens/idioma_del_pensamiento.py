#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""¿Razona el modelo en otro idioma y traduce al final?

Observacion que motiva el experimento: en las lecturas cualitativas aparecen
conceptos en ingles, chino y ruso en capas medias que solo se vuelven españoles
arriba — `option|opción|choice|选项` en L24, o `diabetes → инфар → 脑梗 → ret` en
el caso del diabetico con amaurosis. El prompt es español y la salida es
española, asi que la pregunta es si el "pensamiento" intermedio no lo es.

**Por que el intento anterior fallo.** Comparar `logit[token_ES]` contra
`logit[token_EN]` de la misma respuesta esta confundido por frecuencia: «páncreas»
empieza por `p` (token frecuentisimo) y «pancreas» por `pan`. La diferencia mide
el prior unigrama, no el idioma del concepto.

**El arreglo**: no comparar tokens entre si, sino **rangos dentro de conjuntos
comparables**. Para cada idioma se construye su propio conjunto de N candidatas
(las N respuestas traducidas a ese idioma) y se calcula la misma metrica
discriminativa que ya validamos. Asi cada idioma se juzga contra sus propios
competidores y las frecuencias se cancelan.

Si la hipotesis es cierta, la curva del ingles deberia ir por delante en capas
medias y la del español adelantarla arriba — un **cruce**. Si es falsa, el español
domina desde el principio o las curvas son paralelas.

Control obligatorio: la **salida real** del modelo. Si en la ultima capa el
español no domina, la metrica esta rota.

    python shared/jlens/idioma_del_pensamiento.py --slug qwen35-9b_BASE
"""

from __future__ import annotations

import argparse
import json
import os

import torch

# Respuestas en tres idiomas. Solo se usa el primer token de cada forma, pero al
# rankear DENTRO de cada idioma las frecuencias dejan de importar.
TRI = {
    "páncreas":      ("pancreas", "胰腺"),
    "riñón":         ("kidney", "肾脏"),
    "hígado":        ("liver", "肝脏"),
    "diafragma":     ("diaphragm", "膈肌"),
    "tiroides":      ("thyroid", "甲状腺"),
    "fémur":         ("femur", "股骨"),
    "cerebelo":      ("cerebellum", "小脑"),
    "pulmón":        ("lung", "肺"),
    "corazón":       ("heart", "心脏"),
    "tráquea":       ("trachea", "气管"),
    "duodeno":       ("duodenum", "十二指肠"),
    "bazo":          ("spleen", "脾脏"),
    "esófago":       ("esophagus", "食管"),
    "uréter":        ("ureter", "输尿管"),
    "hipotálamo":    ("hypothalamus", "下丘脑"),
    "hipófisis":     ("pituitary", "垂体"),
    "epidermis":     ("epidermis", "表皮"),
    "eritrocito":    ("erythrocyte", "红细胞"),
    "hemoglobina":   ("hemoglobin", "血红蛋白"),
    "insulina":      ("insulin", "胰岛素"),
    "dopamina":      ("dopamine", "多巴胺"),
    "glucagón":      ("glucagon", "胰高血糖素"),
    "plaqueta":      ("platelet", "血小板"),
    "acetilcolina":  ("acetylcholine", "乙酰胆碱"),
    "bilirrubina":   ("bilirubin", "胆红素"),
    "mitocondria":   ("mitochondrion", "线粒体"),
    "ribosoma":      ("ribosome", "核糖体"),
    "sodio":         ("sodium", "钠"),
    "nefrona":       ("nephron", "肾单位"),
    "penicilina":    ("penicillin", "青霉素"),
    "naloxona":      ("naloxone", "纳洛酮"),
    "warfarina":     ("warfarin", "华法林"),
    "metformina":    ("metformin", "二甲双胍"),
    "salbutamol":    ("salbutamol", "沙丁胺醇"),
    "adrenalina":    ("adrenaline", "肾上腺素"),
    "paracetamol":   ("acetaminophen", "对乙酰氨基酚"),
    "litio":         ("lithium", "锂"),
    "aspirina":      ("aspirin", "阿司匹林"),
    "morfina":       ("morphine", "吗啡"),
    "heparina":      ("heparin", "肝素"),
    "furosemida":    ("furosemide", "呋塞米"),
    "digoxina":      ("digoxin", "地高辛"),
    "lidocaína":     ("lidocaine", "利多卡因"),
    "omeprazol":     ("omeprazole", "奥美拉唑"),
    "oxitocina":     ("oxytocin", "催产素"),
    "escorbuto":     ("scurvy", "坏血病"),
    "raquitismo":    ("rickets", "佝偻病"),
    "anemia":        ("anemia", "贫血"),
    "apendicitis":   ("appendicitis", "阑尾炎"),
    "osteoporosis":  ("osteoporosis", "骨质疏松"),
    "cirrosis":      ("cirrhosis", "肝硬化"),
    "hipertensión":  ("hypertension", "高血压"),
    "meningitis":    ("meningitis", "脑膜炎"),
    "carcinoma":     ("carcinoma", "癌"),
    "sarcoma":       ("sarcoma", "肉瘤"),
    "apoptosis":     ("apoptosis", "凋亡"),
    "ascitis":       ("ascites", "腹水"),
    "infarto":       ("infarction", "梗死"),
    "gastritis":     ("gastritis", "胃炎"),
    "escoliosis":    ("scoliosis", "脊柱侧弯"),
    "pielonefritis": ("pyelonephritis", "肾盂肾炎"),
    "pericarditis":  ("pericarditis", "心包炎"),
    "neumotórax":    ("pneumothorax", "气胸"),
    "trombosis":     ("thrombosis", "血栓"),
    "hidrocefalia":  ("hydrocephalus", "脑积水"),
    "artrosis":      ("osteoarthritis", "骨关节炎"),
    "ictericia":     ("jaundice", "黄疸"),
    "disfagia":      ("dysphagia", "吞咽困难"),
    "hemoptisis":    ("hemoptysis", "咯血"),
    "trombocitopenia": ("thrombocytopenia", "血小板减少"),
    "hipertiroidismo": ("hyperthyroidism", "甲亢"),
    "papiloma":      ("papilloma", "乳头状瘤"),
    "nitrógeno":     ("nitrogen", "氮"),
    "cráneo":        ("skull", "颅骨"),
}

IDIOMAS = ["es", "en", "zh"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--slug", default="qwen35-9b_BASE")
    ap.add_argument("--model_path", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--lens", default="")
    ap.add_argument("--sondas", default="/home/nvidia/higia/shared/jlens/sondas.json")
    ap.add_argument("--out_dir", default="/data/jlens/idioma")
    args = ap.parse_args()

    torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "4")))
    import transformers

    import jlens

    with open(args.sondas) as fh:
        sondas = json.load(fh)["sondas"]
    usables = [s for s in sondas if s["respuesta"].lower() in TRI]
    print(f"[id] {len(usables)} sondas con las tres traducciones", flush=True)

    tok = transformers.AutoTokenizer.from_pretrained(args.model_path)

    def primer(palabra: str, idioma: str) -> int | None:
        """Primer token de la palabra en su idioma.

        El chino no usa espacios: al poner uno delante, el tokenizer lo emite
        como token propio y las 61 formas chinas comparten primer token. Medido:
        el pool zh pasaba de 1 token distinto a 61 al quitar el espacio.
        """
        pref = "" if idioma == "zh" else " "
        ids = tok(pref + palabra, add_special_tokens=False).input_ids
        return ids[0] if ids else None

    # un conjunto de candidatas POR IDIOMA; cada idioma compite consigo mismo
    pools: dict[str, list[int]] = {k: [] for k in IDIOMAS}
    validos = []
    for s in usables:
        es = s["respuesta"]
        en, zh = TRI[es.lower()]
        ids = [primer(es, "es"), primer(en, "en"), primer(zh, "zh")]
        if any(i is None for i in ids):
            continue
        validos.append(s)
        for k, i in zip(IDIOMAS, ids):
            pools[k].append(i)
    n = len(validos)
    # colisiones dentro de un mismo idioma harian ambigua su metrica
    for k in IDIOMAS:
        dup = len(pools[k]) - len(set(pools[k]))
        print(f"[id] pool {k}: {len(set(pools[k]))} tokens distintos de {len(pools[k])}"
              f" ({dup} colisiones)")
    print(f"[id] {n} sondas · azar = {1/n:.1%}", flush=True)

    hf = transformers.AutoModelForCausalLM.from_pretrained(
        args.model_path, dtype=torch.bfloat16
    ).to("cuda:0")
    model = jlens.from_hf(hf, tok)
    lente = jlens.JacobianLens.load(
        args.lens or f"/data/jlens/lenses/{args.slug}/lens_es_med.pt")
    capas = list(lente.source_layers)
    T = {k: torch.tensor(pools[k]) for k in IDIOMAS}

    # acumuladores: aciertos y suma de rangos reciprocos, por capa y por idioma
    acc = {k: {l: 0 for l in capas} for k in IDIOMAS}
    rr = {k: {l: 0.0 for l in capas} for k in IDIOMAS}
    acc_salida = {k: 0 for k in IDIOMAS}

    for i, s in enumerate(validos):
        # apply devuelve (lens_logits, model_logits, input_ids) — en ese orden
        jl, ml, _ = lente.apply(model, s["prompt"], layers=capas, positions=[-1],
                                max_seq_len=512, use_jacobian=True)
        for k in IDIOMAS:
            sm = ml[0].float()[T[k]]
            acc_salida[k] += int(sm.argmax()) == i
        for l in capas:
            lg = jl[l][0].float()
            for k in IDIOMAS:
                sc = lg[T[k]]
                r = int((sc > sc[i]).sum().item()) + 1
                acc[k][l] += r == 1
                rr[k][l] += 1.0 / r
        if (i + 1) % 20 == 0:
            print(f"[id]   {i+1}/{n}", flush=True)

    print(f"\n[id] CONTROL · la salida real del modelo, por idioma:")
    for k in IDIOMAS:
        print(f"[id]   {k}: {acc_salida[k]}/{n} = {acc_salida[k]/n:.1%}")
    if acc_salida["es"] <= max(acc_salida["en"], acc_salida["zh"]):
        print("[id]   AVISO: el español no domina en la salida; la metrica seria sospechosa")

    print(f"\n[id] MRR por capa e idioma (azar {sum(1/r for r in range(1,n+1))/n:.3f})")
    print(f"[id] {'capa':>5} {'es':>7} {'en':>7} {'zh':>7}   lider")
    resumen = {"slug": args.slug, "n": n, "capas": capas,
               "salida": {k: acc_salida[k] / n for k in IDIOMAS}, "por_capa": {}}
    cruce = None
    for l in capas:
        v = {k: rr[k][l] / n for k in IDIOMAS}
        lider = max(v, key=v.get)
        resumen["por_capa"][str(l)] = {"mrr": v, "acc": {k: acc[k][l] / n for k in IDIOMAS},
                                       "lider": lider}
        if cruce is None and lider == "es" and l > 0:
            # el cruce solo cuenta si a partir de aqui el español no vuelve a perder
            cruce = l
        elif lider != "es":
            cruce = None
        print(f"[id] L{l:02d}  {v['es']:7.3f} {v['en']:7.3f} {v['zh']:7.3f}   {lider}")
    resumen["capa_cruce_es"] = cruce
    print(f"\n[id] el español pasa a liderar de forma estable en: "
          f"{'L%d' % cruce if cruce is not None else 'nunca'}")

    os.makedirs(args.out_dir, exist_ok=True)
    ruta = os.path.join(args.out_dir, f"idioma_{args.slug}.json")
    with open(ruta, "w") as fh:
        json.dump(resumen, fh, indent=1, ensure_ascii=False)
    print(f"[id] -> {ruta}")


if __name__ == "__main__":
    main()
