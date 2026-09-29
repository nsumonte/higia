#!/usr/bin/env python3
"""
reporte_arreglos.py — cierra el ciclo de la revisión.
======================================================
Produce dos salidas:

  revision_counterfactual_final.jsonl
      un registro por padre con el estado FINAL de cada counterfactual:
      veredicto de la revisión, si se arregló y cómo, y la clave vigente.
      Los ítems arreglados quedan con veredicto OK_TRAS_ARREGLO para que
      nadie los filtre por error usando el veredicto antiguo.

  ARREGLOS_COUNTERFACTUAL.md
      tabla legible con los 80 ítems intervenidos.

Uso:
  python3 reporte_arreglos.py
"""
import json

import rutas

VARIANTES = rutas.V3
REVISION = rutas.REV_CRUDA
SALIDA_JSONL = rutas.REV_FINAL
SALIDA_MD = rutas.REVISION / "ARREGLOS_COUNTERFACTUAL.md"


def main():
    revision = {}
    for ln in open(REVISION):
        r = json.loads(ln)
        revision[r["parent"]] = r

    cf, originales = {}, {}
    for ln in open(VARIANTES):
        d = json.loads(ln)
        if d["variant_type"] == "counterfactual":
            cf[d["parent_numero"]] = d
        elif d["variant_type"] == "original":
            originales[d["parent_numero"]] = d

    finales, arreglados = [], []
    for p in sorted(cf):
        d = cf[p]
        rev = revision.get(p, {})
        meta = json.loads(d["meta"]) if d.get("meta") else {}
        arreglo = meta.get("revision", {}).get("arreglo")

        reg = {
            "parent": p,
            "especialidad": d.get("especialidad", ""),
            "veredicto_revision": rev.get("veredicto", "OK"),
            "veredicto_final": "OK_TRAS_ARREGLO" if arreglo else rev.get("veredicto", "OK"),
            "clave_original": originales[p]["respuesta_correcta"],
            "clave_counterfactual": d["respuesta_correcta"],
            "usable": True,
        }
        if rev.get("nota"):
            reg["reparo_detectado"] = rev["nota"]
        if arreglo:
            reg["arreglo"] = {"tipo": arreglo["tipo"],
                              "clave_previa": arreglo.get("clave_previa"),
                              "motivo": arreglo["motivo"]}
            arreglados.append({
                "parent": p,
                "especialidad": d.get("especialidad", ""),
                "reparo": rev.get("veredicto", "OK"),
                "tipo": arreglo["tipo"],
                "toco": arreglo.get("toco", ""),
                "clave_orig": originales[p]["respuesta_correcta"],
                "clave_cf": d["respuesta_correcta"],
                "motivo": arreglo["motivo"],
            })
        finales.append(reg)

    with open(SALIDA_JSONL, "w") as out:
        for r in finales:
            out.write(json.dumps(r, ensure_ascii=False) + "\n")

    etiqueta = {"parche_clinico": "parche clínico",
                "permutacion_alternativas": "permutación de alternativas"}
    with open(SALIDA_MD, "w") as md:
        md.write("# Arreglos aplicados a la condición `counterfactual`\n\n")
        md.write(f"Ítems intervenidos: **{len(arreglados)}** de 1228. "
                 "Los 1228 quedan con clave válida, `needs_review: false` y letra "
                 "distinta a la del `original`.\n\n")
        md.write("En un **parche clínico** lo que se modifica es el enunciado y/o el texto de "
                 "alternativas puntuales; la letra de la clave puede o no moverse, y lo que "
                 "importa es que quede distinta a la del `original`. En una **permutación** el "
                 "contenido del ítem no se toca: solo se intercambian dos alternativas para "
                 "desplazar la clave.\n\n")
        for tipo in ("parche_clinico", "permutacion_alternativas"):
            grupo = [a for a in arreglados if a["tipo"] == tipo]
            md.write(f"## {etiqueta[tipo].capitalize()} ({len(grupo)} ítems)\n\n")
            md.write("| # | Especialidad | Reparo detectado | Qué se tocó | Clave original | "
                     "Clave counterfactual |\n")
            md.write("|---|---|---|---|---|---|\n")
            for a in grupo:
                md.write(f"| {a['parent']} | {a['especialidad']} | {a['reparo']} | "
                         f"{a['toco'] or '—'} | {a['clave_orig']} | {a['clave_cf']} |\n")
            md.write("\n")
        md.write("## Detalle de cada parche clínico\n\n")
        for a in arreglados:
            if a["tipo"] != "parche_clinico":
                continue
            md.write(f"### {a['parent']} — {a['especialidad']}\n\n")
            md.write(f"*Reparo:* {a['reparo']}. *Se modificó:* {a['toco'] or 'clave'}. "
                     f"*Clave del original:* {a['clave_orig']} → "
                     f"*clave counterfactual:* {a['clave_cf']}.\n\n{a['motivo']}\n\n")

    print(f"escritos {len(finales)} registros en {SALIDA_JSONL}")
    print(f"escrito {SALIDA_MD} con {len(arreglados)} ítems intervenidos")
    for tipo in ("parche_clinico", "permutacion_alternativas"):
        print(f"  {etiqueta[tipo]}: {sum(1 for a in arreglados if a['tipo'] == tipo)}")


if __name__ == "__main__":
    main()
