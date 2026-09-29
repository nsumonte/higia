#!/usr/bin/env python3
"""
patch_mask_think.py — enmascara el canal <think> VACIO en la loss.
==================================================================
EL PROBLEMA
Con `--response_format native`, el trainer ya emite la estructura correcta para
los registros sin razonamiento:

    <think>\\n\\n</think>\\n\\n{respuesta}

pero esos tokens de canal vacio RECIBEN GRADIENTE. Con 164 000 registros de
conocimiento (v4 sin CoT + los 46 k de PubMed) contra 14 000 con razonamiento,
el modelo recibe una señal masiva de "abre y cierra el canal sin pensar". Es
justo lo contrario de lo que queremos: los hechos deben entrar sin decirle nada
sobre si le toca razonar.

EL ARREGLO
Los tokens del cierre `\\n</think>\\n\\n` se marcan con -100 en los registros SIN
`Razonamiento_Complejo`. La apertura `<think>\\n` ya esta del lado del prompt
(el query termina ahi), asi que ya estaba enmascarada. La loss cae solo desde
la respuesta.

Los registros CON razonamiento no se tocan: ahi el think SI debe recibir
gradiente.

POR QUE NO SE ENMASCARA POR CONTEO DE TOKENS
El cierre podria fusionarse con el primer token de la respuesta (el BPE de Qwen
une `\\n\\n` con lo que sigue; es el mismo problema que ya obligo a cortar los
labels por string en vez de por tokens). Se avanza token a token decodificando
y se PARA ANTES del token que cruza la frontera: dejar un `\\n\\n` sin enmascarar
es inocuo, comerse el primer token de la respuesta no lo es.

Idempotente, verifica anclajes, compila antes de escribir, deja respaldo.

Uso:
  python3 tools/patch_mask_think.py            # dry-run
  python3 tools/patch_mask_think.py --aplicar
"""
import argparse
import datetime
import os
import py_compile
import shutil
import tempfile

DEST = "/home/nvidia/higia/shared/train/SFT_stage1_v3.py"

ANCLA = """        input_ids = query_ids + resp_ids
        labels = [-100] * len(query_ids) + resp_ids
        assert len(labels) == len(input_ids)"""

NUEVO = """        input_ids = query_ids + resp_ids
        labels = [-100] * len(query_ids) + resp_ids
        assert len(labels) == len(input_ids)

        # [MASK THINK] En los registros SIN razonamiento el canal se emite vacio
        # (`<think>\\n\\n</think>`) para que todos los ejemplos tengan la misma
        # estructura. Pero esos tokens no deben recibir gradiente: con ~164k
        # registros de conocimiento contra ~14k con CoT, entrenar el cierre
        # vacio enseña "abre y cierra el canal sin pensar", que es lo contrario
        # de lo que se busca. Los hechos entran sin decir nada sobre si toca
        # razonar; la loss cae solo desde la respuesta.
        #
        # La apertura `<think>\\n` ya esta en el prompt (query termina ahi), asi
        # que solo hay que tapar el cierre. Se avanza decodificando y se PARA
        # ANTES del token que cruza la frontera: el BPE puede fusionar el
        # `\\n\\n` final con el primer token de la respuesta, y dejar un salto
        # sin enmascarar es inocuo mientras que comerse el primer token de la
        # respuesta no lo es.
        if self.response_format == "native" and not (
                da.get("Razonamiento_Complejo") or ""):
            _cierre = "\\n</think>\\n\\n"
            _k = 0
            while _k < len(resp_ids):
                _txt = self.tokenizer.decode(resp_ids[: _k + 1])
                if len(_txt) > len(_cierre):
                    break
                if not _cierre.startswith(_txt):
                    break
                _k += 1
            for _j in range(_k):
                labels[len(query_ids) + _j] = -100"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dst", default=DEST)
    ap.add_argument("--aplicar", action="store_true")
    args = ap.parse_args()

    if not os.path.isfile(args.dst):
        raise SystemExit(f"✗ no existe {args.dst}")
    s = open(args.dst).read()

    if "[MASK THINK]" in s:
        print("✓ ya esta aplicado (idempotente), no se toca nada")
        return
    n = s.count(ANCLA)
    if n != 1:
        raise SystemExit(f"✗ el anclaje aparece {n} veces, no 1. El trainer "
                         "cambio; aborto sin escribir nada.")
    nuevo = s.replace(ANCLA, NUEVO, 1)

    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as t:
        t.write(nuevo)
        p = t.name
    try:
        py_compile.compile(p, doraise=True, cfile=p + "c")
    except py_compile.PyCompileError as e:
        raise SystemExit(f"✗ el resultado no compila:\n{e}")
    finally:
        for f in (p, p + "c"):
            if os.path.exists(f):
                os.unlink(f)

    print(f"--- 1 bloque, +{len(NUEVO.splitlines())-3} lineas en {args.dst}")
    if not args.aplicar:
        print("(DRY-RUN: nada escrito. Agrega --aplicar)")
        return
    bak = f"{args.dst}.bak_maskthink_{datetime.date.today()}"
    shutil.copy2(args.dst, bak)
    open(args.dst, "w").write(nuevo)
    print(f"✓ aplicado · respaldo en {bak}")
    print("  REGENERA el trainer parcial, que es un ARTEFACTO:")
    print("    python3 ~/higia/shared/tools/apply_partial_patch.py --force \\")
    print("        --src ~/higia/shared/train/SFT_stage1_v3.py \\")
    print("        --dst ~/higia/shared/train/SFT_stage1_partial.py")


if __name__ == "__main__":
    main()
