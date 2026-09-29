#!/usr/bin/env python3
"""
patch_ckpt_por_epoca.py — los checkpoints de fin de época no se borran nunca.
=============================================================================
Parchea el trainer CANÓNICO `~/higia/shared/train/SFT_stage1_v3.py`. Después hay
que regenerar el parcial (es un artefacto, no se edita a mano):

    python3 ~/higia/shared/tools/apply_partial_patch.py --force \
        --src ~/higia/shared/train/SFT_stage1_v3.py \
        --dst ~/higia/shared/train/SFT_stage1_partial.py

Idempotente, verifica anclajes, compila antes de escribir, respaldo fechado.
DRY-RUN por defecto.

EL PROBLEMA
-----------
`save_checkpoint` recibe `is_intermediate` y lo usa para el mensaje de log,
pero la ROTACIÓN lo ignora por completo:

    checkpoint_files.sort(key=... os.path.getctime ...)
    shutil.rmtree(... checkpoint_files[0])

O sea que borra el más antiguo por fecha, sea de fin de época o no. Con
`SAVE_EVERY=1850` y 3 épocas se guardan 6 veces (3 intermedios + 3 de fin de
época); con `MAX_CKPTS` por debajo de 6 los de fin de época **se pierden**, que
son justo los que interesan para medir la memorización época a época. Hasta
ahora la única defensa era subir `MAX_CKPTS` a mano hasta que no se solapara,
lo que hay que recalcular cada vez que cambia `SAVE_EVERY` o el número de
épocas.

Hay un segundo defecto: se borra **un solo** checkpoint por guardado. Si
`MAX_CKPTS` baja entre corridas, la carpeta nunca se pone al día.

EL ARREGLO
----------
1. Los checkpoints de fin de época reciben un fichero marcador `PERMANENTE`
   dentro de su carpeta. La rotación excluye cualquier carpeta que lo tenga, así
   que sobreviven a todo. Se usa un marcador en vez de cambiar el nombre de la
   carpeta para no romper nada que parsee `checkpoint-<epoch>-<global_step>`.
2. `MAX_CKPTS` pasa a contar SOLO los intermedios. Los de fin de época no
   consumen presupuesto, así que se puede subir la frecuencia de guardado sin
   recalcular nada.
3. El borrado va en bucle (`while`) en vez de una sola vez, para que bajar
   `MAX_CKPTS` se aplique de verdad.
"""
import argparse
import datetime
import difflib
import os
import py_compile
import shutil
import tempfile

DESTINO = os.path.expanduser("~/higia/shared/train/SFT_stage1_v3.py")
SELLO = "# [CKPT por epoca]"

ANCLA = """        if accelerator.is_main_process:
            checkpoint_files = [f for f in os.listdir(args.output_dir) if f.startswith("checkpoint-")]
            if args.max_ckpts > 0 and len(checkpoint_files) >= args.max_ckpts:
                checkpoint_files.sort(key=lambda x: os.path.getctime(os.path.join(args.output_dir, x)))
                shutil.rmtree(os.path.join(args.output_dir, checkpoint_files[0]))
                accelerator.print(f"  Eliminado checkpoint antiguo: {checkpoint_files[0]}")

            os.makedirs(save_dir, exist_ok=True)"""

NUEVO = """        if accelerator.is_main_process:
            # [CKPT por epoca] la rotacion antes ordenaba TODOS los checkpoints
            # por ctime y borraba el mas antiguo, sin mirar `is_intermediate`.
            # Con SAVE_EVERY=1850 y 3 epocas se guarda 6 veces, asi que un
            # max_ckpts bajo se comia los de fin de epoca, que son los que
            # interesan para medir la memorizacion epoca a epoca. Ahora los de
            # fin de epoca llevan un marcador PERMANENTE, quedan fuera de la
            # rotacion y NO consumen presupuesto de max_ckpts.
            os.makedirs(args.output_dir, exist_ok=True)
            todos = [f for f in os.listdir(args.output_dir) if f.startswith("checkpoint-")]
            rotables = [
                f for f in todos
                if not os.path.exists(os.path.join(args.output_dir, f, "PERMANENTE"))
            ]
            # se calcula ANTES de los pop() del borrado: `rotables` se muta y
            # len(todos)-len(rotables) sobrecontaria los permanentes.
            n_permanentes = len(todos) - len(rotables)
            if args.max_ckpts > 0:
                rotables.sort(key=lambda x: os.path.getctime(os.path.join(args.output_dir, x)))
                # en bucle, no una sola vez: si max_ckpts baja entre corridas,
                # la carpeta se pone al dia en vez de quedarse pasada de largo.
                while len(rotables) >= args.max_ckpts:
                    viejo = rotables.pop(0)
                    shutil.rmtree(os.path.join(args.output_dir, viejo))
                    accelerator.print(f"  Eliminado checkpoint intermedio antiguo: {viejo}")
            accelerator.print(
                f"  checkpoints: {len(rotables)} rotables + "
                f"{n_permanentes} permanentes (fin de epoca)")

            os.makedirs(save_dir, exist_ok=True)
            # [CKPT por epoca] el marcador se escribe ANTES de los pesos, para
            # que un guardado interrumpido no deje un checkpoint de fin de epoca
            # sin proteger y lo borre la rotacion siguiente.
            if not is_intermediate:
                with open(os.path.join(save_dir, "PERMANENTE"), "w") as _fh:
                    _fh.write(
                        f"fin de la epoca {epoch}\\n"
                        f"global_step {global_step}\\n"
                        "Este checkpoint esta excluido de la rotacion por max_ckpts.\\n"
                        "Borra este fichero si quieres que vuelva a ser rotable.\\n")"""

PARCHES = [("rotacion que respeta el fin de epoca", ANCLA, NUEVO)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--destino", default=DESTINO)
    ap.add_argument("--aplicar", action="store_true")
    ap.add_argument("--revertir", action="store_true")
    args = ap.parse_args()

    if not os.path.isfile(args.destino):
        raise SystemExit(f"✗ no existe {args.destino}")

    carpeta, base = os.path.dirname(args.destino), os.path.basename(args.destino)
    marca = base + ".bak_ckpt_"

    if args.revertir:
        reps = sorted(f for f in os.listdir(carpeta) if f.startswith(marca))
        if not reps:
            raise SystemExit("✗ no hay respaldos de este parche que restaurar")
        shutil.copy2(os.path.join(carpeta, reps[-1]), args.destino)
        print(f"✓ restaurado desde {reps[-1]}")
        return

    original = open(args.destino).read()
    if SELLO in original:
        print(f"✓ {args.destino} ya está parcheado, no se hace nada (idempotente)")
        return

    faltan = [n for n, a, _ in PARCHES if original.count(a) != 1]
    if faltan:
        raise SystemExit("✗ anclajes ausentes o ambiguos, el trainer cambió: "
                         + ", ".join(faltan) + "\n  aborto sin escribir nada.")

    nuevo = original
    for _, ancla, rep in PARCHES:
        nuevo = nuevo.replace(ancla, rep, 1)

    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tmp:
        tmp.write(nuevo)
        rt = tmp.name
    try:
        py_compile.compile(rt, doraise=True, cfile=rt + "c")
    except py_compile.PyCompileError as e:
        raise SystemExit(f"✗ el resultado no compila, no se escribe nada:\n{e}")
    finally:
        for f in (rt, rt + "c"):
            if os.path.exists(f):
                os.unlink(f)

    print("".join(difflib.unified_diff(
        original.splitlines(True), nuevo.splitlines(True),
        fromfile="antes", tofile="después", n=3)))

    if not args.aplicar:
        print("\n(DRY-RUN: nada se escribió. Agrega --aplicar)")
        return

    respaldo = f"{args.destino}.bak_ckpt_{datetime.date.today().isoformat()}"
    if not os.path.exists(respaldo):
        shutil.copy2(args.destino, respaldo)
        print(f"\n✓ respaldo -> {respaldo}")
    with open(args.destino, "w") as fh:
        fh.write(nuevo)
    print(f"✓ parcheado {args.destino}")
    print("\nAHORA regenera el trainer parcial:")
    print("  python3 ~/higia/shared/tools/apply_partial_patch.py --force \\")
    print("      --src ~/higia/shared/train/SFT_stage1_v3.py \\")
    print("      --dst ~/higia/shared/train/SFT_stage1_partial.py")


if __name__ == "__main__":
    main()
