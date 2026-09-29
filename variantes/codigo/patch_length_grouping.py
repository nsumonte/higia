#!/usr/bin/env python3
"""
patch_length_grouping.py — agrupa por longitud para no pagar padding.
=====================================================================
POR QUE ESTO Y NO PACKING

El packing (concatenar ejemplos hasta llenar la secuencia) NO es aplicable a
Qwen3.5. Su config declara:

    layer_types: [linear_attention, linear_attention, linear_attention,
                  full_attention, ...]     full_attention_interval: 4

24 de 32 capas son atencion LINEAL. En una capa recurrente el estado se arrastra
a lo largo de la secuencia y una mascara de atencion no puede resetearlo: haria
falta reset de estado por documento dentro del kernel. Concatenar ejemplos sin
eso filtra informacion entre documentos en 3 de cada 4 capas — un bug de
corrección silencioso, no una perdida de rendimiento.

CUANTO SE GANA, MEDIDO
El collator ya hace padding al maximo del BATCH (no a max_seq_len), asi que el
desperdicio real no era el 85% que se suponia:

    bsz/gpu=2   aleatorio 31.4%  ->  agrupado 2.9%
    bsz/gpu=4   aleatorio 49.8%  ->  agrupado 4.4%
    bsz/gpu=8   aleatorio 61.9%  ->  agrupado 5.1%

O sea ~1.45x en la config actual, y ademas hace viable subir el batch por GPU
sin que el padding se dispare.

COMO
Tras `curriculum_order`, los ejemplos se reordenan: se parten en ventanas de
`ventana` batches, dentro de cada ventana se ordenan por longitud estimada, y
LUEGO se baraja el orden de los batches resultantes. Los dos pasos importan:

  - ordenar dentro de una ventana, y no globalmente, evita que la composicion
    del batch quede correlacionada con el tipo de registro (todos los MCQ
    juntos, todo PubMed junto), que cambiaria las estadisticas del gradiente;
  - barajar los batches evita que la epoca empiece por los cortos y termine por
    los largos, que es un curriculum de longitud no intencionado.

La longitud se estima por CARACTERES, no tokenizando: tokenizar 176 000
registros por epoca costaria mas que el padding que se ahorra, y para ordenar
solo hace falta el orden relativo.

Idempotente, verifica anclajes, compila antes de escribir, deja respaldo.

Uso:
  python3 tools/patch_length_grouping.py            # dry-run
  python3 tools/patch_length_grouping.py --aplicar
"""
import argparse
import datetime
import os
import py_compile
import shutil
import tempfile

DEST = "/home/nvidia/higia/shared/train/SFT_stage1_v3.py"

ANCLA_FN = """def curriculum_order(data, shuffle_within=True, seed=42, verbose=True):"""

NUEVO_FN = '''def agrupar_por_longitud(data, bsz_global, ventana=50, seed=42, verbose=True):
    """[LENGTH GROUPING] Reordena para que cada batch tenga longitudes parecidas.

    El collator hace padding al maximo del batch, asi que juntar un ejemplo de
    3000 tokens con uno de 200 desperdicia 2800. Medido sobre el corpus v7 con
    bsz/gpu=2: 31.4% de padding con orden aleatorio, 2.9% agrupando.

    No es packing: los ejemplos siguen separados. El packing no se puede usar
    aqui porque 24 de las 32 capas de Qwen3.5 son atencion lineal y su estado
    recurrente no se puede resetear con una mascara.

    La longitud se estima por caracteres: tokenizar el corpus entero en cada
    epoca costaria mas que el padding ahorrado, y para ordenar basta el orden
    relativo.
    """
    import random as _r
    if bsz_global <= 1 or len(data) < bsz_global * 2:
        return data
    rng = _r.Random(seed)

    def _largo(da):
        return (len(da.get("Pregunta") or "")
                + len(da.get("Razonamiento_Complejo") or "")
                + len(da.get("Respuesta") or ""))

    paso = bsz_global * ventana
    batches = []
    for i in range(0, len(data), paso):
        trozo = sorted(data[i:i + paso], key=_largo)
        for j in range(0, len(trozo), bsz_global):
            batches.append(trozo[j:j + bsz_global])
    # barajar el ORDEN de los batches: si no, la epoca iria de corto a largo,
    # que es un curriculum de longitud que nadie pidio
    rng.shuffle(batches)
    fuera = [da for b in batches for da in b]
    if verbose:
        import statistics as _s
        def _pad(bs):
            t = p = 0
            for b in bs:
                mx = max(_largo(x) for x in b)
                t += mx * len(b); p += mx * len(b) - sum(_largo(x) for x in b)
            return p / t if t else 0
        orig = [data[i:i + bsz_global] for i in range(0, len(data) - bsz_global + 1, bsz_global)]
        print(f"    [length-grouping] batch global={bsz_global} ventana={ventana} "
              f"| padding estimado {_pad(orig):.1%} -> {_pad(batches):.1%}")
    return fuera


def curriculum_order(data, shuffle_within=True, seed=42, verbose=True):'''

ANCLA_USO = """        train_dataset.set_data(ordered)"""

NUEVO_USO = """        # [LENGTH GROUPING] el batch GLOBAL es bsz/gpu x num_processes: los
        # batches se reparten round-robin entre procesos, asi que hay que
        # agrupar a esa granularidad para que cada GPU reciba uno homogeneo.
        if getattr(args, "length_grouping", 1):
            ordered = agrupar_por_longitud(
                ordered,
                args.train_bsz_per_gpu * accelerator.num_processes,
                ventana=getattr(args, "lg_ventana", 50),
                seed=args.seed + epoch,
                verbose=accelerator.is_main_process,
            )
        train_dataset.set_data(ordered)"""

ANCLA_FLAG = """    parser.add_argument("--weight_decay", default=0.1, type=float)"""
NUEVO_FLAG = """    parser.add_argument(
        "--length_grouping", type=int, default=1,
        help="[LENGTH GROUPING] 1 = agrupa ejemplos de longitud parecida en el "
             "mismo batch. El collator hace padding al maximo del batch, asi "
             "que esto baja el desperdicio de 31%% a 3%% (bsz/gpu=2). 0 lo apaga.")
    parser.add_argument(
        "--lg_ventana", type=int, default=50,
        help="[LENGTH GROUPING] batches por ventana de ordenacion. Mas grande "
             "= menos padding pero mas correlacion entre composicion del batch "
             "y tipo de registro.")
    parser.add_argument("--weight_decay", default=0.1, type=float)"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dst", default=DEST)
    ap.add_argument("--aplicar", action="store_true")
    args = ap.parse_args()

    s = open(args.dst).read()
    if "[LENGTH GROUPING]" in s:
        print("✓ ya aplicado (idempotente)")
        return
    for nombre, a in [("funcion curriculum_order", ANCLA_FN),
                      ("uso en build_epoch_dataloader", ANCLA_USO),
                      ("flag weight_decay", ANCLA_FLAG)]:
        if s.count(a) != 1:
            raise SystemExit(f"✗ anclaje '{nombre}' aparece {s.count(a)} veces, "
                             "no 1. Aborto sin escribir nada.")
    nuevo = s.replace(ANCLA_FN, NUEVO_FN, 1)
    nuevo = nuevo.replace(ANCLA_USO, NUEVO_USO, 1)
    nuevo = nuevo.replace(ANCLA_FLAG, NUEVO_FLAG, 1)

    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as t:
        t.write(nuevo)
        p = t.name
    try:
        py_compile.compile(p, doraise=True, cfile=p + "c")
    except py_compile.PyCompileError as e:
        raise SystemExit(f"✗ no compila:\n{e}")
    finally:
        for f in (p, p + "c"):
            if os.path.exists(f):
                os.unlink(f)

    print("--- 3 bloques (funcion, uso, flags)")
    if not args.aplicar:
        print("(DRY-RUN: nada escrito. Agrega --aplicar)")
        return
    bak = f"{args.dst}.bak_lengthgroup_{datetime.date.today()}"
    shutil.copy2(args.dst, bak)
    open(args.dst, "w").write(nuevo)
    print(f"✓ aplicado · respaldo en {bak}")
    print("  REGENERA el trainer parcial (es un artefacto).")


if __name__ == "__main__":
    main()
