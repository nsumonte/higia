#!/usr/bin/env python3
"""
patch_metricas_wandb.py — métricas de wandb que faltaban, y un grad_norm real.
==============================================================================
Parchea el trainer CANÓNICO `~/higia/shared/train/SFT_stage1_v3.py`. Después hay
que regenerar el parcial:

    python3 ~/higia/shared/tools/apply_partial_patch.py \
        --src ~/higia/shared/train/SFT_stage1_v3.py \
        --dst ~/higia/shared/train/SFT_stage1_partial.py

Idempotente, verifica anclajes, compila antes de escribir, respaldo fechado.
DRY-RUN por defecto.

QUÉ AGREGA
----------
* `train/ppl`   perplejidad = exp(loss). Es la métrica de grado de ajuste al
                train; con LR alto y varias épocas es donde se ve la
                over-memorization antes que en la loss.
* `train/nll`   alias explícito de la loss. En este trainer la loss YA es la
                NLL media por token (cross-entropy de HF con labels), así que
                es el mismo número con el nombre que corresponde.
* `train/tokens_seen`  acumulado de tokens supervisados vistos. Es el eje
                natural para comparar corridas de distinta duración.
* `train/ppl_epoch` y `train/loss_epoch`: media por época, para ver el salto
                entre épocas sin el ruido del paso a paso.

QUÉ ARREGLA
-----------
`train/grad_norm` estaba MAL medido. El bloque de logging corre después del
`optimizer.zero_grad()`, así que:

  * en los pasos de logging que coinciden con un paso del optimizer, los
    gradientes ya están en cero y el valor registrado es 0. Con
    log_every=10 y gradient_accumulation_steps=120 eso pasa en los pasos
    120, 240, 360... es decir uno de cada doce puntos de la curva.
  * en el resto, mide la norma de gradientes PARCIALMENTE acumulados (unos
    pocos micro-batches), no la del batch efectivo de 3840.

El parche captura la norma en el momento del paso del optimizer, que es la
única que significa algo: la del batch efectivo completo, antes del clip.
Con DeepSpeed la entrega el motor (`get_global_grad_norm`); sin DeepSpeed, el
valor de retorno de `accelerator.clip_grad_norm_`. Se registra además
`train/grad_norm_clipped` para saber si el clip está activo.
"""
import argparse
import datetime
import difflib
import os
import py_compile
import shutil
import tempfile

DESTINO = os.path.expanduser("~/higia/shared/train/SFT_stage1_v3.py")
SELLO = "# [METRICAS wandb]"

# ---------------------------------------------------------------- bloque 1
# contadores nuevos, junto a la inicialización de global_step
ANCLA_INIT = "    use_manual_clip = (ds_plugin is None)"
NUEVO_INIT = '''    use_manual_clip = (ds_plugin is None)

    # [METRICAS wandb] estado para el grad_norm real y el acumulado de tokens.
    # `ultimo_grad_norm` se rellena en el paso del optimizer, que es el unico
    # momento en que la norma corresponde al batch efectivo completo.
    ultimo_grad_norm = float("nan")
    ultimo_grad_clip = 0.0
    tokens_vistos = 0
    suma_loss_epoca = 0.0
    n_loss_epoca = 0'''

# ---------------------------------------------------------------- bloque 2
# capturar la norma verdadera en el paso del optimizer
ANCLA_STEP = '''            if (global_step + 1) % accelerator.gradient_accumulation_steps == 0:
                if use_manual_clip and args.max_grad_norm > 0:
                    accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()'''
NUEVO_STEP = '''            if (global_step + 1) % accelerator.gradient_accumulation_steps == 0:
                # [METRICAS wandb] la norma del batch efectivo, ANTES del clip.
                # Fuera de aqui los gradientes estan parcialmente acumulados o
                # ya en cero, y el numero no significa nada.
                if use_manual_clip and args.max_grad_norm > 0:
                    _gn = accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                    try:
                        ultimo_grad_norm = float(_gn)
                    except (TypeError, ValueError):
                        pass
                else:
                    try:
                        _eng = getattr(accelerator, "deepspeed_engine_wrapped", None)
                        _eng = getattr(_eng, "engine", None) or model
                        _gn = _eng.get_global_grad_norm()
                        if _gn is not None:
                            ultimo_grad_norm = float(_gn)
                    except Exception:
                        pass   # nunca romper el entrenamiento por una metrica
                if args.max_grad_norm > 0 and ultimo_grad_norm == ultimo_grad_norm:
                    ultimo_grad_clip = 1.0 if ultimo_grad_norm > args.max_grad_norm else 0.0
                optimizer.step()'''

# ---------------------------------------------------------------- bloque 3
# acumular tokens y loss por época en cada micro-batch
ANCLA_ACUM = """            metric(output.logits, labels, loss)
            acc, train_loss = metric.get_metric()"""
NUEVO_ACUM = """            metric(output.logits, labels, loss)
            acc, train_loss = metric.get_metric()

            # [METRICAS wandb] tokens SUPERVISADOS (label != -100), que son los
            # que el modelo aprende a emitir; no los del padding ni del prompt.
            with torch.no_grad():
                tokens_vistos += int((labels != -100).sum().item())
            suma_loss_epoca += float(loss.detach().item())
            n_loss_epoca += 1"""

# ---------------------------------------------------------------- bloque 4
# reemplazar el calculo erroneo del grad_norm
ANCLA_GN = """                total_norm = 0.0
                for p in model.parameters():
                    if p.grad is not None:
                        total_norm += p.grad.data.float().norm(2).item() ** 2
                grad_norm = total_norm ** 0.5"""
NUEVO_GN = """                # [METRICAS wandb] se usa la norma capturada en el paso del
                # optimizer. Recalcularla aqui daba 0 en los pasos de logging que
                # caen justo despues del zero_grad (con log_every=10 y accum=120,
                # uno de cada doce puntos), y en el resto media gradientes
                # parcialmente acumulados en vez del batch efectivo.
                grad_norm = ultimo_grad_norm"""

# ---------------------------------------------------------------- bloque 5
# metricas nuevas en el wandb.log
ANCLA_LOG = '''                wandb.log({
                    "train/loss": train_loss,
                    "train/accuracy": acc,'''
NUEVO_LOG = '''                # [METRICAS wandb] la loss de HF con labels ya es la NLL media
                # por token, asi que train/nll es el mismo numero con el nombre
                # correcto, y la perplejidad es su exponencial.
                _ppl = math.exp(min(train_loss, 20.0))
                wandb.log({
                    "train/loss": train_loss,
                    "train/nll": train_loss,
                    "train/ppl": _ppl,
                    "train/tokens_seen": tokens_vistos,
                    "train/grad_norm_clipped": ultimo_grad_clip,
                    "train/accuracy": acc,'''

# ---------------------------------------------------------------- bloque 6
# resumen por epoca
ANCLA_EPOCA = """        accelerator.wait_for_everyone()
        save_checkpoint(epoch, batch_cnt, global_step, is_intermediate=False)"""
NUEVO_EPOCA = """        # [METRICAS wandb] media de la epoca, para ver el salto entre epocas
        # sin el ruido del paso a paso. Es donde se nota la memorizacion.
        if accelerator.is_main_process and n_loss_epoca > 0:
            _le = suma_loss_epoca / n_loss_epoca
            wandb.log({
                "train/loss_epoch": _le,
                "train/ppl_epoch": math.exp(min(_le, 20.0)),
                "train/epoch_done": epoch,
                "train/tokens_seen": tokens_vistos,
            }, step=global_step)
            accelerator.print(
                f"  [epoca {epoch}] loss media={_le:.4f}  ppl={math.exp(min(_le,20.0)):.3f}  "
                f"tokens supervisados acumulados={tokens_vistos:,}")
        suma_loss_epoca = 0.0
        n_loss_epoca = 0

        accelerator.wait_for_everyone()
        save_checkpoint(epoch, batch_cnt, global_step, is_intermediate=False)"""

PARCHES = [
    ("contadores de estado", ANCLA_INIT, NUEVO_INIT),
    ("grad_norm en el paso del optimizer", ANCLA_STEP, NUEVO_STEP),
    ("acumulado de tokens y loss", ANCLA_ACUM, NUEVO_ACUM),
    ("reemplazo del grad_norm erroneo", ANCLA_GN, NUEVO_GN),
    ("metricas nuevas en wandb.log", ANCLA_LOG, NUEVO_LOG),
    ("resumen por epoca", ANCLA_EPOCA, NUEVO_EPOCA),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--destino", default=DESTINO)
    ap.add_argument("--aplicar", action="store_true")
    ap.add_argument("--revertir", action="store_true")
    args = ap.parse_args()

    if not os.path.isfile(args.destino):
        raise SystemExit(f"✗ no existe {args.destino}")

    carpeta = os.path.dirname(args.destino)
    base = os.path.basename(args.destino)

    if args.revertir:
        reps = sorted(f for f in os.listdir(carpeta)
                      if f.startswith(base + ".bak_metricas_"))
        if not reps:
            raise SystemExit("✗ no hay respaldos de este parche que restaurar")
        shutil.copy2(os.path.join(carpeta, reps[-1]), args.destino)
        print(f"✓ restaurado desde {reps[-1]}")
        print("  ahora regenera el parcial:  python3 ~/higia/shared/tools/apply_partial_patch.py "
              "--src ~/higia/shared/train/SFT_stage1_v3.py "
              "--dst ~/higia/shared/train/SFT_stage1_partial.py")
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

    # math hace falta para la perplejidad
    if "\nimport math" not in nuevo and "import math\n" not in nuevo:
        nuevo = nuevo.replace("import wandb", "import math\nimport wandb", 1)

    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tmp:
        tmp.write(nuevo)
        rt = tmp.name
    try:
        py_compile.compile(rt, doraise=True, cfile=rt + "c")
    except py_compile.PyCompileError as e:
        os.unlink(rt)
        raise SystemExit(f"✗ el resultado no compila, no se escribe nada:\n{e}")
    finally:
        for f in (rt, rt + "c"):
            if os.path.exists(f):
                os.unlink(f)

    diff = list(difflib.unified_diff(original.splitlines(True), nuevo.splitlines(True),
                                     fromfile="antes", tofile="después", n=2))
    print("".join(diff))
    nuevas = sum(1 for l in diff if l.startswith("+") and not l.startswith("+++"))
    print(f"--- {len(PARCHES)} bloques, {nuevas} líneas nuevas")

    if not args.aplicar:
        print("\n(DRY-RUN: nada se escribió. Agrega --aplicar)")
        return

    respaldo = f"{args.destino}.bak_metricas_{datetime.date.today().isoformat()}"
    if not os.path.exists(respaldo):
        shutil.copy2(args.destino, respaldo)
        print(f"\n✓ respaldo -> {respaldo}")
    with open(args.destino, "w") as fh:
        fh.write(nuevo)
    print(f"✓ parcheado {args.destino}")
    print("\nAHORA regenera el trainer parcial (es un artefacto, no se edita a mano):")
    print("  python3 ~/higia/shared/tools/apply_partial_patch.py \\")
    print("      --src ~/higia/shared/train/SFT_stage1_v3.py \\")
    print("      --dst ~/higia/shared/train/SFT_stage1_partial.py")


if __name__ == "__main__":
    main()
