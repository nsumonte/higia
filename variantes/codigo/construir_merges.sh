#!/usr/bin/env bash
# ============================================================
#  construir_merges.sh — arma los candidatos de checkpoint merging.
#
#  Solo se mezclan checkpoints del MISMO base (Qwen3.5-9B) y del MISMO formato
#  de respuesta (native). Mezclar un markdown con un native produciria un
#  modelo indeciso sobre donde termina el razonamiento, y el parser de eval
#  busca una marca concreta.
#
#  Por que estos cuatro, en este orden de expectativa:
#
#  wise50 / wise25   interpolacion base<->full (WiSE-FT). Es la unica que ataca
#                    directamente la clase REGRESION: mueve el modelo de vuelta
#                    hacia el base por la recta que los une. Con el base en
#                    0.8836 y el top25 en 0.8153, el punto medio tiene margen
#                    para ganar a los dos extremos.
#
#  soupep            promedio de las 3 epocas del full. Regularizacion barata;
#                    ataca la sobre-memorizacion, no la regresion.
#
#  ties              full + top25 sobre el base. Los dos task vectors son muy
#                    asimetricos: el del top25 es exactamente CERO en las capas
#                    0..23 y ~3x mas grande que el del full en las 24..31
#                    (medido: 12.52 vs 4.04 en la capa 24). Asi que la eleccion
#                    de signo la domina el top25 arriba y el full solo abajo.
#                    Es el mas especulativo de los cuatro.
#
#  Uso:  nohup bash tools/construir_merges.sh > logs/merges.log 2>&1 &
# ============================================================
set -u
cd /home/nvidia/eunacom_variantes
source ~/higia-uq/.venv/bin/activate

BASE=$(ls -d /data/hf_cache/hub/models--Qwen--Qwen3.5-9B/snapshots/*/ | head -1)
FULLD=/data/higia_train/ckpts/higia_qwen3.5_9b_v4_full_3ep_native
TOPD=/data/higia_train/ckpts/higia_qwen3.5_9b_v4_top25_3ep_native
FULL=$FULLD/checkpoint-2-11103/tfmr
TOP=$TOPD/checkpoint-2-11103/tfmr
OUT=/data/higia_train/merges

fail() { echo "✗ $*" >&2; exit 1; }
for d in "$BASE" "$FULL" "$TOP" "$FULLD/checkpoint-0-3701/tfmr" "$FULLD/checkpoint-1-7402/tfmr"; do
  [ -d "$d" ] || fail "no existe $d"
done
LIBRE=$(df -BG --output=avail /data | tail -1 | tr -dc '0-9')
[ "$LIBRE" -ge 100 ] || fail "/data tiene ${LIBRE}G libres y hacen falta ~70G"
mkdir -p "$OUT"

echo "### 1/4 wise50 — 0.50 base + 0.50 full"
python3 tools/merge_ckpts.py --metodo promedio \
  --modelos "$BASE:0.5" "$FULL:0.5" --donante "$FULL" \
  --salida "$OUT/wise50" --force

echo; echo "### 2/4 wise25 — 0.25 base + 0.75 full"
python3 tools/merge_ckpts.py --metodo promedio \
  --modelos "$BASE:0.25" "$FULL:0.75" --donante "$FULL" \
  --salida "$OUT/wise25" --force

echo; echo "### 3/4 soupep — promedio de las 3 epocas del full"
python3 tools/merge_ckpts.py --metodo promedio \
  --modelos "$FULLD/checkpoint-0-3701/tfmr" "$FULLD/checkpoint-1-7402/tfmr" "$FULL" \
  --donante "$FULL" --salida "$OUT/soupep" --force

echo; echo "### 4/4 ties — full + top25 sobre el base"
python3 tools/merge_ckpts.py --metodo ties --base "$BASE" \
  --modelos "$FULL" "$TOP" --lam 1.0 --top_k 0.2 \
  --donante "$FULL" --salida "$OUT/ties" --force

echo; echo "==== merges construidos · $(date) ===="
du -sh "$OUT"/*
