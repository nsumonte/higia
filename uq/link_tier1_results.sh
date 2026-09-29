#!/usr/bin/env bash
# ================================================================
# link_tier1_results.sh — enlaza los resultados de run_queue_tier1.sh dentro de
# models/<slug>/{uq,interp}/.
#
# Gemelo de link_v4_results.sh. Los pkls pesan decenas de GB y viven en /data;
# en / no caben (193 G, se llena). Por eso van por symlink, igual que ckpt y data.
#
# Uso:  bash link_tier1_results.sh          (idempotente: no sobrescribe)
# ================================================================
set -uo pipefail
BASE="${BASE:-/data/higia_uq_tier1}"
M=/home/nvidia/higia/models
LOG=/home/nvidia/higia/MIGRATION_LOG.md

# mid -> slug.  Los cuatro ultimos son carpetas NUEVAS: no existian antes del Tier 1.
MAP=(
  "qwen_v1_canon|qwen35-9b_v1_canonico_1ep"
  "llama_v4_1ep|llama31-8b_v4_1ep"
  "llama_v4_top25|llama31-8b_v4_top25_1ep"
  "qwen_v4_top10|qwen35-9b_v4_top10_1ep"
  "qwen_v4_top50|qwen35-9b_v4_top50_1ep"
)

lnk() { # destino_apuntado ruta_link etiqueta
  local t=$1 l=$2 tag=$3
  [ -e "$t" ] || { echo "  — $tag: no existe todavía ($t)"; return 0; }
  if [ -e "$l" ] || [ -L "$l" ]; then echo "  = $tag: ya estaba"; return 0; fi
  mkdir -p "$(dirname "$l")"
  ln -s "$t" "$l"
  if readlink -e "$l" >/dev/null; then
    echo "  + $tag -> $t"
    echo "| $(date '+%F %T') | ln -s | \`$t\` | \`${l#/home/nvidia/}\` |" >> "$LOG"
  else
    echo "  ✗ $tag: symlink roto"; rm -f "$l"
  fi
}

for spec in "${MAP[@]}"; do
  IFS='|' read -r mid slug <<< "$spec"
  echo "── $slug  (mid=$mid)"
  mkdir -p "$M/$slug/uq" "$M/$slug/interp"
  lnk "$BASE/results_gen/$mid"            "$M/$slug/uq/results_gen"    "uq/results_gen"
  lnk "$BASE/uq_out/$mid.csv"             "$M/$slug/uq/uq_metrics.csv" "uq/uq_metrics.csv"
  lnk "$BASE/probe_out/$mid"              "$M/$slug/interp/probe_out"  "interp/probe_out"
  lnk "$BASE/logs/${mid}_probe.log"       "$M/$slug/interp/probe.log"  "interp/probe.log"
done
echo
echo "Listo. Verificación:"
echo "  find /home/nvidia/higia/models -type l ! -exec test -e {} \\; -print   # symlinks roto(s)"
