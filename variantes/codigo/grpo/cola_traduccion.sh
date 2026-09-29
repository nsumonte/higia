#!/usr/bin/env bash
# ============================================================
#  cola_traduccion.sh — traduce los cinco conjuntos EN PARALELO.
#
#    pool   um_textbook + um_evol        (~6 000 items al pool de RL)
#    arnes  medqa + medbullets + medxpertqa  (sustituto de CareQA)
#
#  PARALELO, y lo que lo hace seguro no es la suerte:
#
#  1. Limitador POR MODELO compartido dentro de cada proceso (`--intervalo`),
#     mas el cortacircuitos que deja de llamar a un modelo tras 8 fallos
#     seguidos. Sin eso, un proveedor throttled quema 60 s de reintentos por
#     llamada y arrastra la corrida entera (medido: el pool paso de 0.4
#     llamadas/s a pararse).
#  2. Los estados TRANSITORIOS (indeterminada, malformada) se REINTENTAN al
#     reanudar; solo ok/local/infiel/no_parseable son definitivos. Asi lo que
#     se pierda por 429 al subir la concurrencia lo recupera la segunda
#     pasada, en vez de desaparecer del conjunto sin avisar.
#  3. La cache de llamadas es por dataset, asi que los cinco procesos no se
#     pisan escribiendo el mismo fichero.
#
#  Se lanza una SEGUNDA PASADA automatica al final: barata (la cache cubre
#  todo lo hecho) y recoge los transitorios.
#
#  Uso:  nohup bash grpo/cola_traduccion.sh > /data/grpo/logs/traduccion.log 2>&1 &
#        HILOS=16 bash grpo/cola_traduccion.sh     # para ajustar
# ============================================================
set -uo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export HF_HOME=/data/hf_cache
export PATH="/home/nvidia/eunacom_eval/.venv/bin:$PATH"
export TOKENIZERS_PARALLELISM=false
mkdir -p /data/grpo/logs /data/grpo/traduccion
: "${OPENROUTER_API_KEY:?falta OPENROUTER_API_KEY en el entorno}"

# Presupuesto TOTAL de concurrencia, repartido entre los cinco. Lo que limita
# no es cada proceso sino la cuenta de OpenRouter: subir hilos por dataset y
# ademas correr cinco a la vez multiplica, no suma.
HILOS="${HILOS:-10}"
INTERVALO="${INTERVALO:-0.10}"

lanza() {
  # OJO: las tres asignaciones van en lineas SEPARADAS a proposito. En bash,
  # `local a="$1" b="...${a}..."` expande TODA la linea antes de asignar nada,
  # asi que ${a} sale vacio y con `set -u` aborta. Fue exactamente lo que mato
  # la primera version en paralelo: "line 43: ds: unbound variable".
  local ds="$1"
  local n="$2"
  local log="/data/grpo/logs/trad_${ds}.log"
  local extra=""
  [ "$n" -gt 0 ] && extra="--n $n"
  ( python3 grpo/translate_bench.py --dataset "$ds" $extra \
      --hilos "$HILOS" --intervalo "$INTERVALO" \
      2>&1 | grep -v "FutureWarning\|warnings.warn\|examples/s\|Downloading\|Generating\|Filter\|Resolving" \
      > "$log" ) &
  echo "  lanzado $ds (log: $log)  pid $!"
}

pasada() {
  echo ""; echo "########## PASADA $1 ##########  $(date +%H:%M:%S)"
  lanza um_textbook 4000
  lanza um_evol     4000
  lanza medqa       0
  lanza medbullets  0
  lanza medxpertqa  0
  wait
  echo "---- pasada $1 terminada  $(date +%H:%M:%S)"
  python3 - <<'EOF'
import json,glob,collections
print("  estado por conjunto:")
for f in sorted(glob.glob("/data/grpo/traduccion/*.auditoria.jsonl")):
    c=collections.Counter(json.loads(l)["estado"] for l in open(f) if l.strip())
    n=sum(c.values()); trans=c.get("indeterminada",0)+c.get("malformada",0)
    print(f"    {f.split('/')[-1][:-16]:14s} n={n:>5}  ok={c.get('ok',0):>5} "
          f"({c.get('ok',0)/max(1,n):5.1%})  transitorios={trans}")
EOF
}

pasada 1
# la segunda recoge lo que se cayo por 429; casi todo sale de cache
pasada 2

echo ""; echo "=== RESUMEN ==="
for f in data/mcq_um_textbook_es.json data/mcq_um_evol_es.json \
         prompts/medqa_es_original_formatted.json \
         prompts/medbullets_es_original_formatted.json \
         prompts/medxpertqa_es_original_formatted.json; do
  if [ -s "$f" ]; then
    printf "  %-52s %s items\n" "$f" "$(python3 -c "import json;print(len(json.load(open('$f'))))")"
  else
    printf "  %-52s (no generado)\n" "$f"
  fi
done
echo "FIN_TRADUCCION"
