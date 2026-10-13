#!/usr/bin/env bash
# ================================================================
# exp5_run.sh — Experimento 5: logit lens trilingüe en 6 checkpoints.
# Todo está fijado en exp5_config.yaml; este script no decide nada:
# verifica, espera, corre y aborta si algo no calza.
#
#   uso:  exp5_run.sh            (en cada Spark; corre los modelos con nodo == hostname)
#   espera: ~/higia_runs/exp4/salida/cola_<nodo>.fin  (fin del exp. 4 en ESTE nodo)
#   por modelo (reanudable, salta lo completo):
#     gen   exp5_lens.py gen   -> out/<id>/gen.jsonl, predictions_greedy.json
#     lens  exp5_lens.py lens  -> out/<id>/greedy/*.pkl.gz, veredicto.npz
#     probe probe_layerwise.py -> out/<id>/probe_out/<id>/{per_question.csv,probe_arrays.npz}
#   al final, SOLO en spark-60c3: espera a spark-cfea, trae sus out/ y corre
#     exp5_tabla.py -> ~/higia_runs/exp5/exp5_tabla.md + bitacora_exp5_borrador.md
#
#   estado: ~/higia_runs/exp5/estado_<host>.log · fin: ~/higia_runs/exp5/FIN_<host>
#   matar:  kill $(cat ~/higia_runs/exp5/exp5_run_<host>.pid); pkill -f "[e]xp5_lens.py"
#           (y comprobar que no quede un VLLM::EngineCore huérfano: pgrep -fa "[V]LLM::EngineCore")
# ================================================================
set -uo pipefail
export PATH=$HOME/venvs/higia/bin:$PATH        # vLLM invoca ninja
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=$HOME/venvs/higia/bin/python
X=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); U=$(dirname "$X"); R=$(dirname "$U")
CFG=$X/exp5_config.yaml
W=$HOME/higia_runs/exp5; OUT=$W/out; I=$W/insumos
HOST=$(hostname); PEER=192.168.100.10
mkdir -p "$OUT"; echo $$ > "$W/exp5_run_${HOST}.pid"
LOG=$W/estado_${HOST}.log
log() { echo "[$(date -Is)] $*" | tee -a "$LOG"; }
fail() { log "✗ $*"; echo "FALLO $(date -Is) $*" > "$W/FIN_${HOST}"; exit 1; }
cfg() { $PY -I -c "import yaml,sys,os;c=yaml.safe_load(open('$CFG'));$1"; }

# ---------------- preflight: nada corre si un hash no calza ----------------
log "exp5_run.sh en $HOST · config $(sha256sum $CFG | cut -c1-16)"
cfg "
import hashlib
R='$R'
for f,h in c['codigo']['sha256'].items():
    g=hashlib.sha256(open(os.path.join(R,f),'rb').read()).hexdigest()
    assert g==h, f'{f}: {g} != {h}'
for f,v in c['insumos'].items():
    if f=='dir': continue
    g=hashlib.sha256(open(os.path.join('$I',f),'rb').read()).hexdigest()
    assert g==v['sha256'], f'{f}: {g} != {v[\"sha256\"]}'
print('codigo e insumos OK')" >> "$LOG" 2>&1 || fail "hash de código o insumos no calza (ver $LOG)"
MODELOS=$(cfg "print(' '.join(m['id'] for m in c['modelos'] if m['nodo']=='$HOST'))")
[ -n "$MODELOS" ] || fail "ningún modelo asignado a $HOST"
log "modelos en $HOST: $MODELOS"
for m in $MODELOS; do
  read -r ruta fam ccfg cpes <<< "$(cfg "m=[x for x in c['modelos'] if x['id']=='$m'][0];print(os.path.expanduser(m['ruta']),m['familia'],m['config_sha256'],m['pesos_sha256'])")"
  [ "$(sha256sum $ruta/config.json | cut -c1-64)" = "$ccfg" ] || fail "$m: config.json no calza"
  [ "$(cat $(ls $ruta/*.safetensors | sort) | sha256sum | cut -c1-64)" = "$cpes" ] || fail "$m: pesos no calzan"
  log "  $m: hashes OK ($ruta)"
done

# ---------------- dependencia: fin del exp. 4 en este nodo ----------------
nodo=$([ "$HOST" = spark-60c3 ] && echo octopus || echo pegasus)
log "esperando ~/higia_runs/exp4/salida/cola_${nodo}.fin"
until [ -f "$HOME/higia_runs/exp4/salida/cola_${nodo}.fin" ]; do sleep 120; done
log "exp. 4 terminado en $HOST"

libre() { for _ in $(seq 1 60); do pgrep -f "[V]LLM::EngineCore" >/dev/null || return 0; sleep 10; done; return 1; }
lineas() { [ -f "$1" ] && wc -l < "$1" || echo 0; }

for m in $MODELOS; do
  read -r ruta fam <<< "$(cfg "m=[x for x in c['modelos'] if x['id']=='$m'][0];print(os.path.expanduser(m['ruta']),m['familia'])")"
  D=$OUT/$m; mkdir -p "$D"
  A="--modelo $ruta --questions $I/questions_${fam}.json --targets $I/targets_${fam}.json --out $D"
  if [ "$(lineas $D/gen.jsonl)" -ne 1229 ]; then
    libre || fail "$m: EngineCore vivo antes de gen"
    log "$m · gen"; $PY -I $X/exp5_lens.py gen $A > $D/gen.log 2>&1 || fail "$m: gen falló ($D/gen.log)"
    [ "$(lineas $D/gen.jsonl)" -eq 1229 ] || fail "$m: gen.jsonl con $(lineas $D/gen.jsonl) líneas"
    log "$m · $(grep '>>> gen' $D/gen.log)"
  fi
  libre || fail "$m: EngineCore vivo antes de lens"
  npk=$(ls $D/greedy/*_gen.pkl.gz 2>/dev/null | wc -l)
  if [ "$npk" -ne 1229 ] || [ ! -f $D/veredicto.npz ]; then
    log "$m · lens (hay $npk pkl)"; $PY -I $X/exp5_lens.py lens $A > $D/lens.log 2>&1 || fail "$m: lens falló ($D/lens.log)"
    npk=$(ls $D/greedy/*_gen.pkl.gz | wc -l); [ "$npk" -eq 1229 ] || fail "$m: $npk/1229 pkl"
    log "$m · $(grep '>>> lens' $D/lens.log)"
  fi
  if [ "$(lineas $D/probe_out/$m/per_question.csv)" -ne 1230 ]; then
    log "$m · probe"
    $PY -I $U/probe_layerwise.py --hf_repo $ruta --model_id $m --questions_file $I/questions_${fam}.json \
      --targets_file $I/targets_${fam}.json --pkl_dir $D/greedy --output_dir $D/probe_out --max_subwords 1 \
      --predictions_file $D/predictions_greedy.json --skip_out_lang > $D/probe.log 2>&1 || fail "$m: probe falló ($D/probe.log)"
    [ "$(lineas $D/probe_out/$m/per_question.csv)" -eq 1230 ] || fail "$m: per_question.csv incompleto"
  fi
  log "$m · completo"
done
echo "OK $(date -Is) $MODELOS" > "$W/FIN_${HOST}"
log "FIN de los modelos de $HOST"

# ---------------- cierre (solo spark-60c3) ----------------
if [ "$HOST" = spark-60c3 ]; then
  log "esperando a spark-cfea"
  until ssh -o BatchMode=yes $PEER 'cat ~/higia_runs/exp5/FIN_spark-cfea 2>/dev/null' < /dev/null | grep -q .; do sleep 300; done
  st=$(ssh -o BatchMode=yes $PEER 'cat ~/higia_runs/exp5/FIN_spark-cfea' < /dev/null)
  case "$st" in OK*) ;; *) fail "spark-cfea terminó con: $st" ;; esac
  for m in $(cfg "print(' '.join(m['id'] for m in c['modelos'] if m['nodo']=='spark-cfea'))"); do
    rsync -a --exclude 'greedy/' $PEER:higia_runs/exp5/out/$m/ $OUT/$m/ || fail "rsync $m"
  done
  $PY -I $X/exp5_tabla.py --config $CFG --out_dir $OUT --dest $W > $W/tabla.log 2>&1 || fail "exp5_tabla.py falló ($W/tabla.log)"
  log "exp5_tabla.md y bitacora_exp5_borrador.md listos en $W"
  echo "OK $(date -Is) tabla" >> "$W/FIN_${HOST}"
fi
