# ============================================================
#  entorno.sh — variables comunes a todas las colas de evaluación.
#  Se carga con:  source tools/entorno.sh
#
#  LA CACHE DE vLLM VA EN /data, NO EN ~
#  vLLM compila kernels con inductor y los cachea. Por defecto en
#  ~/.cache/vllm, que esta en `/` (193G, compartido con el sistema). Esa cache
#  crecio hasta 89G y lleno el disco al 99%: a partir de ahi TODA corrida nueva
#  moria en el arranque con
#      OSError: [Errno 28] No space left on device
#  y —esto es lo peligroso— el fallo era silencioso desde fuera. Los shards
#  escribian su .jsonl vacio, el `cat` de la cola los concatenaba sin error, el
#  script imprimia su marcador FIN_* y el waiter lo daba por bueno. Se perdieron
#  tres colas enteras (ner_tb, los pasos 4-5 de v7, y variantes5) antes de que
#  alguien mirara el contenido de los ficheros.
#
#  Regla del cluster: /data para lo pesado, / se llena.
# ============================================================
VENV=/home/nvidia/eunacom_eval/.venv
# $VENV/bin TIENE que ir en el PATH: vLLM invoca `ninja` como EJECUTABLE.
export PATH="$VENV/bin:$PATH"
export HF_HOME=/data/hf_cache
export VLLM_CACHE_ROOT=/data/cache/vllm
export TRITON_CACHE_DIR=/data/cache/triton
export TORCHINDUCTOR_CACHE_DIR=/data/cache/inductor
mkdir -p "$VLLM_CACHE_ROOT" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"

# aborta si queda poco sitio: mas vale no arrancar que producir ficheros vacios
_libre=$(df --output=avail -BG / | tail -1 | tr -dc '0-9')
if [ "${_libre:-0}" -lt 15 ]; then
  echo "✗ solo quedan ${_libre}G libres en / — limpia antes de correr" >&2
  exit 1
fi
