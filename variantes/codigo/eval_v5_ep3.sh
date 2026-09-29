#!/usr/bin/env bash
# eval del checkpoint FINAL de v5 sobre el subconjunto diagnostico.
#
# max_new=4096, no 1536. Con 1536 el 16/16 de la sonda salio truncado
# (finished=0.000, 10 de 16 imparseables): v5 razona 1000-2100 tokens porque se
# entreno sobre CoT de ~1000 mas respuesta de ~520. Con 6144 las 4 de la sonda
# cerraron solas (stop=eos), asi que 4096 cubre con margen y cuesta menos.
#
# El subconjunto `dificiles` (469) son las preguntas donde falla ALGUNO de
# base / top25 / full v4, mas 100 de control de las que aciertan todos. Los
# baselines salen por qid de las corridas de 1229; no se regenera nada.
set -u
cd /home/nvidia/eunacom_variantes
source ~/higia-uq/.venv/bin/activate
export HF_HOME=/data/hf_cache
CK=/data/higia_train/ckpts/higia_qwen3.5_9b_v5_full_3ep_native/checkpoint-2-23376/tfmr
RESPONSE_FORMAT=native MAX_NEW=4096 SUBSET=dificiles CONDICIONES=original \
  bash tools/eval_variantes.sh v5_full_ep3 "$CK"
echo
echo "### resultado por clase de pregunta"
python3 tools/comparar_merges.py --merges v5_full_ep3
echo
echo "==== eval v5 ep3 terminada · $(date) ===="
