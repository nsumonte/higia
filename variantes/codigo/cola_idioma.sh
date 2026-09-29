#!/usr/bin/env bash
# ============================================================
#  cola_idioma.sh — el coste del idioma, bien medido, detras de la generacion.
#
#  POR QUE NO SIRVIO EL PRIMER INTENTO (M2)
#  El base razona en ingles y NO obedece "Razona en español." puesta al final
#  del turno de usuario: medido, 103 de 103 seguian en ingles, con la misma
#  accuracy (0.8350 vs 0.8350) y la misma longitud (1680 vs 1671 palabras).
#  M2 no midio el coste del idioma, midio la obediencia — y salio cero.
#
#  QUE HACE ESTE
#  Prefill DENTRO del canal: el prompt termina en "<think>\n" y se le pega una
#  frase de apertura. El modelo continua en el idioma en que ya esta
#  escribiendo, asi que el idioma queda forzado por construccion y no por
#  obediencia. Es el mismo principio que funciono con la inyeccion de "Espera".
#
#  LAS DOS RAMAS VAN PREFILLEADAS
#  Comparar "ingles natural" contra "español con apertura inyectada" mezclaria
#  el efecto del idioma con el de haber puesto una frase. Las dos llevan
#  apertura de longitud parecida y lo unico que cambia es el idioma.
#
#  PARAMETROS, con lo aprendido de M1
#  200 preguntas y max_new=4096: M1 demostro que 8192 no cambia nada (497/500
#  letras identicas) y triplica el tiempo. 200 bastan para un efecto de varios
#  puntos.
#
#  Uso:  nohup bash tools/cola_idioma.sh > logs/cola_idioma.log 2>&1 &
# ============================================================
set -u
cd /home/nvidia/eunacom_variantes
source ~/higia-uq/.venv/bin/activate
export HF_HOME=/data/hf_cache

GENLOG=logs/cola_generacion.log
# La espera tiene que reconocer TODAS las salidas de la fase anterior, no solo
# la feliz. La primera version solo buscaba "cola de generacion terminada" y
# "el smoke fallo", y la generacion aborto por un tercer camino
# ("el smoke acepto 0/32"), asi que este waiter se quedo esperando para
# siempre con las 8 GPUs libres. Si no puedes enumerar las salidas con
# seguridad, ensancha el patron: ruido de mas es mejor que un bloqueo.
FIN='cola de generacion terminada|el smoke fallo|el smoke acepto|no vale la pena'
echo "== esperando a que termine la generacion de CoT =="
until [ -f "$GENLOG" ] && grep -qE "$FIN" "$GENLOG" 2>/dev/null; do
  sleep 60
done
if ! grep -q "cola de generacion terminada" "$GENLOG" 2>/dev/null; then
  echo "⚠ la generacion NO termino bien; sigo igual con el experimento de idioma,"
  echo "  que no depende de ella."
fi
echo "== generacion terminada · $(date) =="
sleep 90   # margen para que vLLM suelte la VRAM

for TAG in en es; do
  echo
  echo "######################################################################"
  echo "# rama $TAG · prefill del canal de razonamiento"
  echo "######################################################################"
  RESPONSE_FORMAT=native MAX_NEW=4096 SUBSET="pre${TAG}" CONDICIONES=original \
    bash tools/eval_variantes.sh "base_pre${TAG}" Qwen/Qwen3.5-9B
done

echo
echo "######################################################################"
echo "# comparacion apareada"
echo "######################################################################"
python3 tools/comparar_par.py \
  --a eval_out/preen/base_preen__original.jsonl \
  --b eval_out/prees/base_prees__original.jsonl \
  --etiquetas "razona en INGLES" "razona en ESPANOL"

echo
echo "==== cola de idioma terminada · $(date) ===="
