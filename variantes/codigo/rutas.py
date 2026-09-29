#!/usr/bin/env python3
"""
rutas.py — resuelve las rutas del proyecto desde la ubicación de tools/.
========================================================================
Todos los scripts de este directorio importan de aquí, de modo que
funcionan igual se los invoque desde la raíz del proyecto, desde tools/ o
con ruta absoluta. Nada depende del directorio de trabajo.
"""
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
RAIZ = TOOLS.parent

DATA = RAIZ / "data"
REVISION = RAIZ / "revision"
PROMPTS = RAIZ / "prompts"
EVAL_OUT = RAIZ / "eval_out"
LOGS = RAIZ / "logs"

# archivos de datos con nombre estable
ENTRADA = DATA / "preguntas_eunacom_variantes.jsonl"          # el archivo tal como llegó
NOTO_DISTRACTOR = DATA / "variantes_noto_distractor.jsonl"     # condición de control generada
V2 = DATA / "preguntas_eunacom_variantes_v2.jsonl"             # intermedio: revisión aplicada
V3 = DATA / "preguntas_eunacom_variantes_v3.jsonl"             # CANÓNICO: revisado y arreglado
PARCHES = DATA / "parches_counterfactual.json"

REV_CRUDA = REVISION / "revision_counterfactual.jsonl"         # 1228 veredictos de la revisión
REV_FINAL = REVISION / "revision_counterfactual_final.jsonl"   # estado tras los arreglos

# las seis condiciones del diseño, en el orden en que conviene reportarlas
CONDICIONES = [
    "original",
    "shuffle",
    "paraphrase",
    "noto",
    "noto_distractor",
    "counterfactual",
]
