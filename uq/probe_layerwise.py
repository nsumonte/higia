#!/usr/bin/env python3
"""
probe_layerwise.py — Sondas por capa estilo Wendler et al. (Do Llamas work in English?)
========================================================================================

Para modelos que generan CADENA DE RAZONAMIENTO (CoT), donde la respuesta no es un único
token determinista sino que se construye a lo largo del texto. Evita el promedio sobre
toda la generación; lee POSICIONES concretas con el logit lens plano (final_norm + lm_head,
idéntico a tu logit_lens.py).

DOS HECHOS QUE EL SCRIPT ASUME EXPLÍCITAMENTE (porque ocurren en tus datos):
  - El razonamiento NO siempre viene en "Paso N": puede ser lista numerada, secciones con
    ':' o prosa corrida. Por eso la segmentación es una CASCADA adaptativa con fallback a
    cuantiles de tokens, que siempre funciona.
  - El modelo NO siempre acierta. Por eso se extrae la letra que el modelo REALMENTE elige
    y se rastrea P(elegida) además de P(correcta), separando la agregación entre aciertos
    y errores. Así se ve, p.ej., el caso en que el razonamiento aleja de la correcta.

Sondas:
  SONDA 1  cristalización sin razonar (checkpoint 0 de la Sonda 2).
  SONDA 2  razonamiento truncado × profundidad: mapa 2D capa × progreso del razonamiento,
           con P(elegida) y margen contra el mejor rival; separado aciertos/errores.
  SONDA 3  espacio conceptual trilingüe P(es)/P(en)/P(zh) por capa en tokens médicos.
           Reutiliza arrays de los .pkl.gz (sin GPU) o recalcula con --recompute_trilingual.

REQUISITOS
  - logit_lens.py accesible (mismo dir o --logit_lens_dir).
  - .pkl.gz de la corrida previa ({qid}_gen.pkl.gz).
  - questions_file (para 'options' y 'correct_letter').
  - Opcional: --predictions_file qid->letra elegida (si ya parseaste las predicciones,
    es más fiable que el parser de texto interno).

USO (todo, con modelo):
  CUDA_VISIBLE_DEVICES=0 python probe_layerwise.py \
      --hf_repo nsumonte/higia-qwen3.5-9b-medical-es \
      --model_id qwen_v1 \
      --questions_file ./data/questions_mcq_qwen_formatted.json \
      --targets_file   ./data/targets_trilingual.json \
      --pkl_dir        ./results_gen_maxsub1/qwen_v1 \
      --output_dir     ./probe_out

SOLO SONDA 3, SIN GPU:
  python probe_layerwise.py --model_id qwen_v1 --only_trilingual \
      --questions_file ./data/questions_mcq_qwen_formatted.json \
      --pkl_dir ./results_gen_maxsub1/qwen_v1 --output_dir ./probe_out
"""

import argparse
import gzip
import json
import logging
import os
import pickle
import re
import sys
import gc
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

logger = logging.getLogger("probe")
logging.basicConfig(format="%(asctime)s - %(levelname)s - %(message)s", level=logging.INFO)


# ============================================================
#   Importa funciones del pipeline original (misma metodología)
# ============================================================

def import_logit_lens(extra_dir: Optional[str]):
    here = Path(__file__).resolve().parent
    for d in [extra_dir, str(here), "."]:
        if d and d not in sys.path:
            sys.path.insert(0, d)
    import logit_lens as LL  # noqa: E402
    return LL


# ============================================================
#   Segmentación del razonamiento (cascada adaptativa)
# ============================================================

# "Paso N" / "Etapa N" / "Step N" es específico: se detecta esté o no a inicio de línea.
STEP_RE = re.compile(r"(?i)\b(?:paso|etapa|step)\s*\d+\s*[:.\-)]")
# Lista numerada: a inicio de línea o tras fin de oración (sirve con texto aplanado).
NUMLIST_RE = re.compile(r"(?i)(?:^|(?<=\n)|(?<=\.\s)|(?<=\)\s)|(?<=:\s))\**\s*\d+\s*[.)]\s")
HEADER_RE = re.compile(
    r"(?i)(?:^|(?<=\n)|(?<=\.\s))\**\s*"
    r"(an[aá]lisis|raz+onamiento|interpretaci[oó]n|evaluaci[oó]n|"
    r"conclusi[oó]n|justificaci[oó]n|discusi[oó]n|hallazgos)\b[^\n]*?[:.]"
)
PARA_RE = re.compile(r"\n\s*\n")
SENT_RE = re.compile(r"(?<=[.!?])\s+")

# Marcadores que introducen la respuesta final (para truncar antes de la letra dicha).
ANSWER_CUE_RE = re.compile(
    r"(?i)("
    r"alternativa\s+(?:a\s+escoger|seleccionada|correcta|elegida|m[aá]s\s+\w+)"
    r"|la\s+alternativa\s+que\s+escoger[ií]a"
    r"|la\s+alternativa\s+m[aá]s\s+\w+"
    r"|respuesta\s+(?:final|correcta)"
    r"|la\s+respuesta\s+(?:correcta\s+)?es"
    r"|la\s+opci[oó]n\s+(?:correcta|m[aá]s\s+\w+|elegida|que\s+(?:mejor|escoger[ií]a))"
    r"|corresponde\s+a\s+la\s+opci[oó]n"
    r"|por\s+lo\s+tanto,?\s+la\s+(?:opci[oó]n|alternativa|respuesta)"
    r")"
)
# Letra cerca de una palabra-señal (último match gana: la conclusión va al final).
LETTER_NEAR_CUE_RE = re.compile(
    r"(?i)(?:alternativa|opci[oó]n|respuesta|letra|escoger[ií]a|corresponde|tanto)"
    r"[^.\n]{0,45}?\(?\s*(?:la\s+)?([a-e])\b"
)
LETTER_PAREN_RE = re.compile(r"(?<![A-Za-z])\(?([a-e])\)")


def _token_char_starts(gen_ids: List[int], decode_one) -> List[int]:
    starts, off = [], 0
    for tid in gen_ids:
        starts.append(off)
        off += len(decode_one([tid]))
    return starts


def extract_chosen_letter(text: str, letters: List[str]) -> Tuple[Optional[str], int]:
    """
    Devuelve (letra_elegida_por_el_modelo, char_de_truncamiento).
    No asume que sea la correcta. Estrategia: la mención más tardía cerca de una
    palabra-señal; fallback a la última '(x)'. char_de_truncamiento = inicio del
    marcador de respuesta final (para no incluir la letra explícita en la Sonda 2).
    """
    letset = set(letters)
    cands: List[Tuple[int, str]] = []
    for m in LETTER_NEAR_CUE_RE.finditer(text):
        if m.group(1).lower() in letset:
            cands.append((m.start(1), m.group(1).lower()))
    for m in LETTER_PAREN_RE.finditer(text):
        if m.group(1).lower() in letset:
            cands.append((m.start(1), m.group(1).lower()))
    chosen = None
    letter_char = None
    if cands:
        cands.sort(key=lambda x: x[0])
        chosen = cands[-1][1]
        letter_char = cands[-1][0]   # char de la ÚLTIMA letra (= veredicto)

    cue_pos = None
    for m in ANSWER_CUE_RE.finditer(text):
        cue_pos = m.start()
    if cue_pos is None:
        cue_pos = letter_char if letter_char is not None else len(text)
    return chosen, cue_pos, letter_char


def _segments_by(regex, text: str) -> List[int]:
    return [m.start() for m in regex.finditer(text)]


def find_checkpoints(gen_ids, decode_one, n_fallback, letters) -> Dict:
    """
    Cascada de segmentadores; se queda con el primero que da >=2 segmentos antes del
    marcador de respuesta. Devuelve dict con checkpoints en tokens, etc.
    """
    text = decode_one(gen_ids)
    starts = _token_char_starts(gen_ids, decode_one)
    n_tok = len(gen_ids)

    def char_to_tok(ch: int) -> int:
        c = 0
        for i, s in enumerate(starts):
            if s < ch:
                c = i + 1
            else:
                break
        return min(c, n_tok)

    chosen_letter, answer_char, letter_char = extract_chosen_letter(text, letters)
    answer_tok = char_to_tok(answer_char)
    if answer_tok <= 0:
        answer_tok = n_tok

    # token que CUBRE la letra del veredicto (último token cuyo inicio <= letter_char)
    verdict_tok = None
    if letter_char is not None:
        vt = 0
        for i, s in enumerate(starts):
            if s <= letter_char:
                vt = i
            else:
                break
        verdict_tok = vt

    # Cascada: Paso N -> lista numerada -> headers -> párrafos -> oraciones -> cuantiles
    boundaries = None
    method = None
    for name, regex in [("paso", STEP_RE), ("numlist", NUMLIST_RE),
                        ("header", HEADER_RE), ("parrafo", PARA_RE)]:
        marks = [c for c in _segments_by(regex, text) if c < answer_char]
        if len(marks) >= 2:
            boundaries, method = marks, name
            break

    cps, labels = [0], ["sin_razonamiento"]
    if boundaries is not None:
        # frontera de cada segmento = inicio del siguiente (o el marcador de respuesta)
        ends = boundaries[1:] + [answer_char]
        for k, b in enumerate(ends, start=1):
            cps.append(max(0, min(char_to_tok(b), answer_tok)))
            labels.append(f"{method}_{k}")
    else:
        # fallback robusto: oraciones agrupadas, o cuantiles puros
        sent_marks = [c for c in _segments_by(SENT_RE, text) if c < answer_char]
        if len(sent_marks) >= n_fallback:
            picks = np.linspace(0, len(sent_marks) - 1, n_fallback).round().astype(int)
            for k, idx in enumerate(picks, start=1):
                cps.append(max(0, min(char_to_tok(sent_marks[idx]), answer_tok)))
                labels.append(f"oracion_{k}")
            method = "oraciones"
        else:
            for frac in np.linspace(0, 1, n_fallback)[1:]:
                cps.append(int(round(frac * answer_tok)))
                labels.append(f"frac_{frac:.2f}")
            method = "cuantiles"

    # dedup + monotonía
    seen, out_cp, out_lab, last = set(), [], [], -1
    for c, lab in zip(cps, labels):
        c = max(c, last)
        if c not in seen:
            seen.add(c); out_cp.append(c); out_lab.append(lab); last = c

    return {
        "cps": out_cp, "labels": out_lab, "answer_tok": answer_tok,
        "chosen_letter": chosen_letter, "method": method,
        "verdict_tok": verdict_tok,
    }


# ============================================================
#   IDs de letras (robusto a variantes de superficie)
# ============================================================

def build_letter_ids(tokenizer, letters: List[str]) -> Dict[str, List[int]]:
    out: Dict[str, set] = {l: set() for l in letters}
    for l in letters:
        for f in [l, l.upper(), " " + l, " " + l.upper(),
                  "(" + l, "(" + l.upper(), " (" + l, " (" + l.upper()]:
            ids = tokenizer.encode(f, add_special_tokens=False)
            if ids:
                out[l].add(ids[0])
    return {l: sorted(s) for l, s in out.items()}


# ============================================================
#   Logit lens en una posición
# ============================================================

def layerwise_letter_matrix(LL, model, input_ids, read_pos,
                            letter_ids, letters):
    """
    Devuelve P[num_layers, n_letters] (prob sumada por letra) leído en read_pos,
    con logit lens plano. Solo materializa logits restringidos -> barato en memoria.
    """
    import torch
    import torch.nn.functional as F
    final_norm = LL._get_final_norm(model)
    lm_head = model.lm_head
    dev = lm_head.weight.device
    all_ids = sorted({i for l in letters for i in letter_ids[l]})
    id_index = {tid: j for j, tid in enumerate(all_ids)}
    idx_t = torch.tensor(all_ids, dtype=torch.long, device=dev)

    with torch.no_grad():
        out = model(input_ids.to(dev), output_hidden_states=True, return_dict=True)
        hs = out.hidden_states
        num_layers = len(hs)
        P = np.zeros((num_layers, len(letters)), np.float32)
        for L in range(num_layers):
            h = hs[L][0, read_pos, :].to(dev)
            logits = lm_head(final_norm(h).to(lm_head.weight.dtype)).float()
            probs = F.softmax(logits, dim=-1)[idx_t].cpu().numpy()
            for li, l in enumerate(letters):
                P[L, li] = probs[[id_index[t] for t in letter_ids[l]]].sum() if letter_ids[l] else 0.0
        del out, hs
    return P, num_layers


def curve_for(P, letters, target):
    """De P[num_layers,n_letters] saca P(target) y margen vs mejor rival, por capa."""
    if target not in letters:
        n = P.shape[0]
        return np.full(n, np.nan), np.full(n, np.nan)
    ti = letters.index(target)
    p_t = P[:, ti].astype(np.float64)
    if P.shape[1] > 1:
        others = np.delete(P, ti, axis=1)
        p_best = others.max(axis=1)
    else:
        p_best = np.zeros_like(p_t)
    return p_t, p_t - p_best


# ============================================================
#   Sonda 3: trilingüe en tokens médicos
# ============================================================

def find_verdict_letter_index(gen_ids, answer_tok, chosen, letter_ids):
    """Índice del token donde el modelo emite SU letra final (1ª aparición tras el
    marcador de respuesta; fallback: última aparición en toda la generación)."""
    if not chosen or chosen not in letter_ids:
        return None
    ids = set(letter_ids[chosen])
    for i in range(min(answer_tok, len(gen_ids)), len(gen_ids)):
        if gen_ids[i] in ids:
            return i
    last = None
    for i, t in enumerate(gen_ids):
        if t in ids:
            last = i
    return last


def trilingual_from_pkl(pkl: Dict, allowed_terms=None) -> Optional[Dict]:
    need = ["p_es_target", "p_en_target", "p_zh_target", "medical_tokens", "num_layers"]
    if not all(k in pkl for k in need):
        return None
    med = pkl["medical_tokens"]
    pos = [i for i, m in enumerate(med)
           if m is not None and (allowed_terms is None or m.split(":", 1)[1] in allowed_terms)]
    if not pos:
        return None
    return {
        "num_layers": int(pkl["num_layers"]),
        "langs": [med[i].split(":", 1)[0] for i in pos],
        "p_es": np.asarray(pkl["p_es_target"])[pos, :],
        "p_en": np.asarray(pkl["p_en_target"])[pos, :],
        "p_zh": np.asarray(pkl["p_zh_target"])[pos, :],
    }


def language_traj_from_pkl(pkl: Dict, allowed_terms=None) -> Optional[Dict]:
    """Trayectoria de idioma por capa en posiciones de tokens médicos, leyendo campos
    YA calculados por logit_lens.py (sin GPU):
      - pareada:  pair_score_mean = log P(es) − log P(en)
                  zh_score_mean  = log P(es) − log P(zh)
      - langID top-k: p_es_langid / p_en_langid / p_zh_langid
    Estas SÍ son sensibles en capas intermedias (a diferencia del set-based)."""
    need = ["medical_tokens", "num_layers", "pair_score_mean", "zh_score_mean",
            "p_es_langid", "p_en_langid", "p_zh_langid"]
    if not all(k in pkl for k in need):
        return None
    med = pkl["medical_tokens"]
    pos = [i for i, m in enumerate(med)
           if m is not None and (allowed_terms is None or m.split(":", 1)[1] in allowed_terms)]
    if not pos:
        return None
    return {
        "num_layers": int(pkl["num_layers"]),
        "langs": [med[i].split(":", 1)[0] for i in pos],
        "pair_es_en": np.asarray(pkl["pair_score_mean"])[pos, :],
        "pair_es_zh": np.asarray(pkl["zh_score_mean"])[pos, :],
        "baseline": (np.asarray(pkl["baseline_score_mean"])[pos, :]
                     if "baseline_score_mean" in pkl else None),
        "lang_es": np.asarray(pkl["p_es_langid"])[pos, :],
        "lang_en": np.asarray(pkl["p_en_langid"])[pos, :],
        "lang_zh": np.asarray(pkl["p_zh_langid"])[pos, :],
    }


def trilingual_recompute(LL, model, tokenizer, prompt, gen_ids, targets_info, allowed_terms=None):
    import torch
    inputs = tokenizer(prompt, return_tensors="pt")
    prompt_len = inputs["input_ids"].shape[1]
    full = torch.cat([inputs["input_ids"][0],
                      torch.tensor(gen_ids, dtype=torch.long)]).unsqueeze(0)
    res = LL.compute_logit_lens_per_position(
        model=model, tokenizer=tokenizer, full_input_ids=full, prompt_len=prompt_len,
        targets_info=targets_info, baseline_pair_ids=None, lid=None, top_k=1)
    if res is None:
        return None
    med = LL.detect_medical_tokens(gen_ids, targets_info)
    pos = [i for i, m in enumerate(med)
           if m is not None and (allowed_terms is None or m.split(":", 1)[1] in allowed_terms)]
    if not pos:
        return None
    return {"num_layers": res["num_layers"],
            "langs": [med[i].split(":", 1)[0] for i in pos],
            "p_es": res["p_es_target"][pos, :], "p_en": res["p_en_target"][pos, :],
            "p_zh": res["p_zh_target"][pos, :]}


# ============================================================
#   Agregación
# ============================================================

def interp_to_grid(y, n_src, grid):
    y = np.asarray(y, np.float64)
    if n_src <= 1:
        return np.full_like(grid, y[0] if len(y) else np.nan, dtype=np.float64)
    return np.interp(grid, np.linspace(0, 1, n_src), y)


def nan_bootstrap_ci(mat, n_boot=400, seed=0):
    rng = np.random.default_rng(seed)
    n = mat.shape[0]
    mean = np.nanmean(mat, axis=0) if n else np.full(mat.shape[1], np.nan)
    if n < 5:
        return mean, np.full_like(mean, np.nan), np.full_like(mean, np.nan)
    boots = np.empty((n_boot, mat.shape[1]))
    for b in range(n_boot):
        boots[b] = np.nanmean(mat[rng.integers(0, n, n)], axis=0)
    return mean, np.nanpercentile(boots, 2.5, axis=0), np.nanpercentile(boots, 97.5, axis=0)


def agg_curves(list_of_vecs, grid):
    if not list_of_vecs:
        return (np.full(len(grid), np.nan),) * 3
    M = np.vstack([interp_to_grid(v, len(v), grid) for v in list_of_vecs])
    return nan_bootstrap_ci(M)


# ============================================================
#   MAIN
# ============================================================

def classify_output_language(pkl, lid) -> Dict:
    """Idioma REAL del texto generado (langID sobre los tokens emitidos, no por
    coincidencia con el diccionario). Separa la sección de respuesta final.
    Devuelve también el conteo por diccionario (n_med_*) para contrastar la
    inflación por cognados."""
    toks = pkl.get("gen_tokens_str") or []
    sections = pkl.get("sections") or []
    med = pkl.get("medical_tokens") or []
    rec = {
        "n_med_es": sum(1 for m in med if m and m.startswith("es:")),
        "n_med_en": sum(1 for m in med if m and m.startswith("en:")),
        "n_med_zh": sum(1 for m in med if m and m.startswith("zh:")),
        "out_lang_full": None, "out_conf_full": None,
        "out_lang_final": None, "out_conf_final": None,
    }
    if lid is None or not toks:
        return rec
    text_full = "".join(toks)
    fin_idx = [i for i, s in enumerate(sections) if s == "final_response"]
    text_final = "".join(toks[i] for i in fin_idx) if fin_idx else text_full
    try:
        lf, cf = lid.classify(text_full)
        rec["out_lang_full"], rec["out_conf_full"] = lf, round(float(cf), 3)
        la, ca = lid.classify(text_final)
        rec["out_lang_final"], rec["out_conf_final"] = la, round(float(ca), 3)
    except Exception:
        pass
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_id", required=True)
    ap.add_argument("--questions_file", required=True)
    ap.add_argument("--pkl_dir", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--targets_file", default=None)
    ap.add_argument("--hf_repo", default=None)
    ap.add_argument("--predictions_file", default=None,
                    help="JSON/JSONL qid->letra elegida (sobreescribe el parser de texto)")
    ap.add_argument("--logit_lens_dir", default=None)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16"])
    ap.add_argument("--max_subwords", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--n_fallback_checkpoints", type=int, default=6)
    ap.add_argument("--elicit_suffix", default="\n\nRespuesta: (",
                    help="Sufijo NEUTRO para leer la letra. Evita palabras como 'correcta' "
                         "que sesgan la lectura hacia el gold. Acepta escapes (\\n).")
    ap.add_argument("--qwen_close_think", action="store_true")
    ap.add_argument("--only_trilingual", action="store_true")
    ap.add_argument("--medical_only", action="store_true",
                    help="Filtra a términos curados (category=='medical' en el targets_file); "
                         "excluye los 'medical_auto'. Requiere --targets_file.")
    ap.add_argument("--recompute_trilingual", action="store_true")
    ap.add_argument("--skip_out_lang", action="store_true",
                    help="No clasificar el idioma del texto generado (langID).")
    ap.add_argument("--layer_grid", type=int, default=41)
    ap.add_argument("--progress_grid", type=int, default=11)
    args = ap.parse_args()

    out_dir = Path(args.output_dir) / args.model_id
    out_dir.mkdir(parents=True, exist_ok=True)
    pkl_dir = Path(args.pkl_dir)
    if not pkl_dir.exists():
        raise SystemExit(f"No existe pkl_dir: {pkl_dir}")

    LL = import_logit_lens(args.logit_lens_dir)

    with open(args.questions_file, encoding="utf-8") as f:
        qmap = {q["question_id"]: q for q in json.load(f)}

    # medical_only: conjunto de términos curados (category == 'medical')
    allowed_terms = None
    if args.medical_only:
        if not args.targets_file or not Path(args.targets_file).exists():
            raise SystemExit("--medical_only requiere --targets_file existente.")
        with open(args.targets_file, encoding="utf-8") as f:
            raw_t = json.load(f)
        allowed_terms = set()
        for p in raw_t:
            if str(p.get("category", "medical")).strip() != "medical":
                continue
            for k in ("es", "en", "zh_primary"):
                if p.get(k):
                    allowed_terms.add(p[k])
            zt = p.get("zh") or []
            if isinstance(zt, str):
                zt = [zt]
            for z in zt:
                allowed_terms.add(z)
        logger.info(f"medical_only: {len(allowed_terms)} términos curados (category=medical)")

    preds = {}
    if args.predictions_file and Path(args.predictions_file).exists():
        raw = Path(args.predictions_file).read_text(encoding="utf-8").strip()
        try:
            preds = {k: str(v).strip().lower() for k, v in json.loads(raw).items()}
        except json.JSONDecodeError:
            for line in raw.splitlines():
                d = json.loads(line)
                preds[d.get("question_id") or d.get("qid")] = str(
                    d.get("predicted") or d.get("chosen") or "").strip().lower()
        logger.info(f"Predicciones externas: {len(preds)}")

    model = tokenizer = targets_info = None
    letter_ids: Dict[str, List[int]] = {}
    if not args.only_trilingual:
        if not args.hf_repo:
            raise SystemExit("--hf_repo requerido (o usa --only_trilingual).")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}[args.dtype]
        device_map = {"": 0} if torch.cuda.device_count() == 1 else "auto"
        logger.info(f"Cargando {args.hf_repo} ...")
        tokenizer = AutoTokenizer.from_pretrained(args.hf_repo, token=hf_token)
        model = AutoModelForCausalLM.from_pretrained(
            args.hf_repo, torch_dtype=dtype, device_map=device_map, token=hf_token)
        model.eval()
        if args.recompute_trilingual and args.targets_file:
            with open(args.targets_file, encoding="utf-8") as f:
                targets_info = LL.load_targets_as_token_ids(
                    json.load(f), tokenizer, max_subwords=args.max_subwords)

    # langID para clasificar el idioma REAL del texto generado
    lid_out = None
    if not args.skip_out_lang:
        try:
            lid_out = LL.LangID()
        except Exception as e:
            logger.warning(f"LangID no disponible ({e}); columnas out_lang vacías")

    # acumuladores
    tri_acc = {b: {"es": [], "en": [], "zh": []} for b in ("all", "es", "en")}
    # trayectoria de idioma (pareada + langID) en posiciones médicas
    lt_acc = {b: {"pair_es_en": [], "pair_es_zh": [], "baseline": [],
                  "lang_es": [], "lang_en": [], "lang_zh": []}
              for b in ("all", "es", "en")}
    # Sonda 2 por bucket de correctitud: matrices [n_cp, num_layers] de margen(elegida)
    s2 = {"correct": [], "incorrect": []}
    # cristalización (curvas [num_layers]) cp0 y cp_final, por bucket y por objetivo
    crys = {b: {"chosen_cp0": [], "chosen_fin": [], "correct_cp0": [], "correct_fin": []}
            for b in ("correct", "incorrect")}
    # Sonda 4: lectura en la posición natural del veredicto (sin sufijo)
    verdict = {b: {"correct": [], "chosen": []} for b in ("correct", "incorrect")}
    qrecords = []
    outlang_records = []   # idioma real del texto generado (siempre, por pregunta)

    pkls = sorted(pkl_dir.glob("*_gen.pkl.gz"))
    if args.limit:
        pkls = pkls[:args.limit]
    logger.info(f"{len(pkls)} pkl en {pkl_dir}")

    n_s2 = n_s3 = 0
    for pth in pkls:
        try:
            with gzip.open(pth, "rb") as fh:
                pkl = pickle.load(fh)
        except Exception as e:
            logger.warning(f"  [skip] {pth.name}: {e}")
            continue
        qid = pkl.get("qid")
        q = qmap.get(qid, {})
        correct = str(q.get("correct_letter") or pkl.get("correct_letter") or "").strip().lower()
        letters = sorted(q.get("options", {}).keys()) or list("abcde")

        # ---- idioma REAL del texto generado (siempre) ----
        ol = classify_output_language(pkl, lid_out)
        ol["qid"] = qid
        outlang_records.append(ol)

        # ---- Sonda 3 ----
        tri = None
        if args.recompute_trilingual and model is not None and targets_info is not None:
            tri = trilingual_recompute(LL, model, tokenizer, pkl["prompt"], pkl["gen_ids"],
                                       targets_info, allowed_terms)
        else:
            tri = trilingual_from_pkl(pkl, allowed_terms)
        if tri is not None:
            n_s3 += 1
            for j, lg in enumerate(tri["langs"]):
                for bucket in ("all", lg if lg in ("es", "en") else None):
                    if bucket is None:
                        continue
                    tri_acc[bucket]["es"].append(tri["p_es"][j])
                    tri_acc[bucket]["en"].append(tri["p_en"][j])
                    tri_acc[bucket]["zh"].append(tri["p_zh"][j])

        # ---- Trayectoria de idioma (pareada + langID) ----
        lt = language_traj_from_pkl(pkl, allowed_terms)
        if lt is not None:
            for j, lg in enumerate(lt["langs"]):
                for bucket in ("all", lg if lg in ("es", "en") else None):
                    if bucket is None:
                        continue
                    lt_acc[bucket]["pair_es_en"].append(lt["pair_es_en"][j])
                    lt_acc[bucket]["pair_es_zh"].append(lt["pair_es_zh"][j])
                    if lt["baseline"] is not None:
                        lt_acc[bucket]["baseline"].append(lt["baseline"][j])
                    lt_acc[bucket]["lang_es"].append(lt["lang_es"][j])
                    lt_acc[bucket]["lang_en"].append(lt["lang_en"][j])
                    lt_acc[bucket]["lang_zh"].append(lt["lang_zh"][j])

        if args.only_trilingual or model is None:
            continue

        import torch
        gen_ids = list(pkl["gen_ids"])
        decode_one = lambda ids: LL._decode_no_cleanup(tokenizer, ids)
        for extra in set(letters) - set(letter_ids):
            letter_ids.update(build_letter_ids(tokenizer, [extra]))

        ck = find_checkpoints(gen_ids, decode_one, args.n_fallback_checkpoints, letters)
        chosen = preds.get(qid) or ck["chosen_letter"]
        is_correct = (chosen is not None and correct and chosen == correct)
        bucket = "correct" if is_correct else "incorrect"

        suffix = args.elicit_suffix.encode().decode("unicode_escape")
        meta = pkl.get("section_meta", {}) or {}
        if args.qwen_close_think and not meta.get("had_think_close_marker", False):
            suffix = "\n</think>\n\n" + suffix.lstrip("\n")
        suffix_ids = tokenizer.encode(suffix, add_special_tokens=False)
        prompt_ids = tokenizer(pkl["prompt"], return_tensors="pt")["input_ids"][0]

        margin_chosen_rows, nlay = [], None
        pcorr_cp0 = pcorr_fin = pchosen_cp0 = pchosen_fin = None
        for ci, cp in enumerate(ck["cps"]):
            seq = torch.cat([prompt_ids,
                             torch.tensor(gen_ids[:cp], dtype=torch.long),
                             torch.tensor(suffix_ids, dtype=torch.long)]).unsqueeze(0)
            P, nlay = layerwise_letter_matrix(LL, model, seq, -1, letter_ids, letters)
            # margen de la letra elegida (si no hay elegida, usa la correcta)
            tgt = chosen or correct
            _, mg_ch = curve_for(P, letters, tgt) if tgt else (None, np.full(P.shape[0], np.nan))
            margin_chosen_rows.append(mg_ch)
            if ci == 0:
                pcorr_cp0, _ = curve_for(P, letters, correct) if correct else (np.full(P.shape[0], np.nan), None)
                pchosen_cp0, _ = curve_for(P, letters, chosen) if chosen else (np.full(P.shape[0], np.nan), None)
            if ci == len(ck["cps"]) - 1:
                pcorr_fin, _ = curve_for(P, letters, correct) if correct else (np.full(P.shape[0], np.nan), None)
                pchosen_fin, _ = curve_for(P, letters, chosen) if chosen else (np.full(P.shape[0], np.nan), None)

        s2[bucket].append(np.vstack(margin_chosen_rows))
        crys[bucket]["correct_cp0"].append(pcorr_cp0)
        crys[bucket]["correct_fin"].append(pcorr_fin)
        crys[bucket]["chosen_cp0"].append(pchosen_cp0)
        crys[bucket]["chosen_fin"].append(pchosen_fin)

        # ---- Sonda 4: posición natural del veredicto (sin sufijo, sin truncar) ----
        flip_layer = np.nan
        i_v = ck["verdict_tok"]
        if i_v is not None and 0 <= i_v < len(gen_ids):
            read_pos = len(prompt_ids) - 1 + i_v
            full = torch.cat([prompt_ids, torch.tensor(gen_ids, dtype=torch.long)]).unsqueeze(0)
            if 0 <= read_pos < full.shape[1] - 1:
                Pv, _ = layerwise_letter_matrix(LL, model, full, read_pos, letter_ids, letters)
                vcorr, _ = curve_for(Pv, letters, correct) if correct else (None, None)
                vchosen, _ = curve_for(Pv, letters, chosen)
                if vcorr is not None:
                    verdict[bucket]["correct"].append(vcorr)
                if vchosen is not None:
                    verdict[bucket]["chosen"].append(vchosen)
                # capa (norm.) donde la elegida supera por 1ª vez a la correcta
                if vcorr is not None and vchosen is not None and len(vchosen) > 1:
                    over = np.where(np.asarray(vchosen) > np.asarray(vcorr))[0]
                    if len(over):
                        flip_layer = float(over[0]) / (len(vchosen) - 1)

        qrecords.append({"qid": qid, "correct": correct, "chosen": chosen,
                         "is_correct": is_correct, "n_checkpoints": len(ck["cps"]),
                         "seg_method": ck["method"], "num_layers": nlay,
                         "verdict_flip_layer": flip_layer})
        n_s2 += 1
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        logger.info(f"  {qid}: seg={ck['method']} cps={len(ck['cps'])} "
                    f"chosen={chosen} correct={correct} -> {bucket}")

    logger.info(f"OK Sonda1/2: {n_s2} | OK Sonda3: {n_s3}")

    df_out = pd.DataFrame(outlang_records) if outlang_records else None
    if qrecords:
        dfq = pd.DataFrame(qrecords)
        if df_out is not None:
            dfq = dfq.merge(df_out, on="qid", how="left")
        dfq.to_csv(out_dir / "per_question.csv", index=False)
        acc = dfq["is_correct"].mean()
        logger.info(f"  accuracy(parseada)={acc:.3f} | "
                    f"correct={int(dfq.is_correct.sum())} incorrect={int((~dfq.is_correct).sum())}")
    elif df_out is not None:
        dfq = df_out
        dfq.to_csv(out_dir / "per_question.csv", index=False)

    # resumen del idioma de salida medido (langID) vs conteo por diccionario
    if df_out is not None and "out_lang_final" in df_out.columns:
        vc = df_out["out_lang_final"].value_counts(dropna=True).to_dict()
        tot_es, tot_en = int(df_out["n_med_es"].sum()), int(df_out["n_med_en"].sum())
        logger.info(f"  idioma de salida REAL (final, langID): {vc}")
        logger.info(f"  conteo por diccionario (cognados incluidos): "
                    f"n_med_es={tot_es} n_med_en={tot_en}")

    layer_grid = np.linspace(0, 1, args.layer_grid)
    prog_grid = np.linspace(0, 1, args.progress_grid)
    npz = {}

    if n_s3 > 0:
        _plot_trilingual(tri_acc, layer_grid, out_dir, args.model_id, npz)
        _plot_language_trajectory(lt_acc, layer_grid, out_dir, args.model_id, npz)
    if n_s2 > 0:
        _plot_crystallization(crys, layer_grid, out_dir, args.model_id, npz)
        _plot_heatmaps(s2, layer_grid, prog_grid, out_dir, args.model_id, npz)
        _plot_verdict(verdict, layer_grid, out_dir, args.model_id, npz)
    if npz:
        np.savez_compressed(out_dir / "probe_arrays.npz", **npz)
    logger.info(f"Listo -> {out_dir}")


# ============================================================
#   PLOTTING
# ============================================================

def _plot_trilingual(tri_acc, layer_grid, out_dir, model_id, npz):
    buckets = [(b, t) for b, t in [("all", "Todos los tokens médicos"),
                                   ("es", "Tokens médicos ES"),
                                   ("en", "Tokens médicos EN")] if tri_acc[b]["es"]]
    if not buckets:
        return
    fig, axes = plt.subplots(1, len(buckets), figsize=(5.2 * len(buckets), 4.6),
                             sharey=True, squeeze=False)
    axes = axes[0]
    colors = {"es": "#1D4ED8", "en": "#EF4444", "zh": "#16A34A"}
    for ax, (b, title) in zip(axes, buckets):
        for lang, lab in [("es", "P(es)"), ("en", "P(en)"), ("zh", "P(zh)")]:
            rows = tri_acc[b][lang]
            if not rows:
                continue
            mean, lo, hi = agg_curves(rows, layer_grid)
            ax.plot(layer_grid, mean, color=colors[lang], lw=2.2, label=lab)
            ax.fill_between(layer_grid, lo, hi, color=colors[lang], alpha=0.15)
            npz[f"tri_{b}_{lang}"] = mean
        ax.set_xlabel("Profundidad de capa (norm.)")
        ax.set_title(f"{title} (n={len(tri_acc[b]['es'])})", fontsize=10)
        ax.legend(frameon=False, fontsize=9); ax.grid(alpha=0.25)
    axes[0].set_ylabel("P set-based por capa (logit lens)")
    fig.suptitle(f"Sonda 3 — espacio conceptual trilingüe · {model_id}", fontsize=13, y=1.02)
    plt.tight_layout()
    for ext in ("png", "pdf"):
        plt.savefig(out_dir / f"sonda3_trilingual.{ext}", dpi=170, bbox_inches="tight")
    plt.close()
    logger.info("  fig sonda3_trilingual")


def _plot_crystallization(crys, layer_grid, out_dir, model_id, npz):
    def clean(rows):
        return [r for r in rows if r is not None]
    panels = [
        ("correct", "P(correcta)", "correct_cp0", "correct_fin"),
        ("incorrect", "P(correcta)", "correct_cp0", "correct_fin"),
        ("correct", "P(elegida)", "chosen_cp0", "chosen_fin"),
        ("incorrect", "P(elegida)", "chosen_cp0", "chosen_fin"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes = axes.ravel()
    for ax, (bucket, ylab, k0, kf) in zip(axes, panels):
        n = len(clean(crys[bucket][kf]))
        for rows, color, lab in [(crys[bucket][k0], "#9CA3AF", "Sin razonar"),
                                 (crys[bucket][kf], "#1D4ED8", "Razonamiento completo")]:
            mean, lo, hi = agg_curves(clean(rows), layer_grid)
            ax.plot(layer_grid, mean, color=color, lw=2.3, label=lab)
            ax.fill_between(layer_grid, lo, hi, color=color, alpha=0.15)
            npz[f"crys_{bucket}_{ylab[2:5]}_{lab[:4]}"] = mean
        ax.axhline(0, color="k", lw=0.6, ls="--")
        ax.set_xlabel("Profundidad de capa (norm.)"); ax.set_ylabel(ylab)
        ax.set_title(f"{ylab} · {'ACIERTOS' if bucket=='correct' else 'ERRORES'} (n={n})", fontsize=10)
        ax.legend(frameon=False, fontsize=8); ax.grid(alpha=0.25)
    fig.suptitle(f"Sonda 1 vs final — cristalización por capa · {model_id}", fontsize=13, y=1.01)
    plt.tight_layout()
    for ext in ("png", "pdf"):
        plt.savefig(out_dir / f"sonda1_crystallization.{ext}", dpi=170, bbox_inches="tight")
    plt.close()
    logger.info("  fig sonda1_crystallization")


def _plot_heatmaps(s2, layer_grid, prog_grid, out_dir, model_id, npz):
    def build(mats):
        grids = []
        for M in mats:
            n_cp, nlay = M.shape
            if n_cp < 2:
                continue
            li = np.vstack([interp_to_grid(M[c], nlay, layer_grid) for c in range(n_cp)])
            pi = np.empty((len(prog_grid), len(layer_grid)))
            for col in range(len(layer_grid)):
                pi[:, col] = interp_to_grid(li[:, col], n_cp, prog_grid)
            grids.append(pi)
        return np.nanmean(np.stack(grids), axis=0) if grids else None

    buckets = [("correct", "ACIERTOS"), ("incorrect", "ERRORES")]
    present = [(b, t, build(s2[b])) for b, t in buckets]
    present = [(b, t, H) for b, t, H in present if H is not None]
    if not present:
        return
    fig, axes = plt.subplots(1, len(present), figsize=(7 * len(present), 5), squeeze=False)
    axes = axes[0]
    vmax = max(np.nanmax(np.abs(H)) for _, _, H in present) or 1.0
    for ax, (b, t, H) in zip(axes, present):
        npz[f"heatmap_{b}"] = H
        im = ax.imshow(H, aspect="auto", origin="lower", cmap="RdBu_r",
                       vmin=-vmax, vmax=vmax,
                       extent=[layer_grid[0], layer_grid[-1], prog_grid[0], prog_grid[-1]])
        ax.set_xlabel("Profundidad de capa (norm.)")
        ax.set_ylabel("Progreso del razonamiento (0→1)")
        ax.set_title(f"{t} (n={len([m for m in s2[b] if m.shape[0]>=2])})", fontsize=10)
        fig.colorbar(im, ax=ax, label="margen P(elegida) − mejor rival")
    fig.suptitle(f"Sonda 2 — margen de la letra ELEGIDA: profundidad × razonamiento · {model_id}",
                 fontsize=12, y=1.02)
    plt.tight_layout()
    for ext in ("png", "pdf"):
        plt.savefig(out_dir / f"sonda2_heatmap.{ext}", dpi=170, bbox_inches="tight")
    plt.close()
    logger.info("  fig sonda2_heatmap")


def _plot_verdict(verdict, layer_grid, out_dir, model_id, npz):
    """Lectura en la posición natural del veredicto: P(correcta) vs P(elegida) por capa.
    En ERRORES revela a qué capa la letra (equivocada) que el modelo emite adelanta a la
    correcta — el 'flip' del veredicto."""
    buckets = [(b, t) for b, t in [("correct", "ACIERTOS"), ("incorrect", "ERRORES")]
               if verdict[b]["chosen"]]
    if not buckets:
        return
    fig, axes = plt.subplots(1, len(buckets), figsize=(6 * len(buckets), 4.6), squeeze=False)
    axes = axes[0]
    for ax, (b, t) in zip(axes, buckets):
        for key, color, lab in [("correct", "#16A34A", "P(correcta)"),
                                ("chosen", "#DC2626", "P(elegida)")]:
            rows = [r for r in verdict[b][key] if r is not None]
            if not rows:
                continue
            mean, lo, hi = agg_curves(rows, layer_grid)
            ax.plot(layer_grid, mean, color=color, lw=2.3, label=lab)
            ax.fill_between(layer_grid, lo, hi, color=color, alpha=0.15)
            npz[f"verdict_{b}_{key}"] = mean
        ax.set_xlabel("Profundidad de capa (norm.)")
        ax.set_ylabel("P en la posición del veredicto")
        ax.set_title(f"{t} (n={len(verdict[b]['chosen'])})", fontsize=10)
        ax.legend(frameon=False, fontsize=9)
        ax.grid(alpha=0.25)
    fig.suptitle(f"Sonda 4 — posición natural del veredicto: ¿cuándo se decide la letra? · {model_id}",
                 fontsize=12, y=1.02)
    plt.tight_layout()
    for ext in ("png", "pdf"):
        plt.savefig(out_dir / f"sonda4_verdict.{ext}", dpi=170, bbox_inches="tight")
    plt.close()
    logger.info("  fig sonda4_verdict")


def _plot_language_trajectory(lt_acc, layer_grid, out_dir, model_id, npz):
    """¿En qué idioma vive el concepto a cada profundidad? Dos vistas sensibles en
    capas intermedias (a diferencia del set-based de la Sonda 3):
      Col izq  — langID top-k: qué idioma domina la distribución por capa.
      Col der  — pareada: log P(es)−log P(en) (azul) y log P(es)−log P(zh) (verde).
                 >0 = español lidera el concepto; <0 = inglés/chino lidera.
    Filas: 'todos los tokens médicos' y 'tokens médicos ES' (donde el modelo acaba
    escribiendo español — el caso clave para '¿decide en inglés y traduce?')."""
    rows = [(b, t) for b, t in [("all", "Todos los tokens médicos"),
                                ("es", "Tokens médicos ES")] if lt_acc[b]["lang_es"]]
    if not rows:
        return
    colors = {"es": "#1D4ED8", "en": "#EF4444", "zh": "#16A34A"}
    fig, axes = plt.subplots(len(rows), 2, figsize=(13, 4.6 * len(rows)), squeeze=False)

    for r, (b, title) in enumerate(rows):
        n = len(lt_acc[b]["lang_es"])
        # --- izq: langID top-k ---
        axL = axes[r][0]
        for lang, lab in [("es", "P(es)"), ("en", "P(en)"), ("zh", "P(zh)")]:
            mean, lo, hi = agg_curves(lt_acc[b][f"lang_{lang}"], layer_grid)
            axL.plot(layer_grid, mean, color=colors[lang], lw=2.2, label=lab)
            axL.fill_between(layer_grid, lo, hi, color=colors[lang], alpha=0.15)
            npz[f"langid_{b}_{lang}"] = mean
        axL.set_ylabel(f"{title}\n(n={n})\n\nmasa langID top-k", fontsize=9)
        axL.set_title("¿Qué idioma domina la distribución?" if r == 0 else "", fontsize=10)
        axL.legend(frameon=False, fontsize=8)
        axL.grid(alpha=0.25)
        # --- der: pareada relativa ---
        axR = axes[r][1]
        for key, color, lab in [("pair_es_en", "#1D4ED8", "log P(es) − log P(en)"),
                                ("pair_es_zh", "#16A34A", "log P(es) − log P(zh)")]:
            mean, lo, hi = agg_curves(lt_acc[b][key], layer_grid)
            axR.plot(layer_grid, mean, color=color, lw=2.3, label=lab)
            axR.fill_between(layer_grid, lo, hi, color=color, alpha=0.15)
            npz[f"paired_{b}_{key}"] = mean
        if lt_acc[b]["baseline"]:
            bmean, _, _ = agg_curves(lt_acc[b]["baseline"], layer_grid)
            axR.plot(layer_grid, bmean, color="k", lw=1.2, ls=":",
                     label="baseline (pares aleatorios)")
            npz[f"paired_{b}_baseline"] = bmean
        axR.axhline(0, color="k", lw=0.8, ls="--")
        axR.set_title("Concepto: ¿español o inglés/chino?" if r == 0 else "", fontsize=10)
        axR.legend(frameon=False, fontsize=8)
        axR.grid(alpha=0.25)
        if r == len(rows) - 1:
            axL.set_xlabel("Profundidad de capa (norm.)")
            axR.set_xlabel("Profundidad de capa (norm.)")

    fig.suptitle(f"Trayectoria de idioma en términos médicos · {model_id}", fontsize=13, y=1.01)
    plt.tight_layout()
    for ext in ("png", "pdf"):
        plt.savefig(out_dir / f"sonda3b_language_trajectory.{ext}", dpi=170, bbox_inches="tight")
    plt.close()
    logger.info("  fig sonda3b_language_trajectory")


if __name__ == "__main__":
    main()