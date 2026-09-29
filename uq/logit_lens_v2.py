"""
Logit Lens Generation v3.2 — Trilingual ES/EN/ZH version.   [v2: sampling]
================================================================================

Extension of v3.1 for trilingual analysis motivated by Chinese tokens
appearing in intermediate layers of Qwen models during Spanish generation.

Key changes from v3.1:
  - targets.json now has {es, en, zh, zh_primary} per entry
  - Tracks P(zh) alongside P(es) and P(en) through all layers
  - pair_score: log P(es) − log P(en) (same as before)
  - zh_score: log P(es) − log P(zh) (new)
  - zh_en_score: log P(zh) − log P(en) (new: measures ZH vs EN competition)
  - medical token detector also checks ZH token IDs
  - LangID extended to detect zh alongside es/en

v2 additions (this file, logit_lens_v2.py):
  - --temperature : 0.0 = greedy (do_sample=False, as before);
                    >0   = muestreo (do_sample=True) con esa temperatura.
  - --top_p       : top-p cuando temperature>0 (default 1.0; top_k de
                    generación queda desactivado para que la temperatura
                    sea la única perilla de muestreo).
  - --seed        : semilla del muestreo. La UNIDAD DE RÉPLICA para robustez
                    es la semilla: cada seed con temp>0 produce un decode
                    distinto y, por tanto, trayectorias de logit lens distintas.
                    El logit lens en sí es determinista sobre tokens fijos.
  - Se guarda "temperature" dentro de cada *_gen.pkl.gz para trazabilidad.

Usage:

CUDA_VISIBLE_DEVICES=0 python logit_lens_v2.py \
    --hf_repo nsumonte/higia-qwen3.5-9b-medical-es-dataset-v2 \
    --model_id qwen_v2 \
    --questions_file ./data/questions_mcq_qwen_formatted1.json \
    --targets_file ./data/targets_trilingual.json \
    --output_dir ./results_gen_temps/temp0.3_seed00 \
    --max_subwords 1 \
    --temperature 0.3 --top_p 1.0 --seed 0
"""

import os
import json
import time
import pickle
import gzip
import argparse
import logging
import random
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import pandas as pd
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger(__name__)
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)


# ============================================================
#       LANGUAGE ID (fastText lid.176)
# ============================================================

class LangID:
    URL = "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin"

    def __init__(self, cache_path="/tmp/lid.176.bin"):
        import urllib.request
        if not os.path.exists(cache_path):
            logger.info("Descargando fastText lid.176...")
            urllib.request.urlretrieve(self.URL, cache_path)
        import fasttext
        fasttext.FastText.eprint = lambda *a, **k: None
        self.model = fasttext.load_model(cache_path)
        logger.info("LangID cargado")

    def classify(self, text: str) -> Tuple[str, float]:
        cleaned = text.replace("\n", " ").strip()
        if not cleaned or not any(c.isalpha() for c in cleaned):
            return "non_word", 1.0
        if len(cleaned) < 3:
            if any(c in "ñáéíóúü¿¡" for c in cleaned.lower()):
                return "es", 0.95
            # Detect Chinese characters
            if any("\u4e00" <= c <= "\u9fff" for c in cleaned):
                return "zh", 0.95
            return "non_word", 1.0
        labels, probs = self.model.predict(cleaned, k=1)
        lang = labels[0].replace("__label__", "")
        return lang, float(probs[0])


# ============================================================
#       TARGETS: pares ES/EN/ZH pre-tokenizados
# ============================================================

def _is_chinese_char(ch: str) -> bool:
    return "\u4e00" <= ch <= "\u9fff" or "\u3400" <= ch <= "\u4dbf"


def load_targets_as_token_ids(
    targets: List[Dict],
    tokenizer,
    max_subwords: Optional[int] = None,
) -> Dict:
    """
    Pre-computa token IDs para cada término ES, EN y ZH.

    Trilingual extension: each target can have:
      - "es", "en": strings (required)
      - "zh": list of strings OR absent
      - "zh_primary": string OR null
    """
    def encode_variants(word: str) -> Tuple[Optional[int], List[int], int]:
        primary = " " + word
        primary_ids = tokenizer.encode(primary, add_special_tokens=False)
        first_id = primary_ids[0] if primary_ids else None
        n_subwords = len(primary_ids)

        all_first_ids = set()
        for v in [primary, word, " " + word.capitalize(), word.capitalize()]:
            tids = tokenizer.encode(v, add_special_tokens=False)
            if tids:
                all_first_ids.add(tids[0])
        return first_id, sorted(all_first_ids), n_subwords

    def encode_zh_variants(word: str) -> Tuple[Optional[int], List[int], int]:
        """Chinese doesn't use leading space convention — encode directly."""
        primary_ids = tokenizer.encode(word, add_special_tokens=False)
        first_id = primary_ids[0] if primary_ids else None
        n_subwords = len(primary_ids)

        all_first_ids = set()
        # Chinese: try with and without space prefix
        for v in [word, " " + word]:
            tids = tokenizer.encode(v, add_special_tokens=False)
            if tids:
                all_first_ids.add(tids[0])
        return first_id, sorted(all_first_ids), n_subwords

    pairs = []
    all_es: set = set()
    all_en: set = set()
    all_zh: set = set()
    n_multi_es = 0
    n_multi_en = 0
    n_filtered = 0
    n_with_zh = 0
    sw_hist_es: Dict[int, int] = {}
    sw_hist_en: Dict[int, int] = {}

    for p in targets:
        if p.get("is_cognate") or p.get("is_cognate_es_en"):
            continue

        es_first, es_all, es_n = encode_variants(p["es"])
        en_first, en_all, en_n = encode_variants(p["en"])

        if es_first is None or en_first is None:
            continue

        sw_hist_es[es_n] = sw_hist_es.get(es_n, 0) + 1
        sw_hist_en[en_n] = sw_hist_en.get(en_n, 0) + 1

        if max_subwords is not None and (es_n > max_subwords or en_n > max_subwords):
            n_filtered += 1
            continue

        # Process ZH terms
        zh_terms = p.get("zh", [])
        zh_primary = p.get("zh_primary")
        if isinstance(zh_terms, str):
            zh_terms = [zh_terms]
        if not zh_terms and zh_primary:
            zh_terms = [zh_primary]

        zh_first_ids = []
        zh_all_ids = []
        for zh_term in zh_terms:
            if not zh_term:
                continue
            zh_f, zh_a, zh_n = encode_zh_variants(zh_term)
            if zh_f is not None:
                zh_first_ids.append(zh_f)
                zh_all_ids.extend(zh_a)

        has_zh = len(zh_first_ids) > 0
        if has_zh:
            n_with_zh += 1

        entry = {
            "es": p["es"],
            "en": p["en"],
            "zh_terms": zh_terms,
            "category": p.get("category", "medical"),
            "es_first_id": es_first,
            "en_first_id": en_first,
            "es_all_ids": es_all,
            "en_all_ids": en_all,
            "es_n_subwords": es_n,
            "en_n_subwords": en_n,
            "zh_first_ids": zh_first_ids,
            "zh_all_ids": sorted(set(zh_all_ids)),
            "has_zh": has_zh,
        }
        pairs.append(entry)
        all_es.update(es_all)
        all_en.update(en_all)
        all_zh.update(zh_all_ids)

        if es_n > 1:
            n_multi_es += 1
        if en_n > 1:
            n_multi_en += 1

    logger.info(
        f"Targets: {len(pairs)} pares válidos | "
        f"|ES ids|={len(all_es)} |EN ids|={len(all_en)} |ZH ids|={len(all_zh)} | "
        f"con ZH: {n_with_zh} | "
        f"multi-token (>1 subword): ES={n_multi_es} EN={n_multi_en} | "
        f"filtrados por max_subwords={max_subwords}: {n_filtered}"
    )
    logger.info(f"Histograma subwords ES: {dict(sorted(sw_hist_es.items()))}")
    logger.info(f"Histograma subwords EN: {dict(sorted(sw_hist_en.items()))}")

    return {
        "pairs": pairs,
        "all_es_ids": all_es,
        "all_en_ids": all_en,
        "all_zh_ids": all_zh,
        "n_multi_token_es": n_multi_es,
        "n_multi_token_en": n_multi_en,
        "n_with_zh": n_with_zh,
        "n_filtered_by_subwords": n_filtered,
        "max_subwords": max_subwords,
        "subword_histogram_es": sw_hist_es,
        "subword_histogram_en": sw_hist_en,
    }


def build_random_baseline_pairs(
    tokenizer,
    vocab_size: int,
    n_pairs: int,
    exclude_ids: set,
    seed: int = 0,
    min_token_chars: int = 2,
) -> Tuple[List[int], List[int]]:
    """
    Pares aleatorios filtrados:
      - excluye special tokens;
      - excluye IDs de targets (ES + EN + ZH);
      - excluye tokens sin letras;
      - excluye tokens con menos de min_token_chars letras.
    """
    rng = random.Random(seed)
    special_ids = set(tokenizer.all_special_ids)

    candidates: List[int] = []
    for tid in range(vocab_size):
        if tid in exclude_ids or tid in special_ids:
            continue

        tok = tokenizer.decode([tid], skip_special_tokens=True).strip()
        if not tok:
            continue

        n_alpha = sum(1 for c in tok if c.isalpha())
        if n_alpha < min_token_chars:
            continue

        candidates.append(tid)

    n_eff = min(n_pairs, len(candidates))
    if n_eff < n_pairs:
        logger.warning(
            f"Baseline: pool de candidatos ({len(candidates)}) < n_pairs ({n_pairs}). "
            f"Usando {n_eff}."
        )

    a_ids = rng.sample(candidates, n_eff)
    b_ids = rng.sample(candidates, n_eff)

    logger.info(
        f"Baseline: pool={len(candidates)} ids filtrados, "
        f"muestreados {n_eff} pares (seed={seed})"
    )
    return a_ids, b_ids


# ============================================================
#       SECCIÓN DETECTOR — robusto para LLaMA / Qwen
# ============================================================

THINKING_START_RE = re.compile(
    r"(?im)"
    r"("
    r"<think>\s*|"
    r"(?:^|(?<=\n))[^\S\n]*[\"'`▁Ġ]*[^\S\n]*#{1,6}[^\S\n]*(thinking|reasoning|razonamiento|an[aá]lisis|pensamiento)[^\S\n]*:?[^\S\n]*$|"
    r"(?:^|(?<=\n))[^\S\n]*[\"'`▁Ġ]*[^\S\n]*\*\*[^\S\n]*(thinking|reasoning|razonamiento|an[aá]lisis|pensamiento)[^\S\n]*\*\*[^\S\n]*:?[^\S\n]*$|"
    r"(?:^|(?<=\n))[^\S\n]*[\"'`▁Ġ]*[^\S\n]*(thinking|reasoning|razonamiento|an[aá]lisis|pensamiento)[^\S\n]*:[^\S\n]*$"
    r")"
)

FINAL_START_RE = re.compile(
    r"(?im)"
    r"("
    r"(?:^|(?<=\n))[^\S\n]*[\"'`▁Ġ]*[^\S\n]*#{1,6}[^\S\n]*(final\s+response|response|answer|respuesta\s+final|respuesta)[^\S\n]*:?[^\S\n]*$|"
    r"(?:^|(?<=\n))[^\S\n]*[\"'`▁Ġ]*[^\S\n]*\*\*[^\S\n]*(final\s+response|response|answer|respuesta\s+final|respuesta)[^\S\n]*\*\*[^\S\n]*:?[^\S\n]*$|"
    r"(?:^|(?<=\n))[^\S\n]*[\"'`▁Ġ]*[^\S\n]*(final\s+response|response|answer|respuesta\s+final|respuesta)[^\S\n]*:[^\S\n]*$"
    r")"
)

THINK_CLOSE_RE = re.compile(r"(?i)</think>")


def _decode_no_cleanup(tokenizer, token_ids):
    return tokenizer.decode(
        token_ids,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )


def _find_first_after(pattern, text: str, start_char: int = 0):
    for m in pattern.finditer(text):
        if m.start() >= start_char:
            return m
    return None


def _char_starts_for_generated_tokens(generated_token_ids, tokenizer):
    starts = []
    char_offset = 0
    for tid in generated_token_ids:
        starts.append(char_offset)
        tok_str = _decode_no_cleanup(tokenizer, [tid])
        char_offset += len(tok_str)
    return starts


def detect_sections(
    generated_token_ids: List[int],
    tokenizer,
) -> Tuple[List[str], Dict]:
    """Robust section detector (same as v3.1)."""
    full_text = _decode_no_cleanup(tokenizer, generated_token_ids)

    thinking_match = _find_first_after(THINKING_START_RE, full_text, 0)
    thinking_start_char = None
    thinking_marker_text = None

    if thinking_match is not None:
        thinking_start_char = thinking_match.end()
        thinking_marker_text = thinking_match.group(0)

    search_from = thinking_start_char if thinking_start_char is not None else 0

    final_match = _find_first_after(FINAL_START_RE, full_text, search_from)
    final_response_start_char = None
    final_marker_text = None

    if final_match is not None:
        final_response_start_char = final_match.end()
        final_marker_text = final_match.group(0)

    close_match = _find_first_after(THINK_CLOSE_RE, full_text, search_from)
    close_think_char = None

    if close_match is not None:
        close_think_char = close_match.end()

    if final_response_start_char is None and close_think_char is not None:
        final_response_start_char = close_think_char
        final_marker_text = "</think>"

    inferred_thinking_from_final = False

    if thinking_start_char is None and final_response_start_char is not None:
        thinking_start_char = 0
        inferred_thinking_from_final = True

    no_markers_found = (
        thinking_start_char is None
        and final_response_start_char is None
    )

    token_starts = _char_starts_for_generated_tokens(generated_token_ids, tokenizer)

    sections = []
    for tok_start in token_starts:
        if no_markers_found:
            sections.append("final_response")
        elif final_response_start_char is not None and tok_start >= final_response_start_char:
            sections.append("final_response")
        elif thinking_start_char is not None and tok_start >= thinking_start_char:
            sections.append("thinking")
        else:
            sections.append("preamble")

    meta = {
        "had_thinking_marker": thinking_match is not None,
        "had_final_marker": final_match is not None,
        "had_think_close_marker": close_match is not None,
        "inferred_thinking_from_final": inferred_thinking_from_final,
        "thinking_marker_text": thinking_marker_text,
        "final_marker_text": final_marker_text,
        "n_thinking": sum(1 for s in sections if s == "thinking"),
        "n_final": sum(1 for s in sections if s == "final_response"),
        "n_preamble": sum(1 for s in sections if s == "preamble"),
    }

    return sections, meta


# ============================================================
#       MEDICAL TOKEN DETECTOR (trilingual)
# ============================================================

def detect_medical_tokens(
    gen_ids: List[int],
    targets_info: Dict,
) -> List[Optional[str]]:
    """
    For each generated token, returns "es:term", "en:term", or "zh:term"
    if that token ID is the first subword of a target; None otherwise.
    """
    id_to_term: Dict[int, Tuple[str, str]] = {}
    for p in targets_info["pairs"]:
        for tid in p["es_all_ids"]:
            id_to_term[tid] = ("es", p["es"])
        for tid in p["en_all_ids"]:
            id_to_term[tid] = ("en", p["en"])
        for tid in p.get("zh_all_ids", []):
            zh_label = p["zh_terms"][0] if p.get("zh_terms") else "?"
            id_to_term[tid] = ("zh", zh_label)

    result = []
    for tid in gen_ids:
        if tid in id_to_term:
            lang, term = id_to_term[tid]
            result.append(f"{lang}:{term}")
        else:
            result.append(None)
    return result


# ============================================================
#       HELPER: obtener final_norm de forma robusta
# ============================================================

def _get_final_norm(model):
    if hasattr(model, "model") and hasattr(model.model, "norm"):
        return model.model.norm
    if hasattr(model, "transformer") and hasattr(model.transformer, "ln_f"):
        return model.transformer.ln_f
    if hasattr(model, "model") and hasattr(model.model, "decoder"):
        decoder = model.model.decoder
        if hasattr(decoder, "final_layer_norm"):
            return decoder.final_layer_norm
    raise AttributeError(
        "No se encontró la norma final del modelo. "
        "Arquitectura no soportada. Revisa _get_final_norm()."
    )


# ============================================================
#       LOGIT LENS PER POSITION (trilingual)
# ============================================================

@torch.no_grad()
def compute_logit_lens_per_position(
    model,
    tokenizer,
    full_input_ids: torch.Tensor,
    prompt_len: int,
    targets_info: Optional[Dict],
    baseline_pair_ids: Optional[Tuple[List[int], List[int]]],
    lid: Optional[LangID],
    top_k: int = 30,
) -> Optional[Dict]:
    """
    Logit lens aligned causally with generated tokens.
    Extended for trilingual ES/EN/ZH tracking.
    """
    outputs = model(
        full_input_ids,
        output_hidden_states=True,
        return_dict=True,
    )
    hidden_states = outputs.hidden_states
    num_layers = len(hidden_states)
    seq_len = full_input_ids.shape[1]
    gen_len = seq_len - prompt_len

    if gen_len <= 0:
        return None
    if prompt_len < 1:
        return None

    final_norm = _get_final_norm(model)
    lm_head = model.lm_head
    target_device = lm_head.weight.device
    vocab_size = lm_head.weight.shape[0]

    slice_start = prompt_len - 1
    slice_end = seq_len - 1

    have_targets = (
        targets_info is not None
        and len(targets_info.get("pairs", [])) > 0
        and len(targets_info.get("all_es_ids", set())) > 0
    )

    if have_targets:
        es_set_ids = sorted(i for i in targets_info["all_es_ids"] if i < vocab_size)
        en_set_ids = sorted(i for i in targets_info["all_en_ids"] if i < vocab_size)
        zh_set_ids = sorted(i for i in targets_info.get("all_zh_ids", set()) if i < vocab_size)

        es_set_t = torch.tensor(es_set_ids, dtype=torch.long, device=target_device)
        en_set_t = torch.tensor(en_set_ids, dtype=torch.long, device=target_device)
        zh_set_t = torch.tensor(zh_set_ids, dtype=torch.long, device=target_device) if zh_set_ids else None

        # ES vs EN pairs (same as before)
        pair_es_ids = [
            p["es_first_id"]
            for p in targets_info["pairs"]
            if p["es_first_id"] < vocab_size and p["en_first_id"] < vocab_size
        ]
        pair_en_ids = [
            p["en_first_id"]
            for p in targets_info["pairs"]
            if p["es_first_id"] < vocab_size and p["en_first_id"] < vocab_size
        ]
        pair_es_t = torch.tensor(pair_es_ids, dtype=torch.long, device=target_device)
        pair_en_t = torch.tensor(pair_en_ids, dtype=torch.long, device=target_device)
        n_pairs = len(pair_es_ids)

        # ES vs ZH pairs (only for entries that have zh)
        zh_pair_es_ids = []
        zh_pair_zh_ids = []
        for p in targets_info["pairs"]:
            if not p.get("has_zh") or not p.get("zh_first_ids"):
                continue
            if p["es_first_id"] >= vocab_size:
                continue
            zh_fid = p["zh_first_ids"][0]  # use primary ZH
            if zh_fid >= vocab_size:
                continue
            zh_pair_es_ids.append(p["es_first_id"])
            zh_pair_zh_ids.append(zh_fid)

        n_zh_pairs = len(zh_pair_es_ids)
        if n_zh_pairs > 0:
            zh_pair_es_t = torch.tensor(zh_pair_es_ids, dtype=torch.long, device=target_device)
            zh_pair_zh_t = torch.tensor(zh_pair_zh_ids, dtype=torch.long, device=target_device)
        else:
            zh_pair_es_t = zh_pair_zh_t = None

        # EN vs ZH pairs
        zh_en_pair_en_ids = []
        zh_en_pair_zh_ids = []
        for p in targets_info["pairs"]:
            if not p.get("has_zh") or not p.get("zh_first_ids"):
                continue
            if p["en_first_id"] >= vocab_size:
                continue
            zh_fid = p["zh_first_ids"][0]
            if zh_fid >= vocab_size:
                continue
            zh_en_pair_en_ids.append(p["en_first_id"])
            zh_en_pair_zh_ids.append(zh_fid)

        n_zh_en_pairs = len(zh_en_pair_en_ids)
        if n_zh_en_pairs > 0:
            zh_en_pair_en_t = torch.tensor(zh_en_pair_en_ids, dtype=torch.long, device=target_device)
            zh_en_pair_zh_t = torch.tensor(zh_en_pair_zh_ids, dtype=torch.long, device=target_device)
        else:
            zh_en_pair_en_t = zh_en_pair_zh_t = None

    else:
        es_set_t = en_set_t = zh_set_t = None
        pair_es_t = pair_en_t = None
        zh_pair_es_t = zh_pair_zh_t = None
        zh_en_pair_en_t = zh_en_pair_zh_t = None
        n_pairs = 0
        n_zh_pairs = 0
        n_zh_en_pairs = 0

    if baseline_pair_ids is not None:
        bl_a, bl_b = baseline_pair_ids
        bl_a_t = torch.tensor([i for i in bl_a if i < vocab_size], dtype=torch.long, device=target_device)
        bl_b_t = torch.tensor([i for i in bl_b if i < vocab_size], dtype=torch.long, device=target_device)
        n_baseline = min(bl_a_t.numel(), bl_b_t.numel())
        bl_a_t = bl_a_t[:n_baseline]
        bl_b_t = bl_b_t[:n_baseline]
    else:
        bl_a_t = bl_b_t = None
        n_baseline = 0

    h_final_all = hidden_states[-1][0, slice_start:slice_end, :].to(target_device)
    logits_final_all = lm_head(
        final_norm(h_final_all).to(lm_head.weight.dtype)
    ).float()
    log_probs_final_all = F.log_softmax(logits_final_all, dim=-1)

    nan_arr = lambda: np.full((gen_len, num_layers), np.nan, dtype=np.float32)
    zero_arr = lambda: np.zeros((gen_len, num_layers), dtype=np.float32)

    p_es_target = nan_arr()
    p_en_target = nan_arr()
    p_zh_target = nan_arr()
    pair_score_mean = nan_arr()        # log P(es) - log P(en)
    pair_score_frac_es = nan_arr()
    zh_score_mean = nan_arr()          # log P(es) - log P(zh)
    zh_en_score_mean = nan_arr()       # log P(zh) - log P(en)
    baseline_score_mean = nan_arr()
    p_es_langid = zero_arr()
    p_en_langid = zero_arr()
    p_zh_langid = zero_arr()
    entropy_arr = zero_arr()
    kl_to_final = zero_arr()

    top_k_sample_every = 4
    top_k_sampled: Dict[int, Tuple] = {}
    langid_cache: Dict[int, Tuple[str, float]] = {}

    for L in range(num_layers):
        h_gen = hidden_states[L][0, slice_start:slice_end, :].to(target_device)
        h_norm = final_norm(h_gen)
        logits_l = lm_head(h_norm.to(lm_head.weight.dtype)).float()
        probs_l = F.softmax(logits_l, dim=-1)
        log_probs_l = F.log_softmax(logits_l, dim=-1)

        entropy_arr[:, L] = (-(probs_l * log_probs_l).sum(dim=1)).cpu().numpy()

        kl_vals = (probs_l * (log_probs_l - log_probs_final_all)).sum(dim=1)
        kl_to_final[:, L] = kl_vals.clamp(min=0).cpu().numpy()

        # Set-based probabilities
        if es_set_t is not None:
            p_es_target[:, L] = probs_l[:, es_set_t].sum(dim=1).cpu().numpy()
            p_en_target[:, L] = probs_l[:, en_set_t].sum(dim=1).cpu().numpy()
        if zh_set_t is not None and zh_set_t.numel() > 0:
            p_zh_target[:, L] = probs_l[:, zh_set_t].sum(dim=1).cpu().numpy()

        # Paired ES vs EN
        if pair_es_t is not None and n_pairs > 0:
            log_p_es_pairs = log_probs_l[:, pair_es_t]
            log_p_en_pairs = log_probs_l[:, pair_en_t]
            pair_diff = log_p_es_pairs - log_p_en_pairs
            pair_score_mean[:, L] = pair_diff.mean(dim=1).cpu().numpy()
            pair_score_frac_es[:, L] = (pair_diff > 0).float().mean(dim=1).cpu().numpy()

        # Paired ES vs ZH
        if zh_pair_es_t is not None and n_zh_pairs > 0:
            log_p_es_zh = log_probs_l[:, zh_pair_es_t]
            log_p_zh_zh = log_probs_l[:, zh_pair_zh_t]
            zh_diff = log_p_es_zh - log_p_zh_zh
            zh_score_mean[:, L] = zh_diff.mean(dim=1).cpu().numpy()

        # Paired ZH vs EN
        if zh_en_pair_en_t is not None and n_zh_en_pairs > 0:
            log_p_zh_en = log_probs_l[:, zh_en_pair_zh_t]
            log_p_en_en = log_probs_l[:, zh_en_pair_en_t]
            zh_en_diff = log_p_zh_en - log_p_en_en
            zh_en_score_mean[:, L] = zh_en_diff.mean(dim=1).cpu().numpy()

        # Baseline
        if bl_a_t is not None and n_baseline > 0:
            log_p_a = log_probs_l[:, bl_a_t]
            log_p_b = log_probs_l[:, bl_b_t]
            baseline_diff = log_p_a - log_p_b
            baseline_score_mean[:, L] = baseline_diff.mean(dim=1).cpu().numpy()

        # LangID top-k (now with zh)
        if lid is not None and L % top_k_sample_every == 0:
            tp_all, ti_all = torch.topk(probs_l, k=top_k, dim=1)
            ti_np = ti_all.cpu().numpy()
            tp_np = tp_all.cpu().numpy()

            unique_ids = set(ti_np.flatten().tolist()) - set(langid_cache.keys())
            for tid in unique_ids:
                tok_str = tokenizer.decode([tid], skip_special_tokens=False)
                clean = tok_str.replace("▁", " ").replace("Ġ", " ").strip()
                langid_cache[tid] = lid.classify(clean)

            p_es_layer = np.zeros(gen_len, dtype=np.float32)
            p_en_layer = np.zeros(gen_len, dtype=np.float32)
            p_zh_layer = np.zeros(gen_len, dtype=np.float32)
            for pos in range(gen_len):
                for k_idx in range(top_k):
                    tid = int(ti_np[pos, k_idx])
                    prob = float(tp_np[pos, k_idx])
                    lang, conf = langid_cache[tid]
                    if lang == "es":
                        p_es_layer[pos] += prob * conf
                    elif lang == "en":
                        p_en_layer[pos] += prob * conf
                    elif lang == "zh":
                        p_zh_layer[pos] += prob * conf

            p_es_langid[:, L] = p_es_layer
            p_en_langid[:, L] = p_en_layer
            p_zh_langid[:, L] = p_zh_layer
            top_k_sampled[L] = (ti_np, tp_np)

        elif lid is not None:
            prev_L = (L // top_k_sample_every) * top_k_sample_every
            if prev_L in top_k_sampled:
                p_es_langid[:, L] = p_es_langid[:, prev_L]
                p_en_langid[:, L] = p_en_langid[:, prev_L]
                p_zh_langid[:, L] = p_zh_langid[:, prev_L]

        del logits_l, probs_l, log_probs_l, h_norm, h_gen

    return {
        "p_es_target": p_es_target,
        "p_en_target": p_en_target,
        "p_zh_target": p_zh_target,
        "pair_score_mean": pair_score_mean,
        "pair_score_frac_es": pair_score_frac_es,
        "zh_score_mean": zh_score_mean,
        "zh_en_score_mean": zh_en_score_mean,
        "baseline_score_mean": baseline_score_mean,
        "p_es_langid": p_es_langid,
        "p_en_langid": p_en_langid,
        "p_zh_langid": p_zh_langid,
        "entropy": entropy_arr,
        "kl_to_final": kl_to_final,
        "top_k_sampled": top_k_sampled,
        "num_layers": num_layers,
        "gen_len": gen_len,
        "n_pairs": n_pairs,
        "n_zh_pairs": n_zh_pairs,
        "n_zh_en_pairs": n_zh_en_pairs,
        "n_baseline": n_baseline,
    }


# ============================================================
#       MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf_repo", required=True)
    parser.add_argument("--model_id", required=True)
    parser.add_argument("--questions_file", required=True)
    parser.add_argument("--targets_file", default=None)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--top_k", type=int, default=30)
    parser.add_argument("--max_new_tokens", type=int, default=800)
    parser.add_argument("--start_idx", type=int, default=None)
    parser.add_argument("--end_idx", type=int, default=None)
    parser.add_argument("--shard_id", type=str, default="")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--baseline_n_pairs", type=int, default=200)
    parser.add_argument("--baseline_seed", type=int, default=0)
    parser.add_argument("--baseline_min_token_chars", type=int, default=2)
    parser.add_argument("--max_subwords", type=int, default=None)
    parser.add_argument("--skip_langid", action="store_true")
    parser.add_argument("--light", action="store_true",  # [PATCH:uq]
                        help="Solo generación + parse (sin logit lens). Para semillas/SE.")
    # --- v2: muestreo / temperatura ---
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="0.0 = greedy (do_sample=False); >0 = sampling")
    parser.add_argument("--top_p", type=float, default=1.0,
                        help="top-p de generación cuando temperature>0")
    parser.add_argument("--seed", type=int, default=0,
                        help="semilla del muestreo (unidad de réplica para robustez)")
    # --- corte por cadena literal (Salamandra) ---  # [PATCH:eos]
    parser.add_argument("--stop_strings", nargs="+", default=None,
                        help="Cadenas que detienen la generación. Necesario en Salamandra: "
                             "'<|im_end|>' es multi-token (7 subwords), así que eos_token_id=5 "
                             "nunca dispara y el modelo degenera en '>|>|>|...' tras cerrar. "
                             "Los modelos Qwen NO lo necesitan (su <|im_end|> sí es token único).")
    args = parser.parse_args()

    out_dir = Path(args.output_dir) / args.model_id
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_suffix = f"_shard{args.shard_id}" if args.shard_id else ""
    progress_log = out_dir / f"progress{shard_suffix}.jsonl"

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}[args.dtype]
    n_visible = torch.cuda.device_count()
    device_map = {"": 0} if n_visible == 1 else "auto"

    logger.info(f"Cargando {args.hf_repo} en {n_visible} GPU(s)")
    tokenizer = AutoTokenizer.from_pretrained(args.hf_repo, token=hf_token)
    model = AutoModelForCausalLM.from_pretrained(
        args.hf_repo,
        torch_dtype=dtype,
        device_map=device_map,
        token=hf_token,
    )
    model.eval()
    # --- v2: semilla para muestreo reproducible (solo afecta si temperature>0) ---
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    n_params = sum(p.numel() for p in model.parameters()) / 1e9
    logger.info(f"Modelo cargado: {n_params:.2f}B params")
    logger.info(f"Sampling: temperature={args.temperature} top_p={args.top_p} seed={args.seed}")

    lid = None if args.skip_langid else LangID()

    if args.targets_file and Path(args.targets_file).exists():
        with open(args.targets_file, encoding="utf-8") as f:
            raw_targets = json.load(f)
        targets_info = load_targets_as_token_ids(
            raw_targets,
            tokenizer,
            max_subwords=args.max_subwords,
        )
    else:
        logger.warning("targets_file no encontrado. Métricas en NaN.")
        targets_info = {
            "pairs": [],
            "all_es_ids": set(),
            "all_en_ids": set(),
            "all_zh_ids": set(),
            "n_multi_token_es": 0,
            "n_multi_token_en": 0,
            "n_with_zh": 0,
            "n_filtered_by_subwords": 0,
            "max_subwords": args.max_subwords,
            "subword_histogram_es": {},
            "subword_histogram_en": {},
        }

    baseline_pair_ids = None
    if args.baseline_n_pairs > 0:
        vocab_size = model.lm_head.weight.shape[0]
        exclude_ids = (
            set(targets_info.get("all_es_ids", set()))
            | set(targets_info.get("all_en_ids", set()))
            | set(targets_info.get("all_zh_ids", set()))
        )
        baseline_pair_ids = build_random_baseline_pairs(
            tokenizer=tokenizer,
            vocab_size=vocab_size,
            n_pairs=args.baseline_n_pairs,
            exclude_ids=exclude_ids,
            seed=args.baseline_seed,
            min_token_chars=args.baseline_min_token_chars,
        )

    with open(args.questions_file, encoding="utf-8") as f:
        questions = json.load(f)

    n_total = len(questions)
    if args.start_idx is not None or args.end_idx is not None:
        s = args.start_idx or 0
        e = args.end_idx or n_total
        questions = questions[s:e]
        logger.info(f"Slice [{s}:{e}] -> {len(questions)} de {n_total}")
    elif args.limit:
        questions = questions[:args.limit]

    logger.info(f"Procesando {len(questions)} preguntas")

    with open(progress_log, "w") as f:
        f.write(json.dumps({
            "event": "start",
            "model_id": args.model_id,
            "n_questions": len(questions),
            "ts": time.time(),
            "version": "v3.2_trilingual_zh",
            "n_pairs": len(targets_info["pairs"]),
            "n_zh_pairs": targets_info.get("n_with_zh", 0),
            "max_subwords": args.max_subwords,
            "n_filtered_by_subwords": targets_info.get("n_filtered_by_subwords", 0),
            "n_baseline": args.baseline_n_pairs,
            "baseline_min_token_chars": args.baseline_min_token_chars,
        }) + "\n")

    aggregate_rows = []
    t_start = time.time()
    pbar = tqdm(questions, desc=f"[{args.model_id}{shard_suffix}]")

    for q in pbar:
        qid = q["question_id"]
        prompt = q["prompt"]
        t0 = time.time()

        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        prompt_len = inputs["input_ids"].shape[1]

        with torch.no_grad():  # [PATCH:uq]
            _gen_common = dict(
                max_new_tokens=args.max_new_tokens,
                pad_token_id=tokenizer.eos_token_id,
                return_dict_in_generate=True,
                output_scores=True,
            )
            if args.stop_strings:  # [PATCH:eos] StopStringCriteria exige el tokenizer
                _gen_common["stop_strings"] = args.stop_strings
                _gen_common["tokenizer"] = tokenizer
            if args.temperature and args.temperature > 0.0:
                gen_out = model.generate(
                    **inputs, do_sample=True,
                    temperature=args.temperature, top_p=args.top_p, top_k=0,
                    **_gen_common,
                )
            else:
                gen_out = model.generate(**inputs, do_sample=False, **_gen_common)

        full_ids = gen_out.sequences
        gen_ids = full_ids[0, prompt_len:].cpu().numpy().tolist()
        gen_len = len(gen_ids)

        # logprob por token en la capa final -> avg-logprob y G-NLL
        seq_logprobs = None
        if getattr(gen_out, "scores", None) is not None and gen_len > 0:
            _lp = []
            for _step, _tid in enumerate(gen_ids[:len(gen_out.scores)]):
                _logp = torch.log_softmax(gen_out.scores[_step][0].float(), dim=-1)
                _lp.append(float(_logp[_tid]))
            seq_logprobs = np.asarray(_lp, dtype=np.float32)

        if gen_len == 0:
            logger.warning(f"{qid}: generación vacía, saltando")
            continue

        gen_tokens_str = [
            _decode_no_cleanup(tokenizer, [tid])
            for tid in gen_ids
        ]

        if getattr(args, "light", False):  # [PATCH:uq]
            sections, section_meta = detect_sections(gen_ids, tokenizer)
            per_question = {
                "qid": qid, "prompt": prompt,
                "correct_letter": q.get("correct_letter", ""),
                "gen_tokens_str": gen_tokens_str, "gen_ids": gen_ids,
                "sections": sections, "section_meta": section_meta,
                "seq_logprobs": seq_logprobs,
                "temperature": args.temperature, "top_p": args.top_p, "seed": args.seed,
                "version": "v3.2_light",
            }
            with gzip.open(out_dir / f"{qid}_gen.pkl.gz", "wb") as f:
                pickle.dump(per_question, f, protocol=4)
            continue

        result = compute_logit_lens_per_position(
            model=model,
            tokenizer=tokenizer,
            full_input_ids=full_ids,
            prompt_len=prompt_len,
            targets_info=targets_info,
            baseline_pair_ids=baseline_pair_ids,
            lid=lid,
            top_k=args.top_k,
        )

        if result is None:
            continue

        num_layers = result["num_layers"]
        sections, section_meta = detect_sections(gen_ids, tokenizer)
        medical_tokens = detect_medical_tokens(gen_ids, targets_info)

        per_question = {
            "qid": qid,
            "prompt": prompt,
            "answer_text": q.get("answer_text", ""),
            "correct_letter": q.get("correct_letter", ""),
            "gen_tokens_str": gen_tokens_str,
            "gen_ids": gen_ids,
            "sections": sections,
            "section_meta": section_meta,
            "medical_tokens": medical_tokens,
            "p_es_target": result["p_es_target"],
            "p_en_target": result["p_en_target"],
            "p_zh_target": result["p_zh_target"],
            "pair_score_mean": result["pair_score_mean"],
            "pair_score_frac_es": result["pair_score_frac_es"],
            "zh_score_mean": result["zh_score_mean"],
            "zh_en_score_mean": result["zh_en_score_mean"],
            "baseline_score_mean": result["baseline_score_mean"],
            "p_es_langid": result["p_es_langid"],
            "p_en_langid": result["p_en_langid"],
            "p_zh_langid": result["p_zh_langid"],
            "entropy": result["entropy"],
            "kl_to_final": result["kl_to_final"],
            "num_layers": num_layers,
            "gen_len": gen_len,
            "n_pairs": result["n_pairs"],
            "n_zh_pairs": result["n_zh_pairs"],
            "n_zh_en_pairs": result["n_zh_en_pairs"],
            "n_baseline": result["n_baseline"],
            "top_k_sampled": result["top_k_sampled"],
            "version": "v3.2_trilingual_zh",
            "seq_logprobs": seq_logprobs,  # [PATCH:uq]
            "temperature": args.temperature,
            "top_p": args.top_p,
            "seed": args.seed,
        }

        pkl_path = out_dir / f"{qid}_gen.pkl.gz"
        with gzip.open(pkl_path, "wb") as f:
            pickle.dump(per_question, f, protocol=4)

        def safe_mean(arr, mask, L):
            if not mask:
                return float("nan")
            sl = arr[mask, L]
            if np.all(np.isnan(sl)):
                return float("nan")
            return float(np.nanmean(sl))

        for section_name in ["thinking", "final_response", "preamble"]:
            mask = [i for i, s in enumerate(sections) if s == section_name]
            if not mask:
                continue
            for L in range(num_layers):
                aggregate_rows.append({
                    "model_id": args.model_id,
                    "question_id": qid,
                    "layer": L,
                    "section": section_name,
                    "n_tokens": len(mask),
                    "p_es_target_mean": safe_mean(result["p_es_target"], mask, L),
                    "p_en_target_mean": safe_mean(result["p_en_target"], mask, L),
                    "p_zh_target_mean": safe_mean(result["p_zh_target"], mask, L),
                    "pair_score_mean": safe_mean(result["pair_score_mean"], mask, L),
                    "pair_score_frac_es": safe_mean(result["pair_score_frac_es"], mask, L),
                    "zh_score_mean": safe_mean(result["zh_score_mean"], mask, L),
                    "zh_en_score_mean": safe_mean(result["zh_en_score_mean"], mask, L),
                    "baseline_score_mean": safe_mean(result["baseline_score_mean"], mask, L),
                    "p_es_langid_mean": safe_mean(result["p_es_langid"], mask, L),
                    "p_en_langid_mean": safe_mean(result["p_en_langid"], mask, L),
                    "p_zh_langid_mean": safe_mean(result["p_zh_langid"], mask, L),
                    "entropy_mean": safe_mean(result["entropy"], mask, L),
                    "kl_to_final_mean": safe_mean(result["kl_to_final"], mask, L),
                })

        med_positions = [(i, m) for i, m in enumerate(medical_tokens) if m is not None]
        for pos, med_info in med_positions:
            tok_lang, term = med_info.split(":", 1)
            for L in range(num_layers):
                aggregate_rows.append({
                    "model_id": args.model_id,
                    "question_id": qid,
                    "layer": L,
                    "section": f"medical_{tok_lang}_{term[:20]}",
                    "n_tokens": 1,
                    "p_es_target_mean": float(result["p_es_target"][pos, L]),
                    "p_en_target_mean": float(result["p_en_target"][pos, L]),
                    "p_zh_target_mean": float(result["p_zh_target"][pos, L]),
                    "pair_score_mean": float(result["pair_score_mean"][pos, L]),
                    "pair_score_frac_es": float(result["pair_score_frac_es"][pos, L]),
                    "zh_score_mean": float(result["zh_score_mean"][pos, L]),
                    "zh_en_score_mean": float(result["zh_en_score_mean"][pos, L]),
                    "baseline_score_mean": float(result["baseline_score_mean"][pos, L]),
                    "p_es_langid_mean": float(result["p_es_langid"][pos, L]),
                    "p_en_langid_mean": float(result["p_en_langid"][pos, L]),
                    "p_zh_langid_mean": float(result["p_zh_langid"][pos, L]),
                    "entropy_mean": float(result["entropy"][pos, L]),
                    "kl_to_final_mean": float(result["kl_to_final"][pos, L]),
                })

        mid = num_layers // 2
        thinking_mask = [i for i, s in enumerate(sections) if s == "thinking"]
        final_mask = [i for i, s in enumerate(sections) if s == "final_response"]

        def safe_pos_mean(arr, idx_list, L):
            if not idx_list:
                return 0.0
            sl = arr[idx_list, L]
            if np.all(np.isnan(sl)):
                return float("nan")
            return float(np.nanmean(sl))

        event = {
            "event": "question_done",
            "qid": qid,
            "ts": time.time(),
            "secs": time.time() - t0,
            "gen_len": gen_len,
            "n_thinking": len(thinking_mask),
            "n_final": len(final_mask),
            "n_preamble": section_meta.get("n_preamble", 0),
            "had_thinking_marker": section_meta["had_thinking_marker"],
            "had_final_marker": section_meta["had_final_marker"],
            "had_think_close_marker": section_meta.get("had_think_close_marker", False),
            "inferred_thinking_from_final": section_meta.get("inferred_thinking_from_final", False),
            "pair_score_thinking_mid": safe_pos_mean(result["pair_score_mean"], thinking_mask, mid),
            "pair_score_final_mid": safe_pos_mean(result["pair_score_mean"], final_mask, mid),
            "zh_score_thinking_mid": safe_pos_mean(result["zh_score_mean"], thinking_mask, mid),
            "zh_score_final_mid": safe_pos_mean(result["zh_score_mean"], final_mask, mid),
        }

        with open(progress_log, "a") as f:
            f.write(json.dumps(event) + "\n")

        pbar.set_postfix({
            "gen": gen_len,
            "think": len(thinking_mask),
            "final": len(final_mask),
            "ps_es_en": f"{event['pair_score_thinking_mid']:.3f}",
            "ps_es_zh": f"{event['zh_score_thinking_mid']:.3f}",
        })

        del gen_out, full_ids, inputs, result
        torch.cuda.empty_cache()

    df = pd.DataFrame(aggregate_rows)
    parquet_path = out_dir / f"aggregate{shard_suffix}.parquet"
    df.to_parquet(parquet_path, index=False)
    logger.info(f"Guardado {parquet_path} ({len(df)} filas)")

    with open(progress_log, "a") as f:
        f.write(json.dumps({
            "event": "done",
            "model_id": args.model_id,
            "ts": time.time(),
            "total_secs": time.time() - t_start,
            "version": "v3.2_trilingual_zh",
        }) + "\n")


if __name__ == "__main__":
    main()
