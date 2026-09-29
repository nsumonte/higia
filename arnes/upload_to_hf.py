#!/usr/bin/env python3
"""
Sube un checkpoint (carpeta tfmr) al Hugging Face Hub.

Uso:
    export HF_TOKEN=hf_xxxxx
    python tools/upload_to_hf.py \
        --ckpt /data/higia_train/ckpts/higia_qwen3.5_9b_runA_fase1/checkpoint-2-138/tfmr \
        --repo nsumonte/higia-qwen3.5-9b-medical-es-v3 \
        --private
"""
import argparse
import os
from huggingface_hub import HfApi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="Carpeta tfmr del checkpoint")
    ap.add_argument("--repo", required=True, help="repo_id destino, p.ej. usuario/modelo")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--message", default="Higia SFT v3 (Fase 1)")
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("Exporta HF_TOKEN antes de subir.")

    assert os.path.isdir(args.ckpt), f"No existe: {args.ckpt}"
    # sanity: que haya pesos + config
    have = set(os.listdir(args.ckpt))
    if not any(f.endswith(".safetensors") or f.endswith(".bin") for f in have):
        raise SystemExit(f"No veo pesos (.safetensors/.bin) en {args.ckpt}: {sorted(have)}")

    api = HfApi(token=token)
    api.create_repo(repo_id=args.repo, private=args.private, exist_ok=True, repo_type="model")
    print(f">> Subiendo {args.ckpt} -> {args.repo} (private={args.private})")
    api.upload_folder(
        folder_path=args.ckpt,
        repo_id=args.repo,
        commit_message=args.message,
    )
    print(f"✓ Listo: https://huggingface.co/{args.repo}")


if __name__ == "__main__":
    main()