import sys, os
from huggingface_hub import HfApi
api = HfApi(token=os.environ.get("HF_TOKEN"))
for m in sys.argv[1:]:
    local = f"results_gen/{m}"
    if not os.path.isdir(local):
        print(f"[skip] {m}", flush=True); continue
    repo = f"nsumonte/higia-uq-{m}"
    api.create_repo(repo, repo_type="dataset", exist_ok=True)
    print(f"[subiendo grande] {m} -> {repo}", flush=True)
    api.upload_large_folder(folder_path=local, repo_id=repo, repo_type="dataset")
    print(f"[OK] {m}", flush=True)
