#!/usr/bin/env python3
"""Step 6b: Upload staged mixed-precision GGUFs & metadata to Hugging Face Hub safely and clean /content/.hf_token."""

from __future__ import annotations

import os
from pathlib import Path

from huggingface_hub import HfApi

REPO_ID = "ridloabelian/nusaagent-qwen3-4b-mixedquant-gguf"
STAGE_DIR = Path("/content/work_quant_nusa/hf_upload_stage")
TOKEN_PATH = Path("/content/.hf_token")


def main() -> int:
    if not TOKEN_PATH.is_file():
        raise FileNotFoundError(f"Missing {TOKEN_PATH}")
    os.chmod(TOKEN_PATH, 0o600)
    try:
        tok = TOKEN_PATH.read_text(encoding="utf-8").strip()
        api = HfApi(token=tok)
        user = api.whoami()["name"]
        print(f"Authenticated as: {user}", flush=True)
        api.create_repo(repo_id=REPO_ID, repo_type="model", private=False, exist_ok=True)
        commit_info = api.upload_folder(
            folder_path=str(STAGE_DIR),
            repo_id=REPO_ID,
            repo_type="model",
            commit_message=(
                "Publish NusaAgent-4B LookAtMyQuant sensitivity-guided mixed-precision GGUFs "
                "(Tier A 1.55 GB & Tier B 1.95 GB), train-only imatrix, DP knapsack plan, and n=420 Pareto evaluation"
            ),
        )
        print(f"Uploaded successfully: {commit_info}", flush=True)
    finally:
        if TOKEN_PATH.exists():
            TOKEN_PATH.unlink()
            print("Removed /content/.hf_token", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
