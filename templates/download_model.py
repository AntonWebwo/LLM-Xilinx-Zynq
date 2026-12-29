#!/usr/bin/env python3
"""download_model.py — скачивание модели с HuggingFace"""
from huggingface_hub import snapshot_download
import sys

repo_id = sys.argv[1] if len(sys.argv) > 1 else "BRR1154/SmolLM2-135M-Coder-v2"
local_dir = sys.argv[2] if len(sys.argv) > 2 else "./SmolLM2-135M-Coder-v2"

print(f"Downloading {repo_id} -> {local_dir}")

snapshot_download(
    repo_id=repo_id,
    local_dir=local_dir,
    # local_dir_use_symlinks=False  ← удалить, устарел
)

print("Done.")