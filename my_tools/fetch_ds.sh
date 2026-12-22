#!/bin/bash
# fetch_ds.sh <name> : download private HF dataset fanii1/<name> into datasets/
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1; set -a; . ./.env.local; set +a
nice .venv-train/bin/python - "$1" 2>/dev/null <<'P'
import sys
from huggingface_hub import HfApi,snapshot_download
n=sys.argv[1]
try: i=HfApi().dataset_info("fanii1/"+n)
except Exception as e: print(n,"not there yet",type(e).__name__); sys.exit(1)
if not any(r.name=="v3.0" for r in HfApi().list_repo_refs("fanii1/"+n,repo_type="dataset").tags): print(n,"upload not finished"); sys.exit(1)
snapshot_download("fanii1/"+n,repo_type="dataset",revision=i.sha,local_dir="datasets/fanii1/"+n);print(n,"private",i.private,i.sha)
P
