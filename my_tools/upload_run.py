"""upload_run.py <folder>... : upload recording folders (e.g. logs_eval/hc_r5_s203_retry1) plus logs_fair/summary_hucen.txt,
after_train.log and queue_hucen.log to the PRIVATE dataset repo fanii1/toyblocks_tools, folder paths kept, in ONE commit
(parent_commit given: a concurrent commit makes it retry on the new head). Text files are scanned for token patterns first.
Token only from the environment (source .env.local); never printed. Prints commit, file count, total size, size check."""
import os
import re
import sys

from huggingface_hub import CommitOperationAdd, HfApi

REPO = "fanii1/toyblocks_tools"
EXTRA = ["logs_fair/summary_hucen.txt", "logs_fair/after_train.log", "logs_fair/queue_hucen.log"]
PAT = re.compile(rb"hf_[A-Za-z0-9]{20,}|wandb_v1_[A-Za-z0-9]+|[0-9a-f]{40}.{0,3}wandb", re.I)
paths = []
for folder in sys.argv[1:]:
    for root, _, files in os.walk(folder):
        for f in files:
            paths.append(os.path.join(root, f))
paths += [p for p in EXTRA if os.path.exists(p)]
for p in paths:
    if p.endswith((".log", ".txt", ".jsonl")) and PAT.search(open(p, "rb").read()):
        sys.exit(f"token-like text in {p}, nothing uploaded")
api = HfApi()
assert api.dataset_info(REPO).private
for attempt in range(3):
    head = api.dataset_info(REPO).sha
    try:
        c = api.create_commit(REPO, [CommitOperationAdd(p, p) for p in paths], repo_type="dataset", parent_commit=head,
                              commit_message="eval recordings: " + ", ".join(os.path.basename(f.rstrip("/")) for f in sys.argv[1:]))
        break
    except Exception as e:  # concurrent commit on the repo: retry on the new head
        print("retry", attempt, type(e).__name__)
else:
    sys.exit("upload failed")
info = api.dataset_info(REPO, files_metadata=True)
sz = {s.rfilename: s.size for s in info.siblings}
bad = [(p, sz.get(p), os.path.getsize(p)) for p in paths if sz.get(p) != os.path.getsize(p)]
total = sum(os.path.getsize(p) for p in paths)
print(f"commit {c.oid} private {info.private} files {len(paths)} total {total / 1e6:.1f} MB size mismatches {bad}")
