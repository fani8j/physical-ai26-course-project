#!/bin/bash
# Fair tests on this PC. Takes the first unfinished run whose checkpoint is here; fetches the r5 model when it is on Hugging Face.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
L=logs_fair/queue2.txt; fails=0
get_r5() {
  [ -d checkpoints/smolvla_toyblocks_r5 ] && return
  ( set -a; source .env.local; set +a
    .venv-train/bin/python - <<'P'
import os, sys
from huggingface_hub import HfApi, snapshot_download
a = HfApi(); r = a.whoami()["name"] + "/smolvla_toyblocks_r5"
if not a.repo_exists(r) or "model.safetensors" not in a.list_repo_files(r): sys.exit(0)
sha = a.model_info(r).sha
t = "checkpoints/.r5_download"
snapshot_download(r, revision=sha, local_dir=t)
os.rename(t, "checkpoints/smolvla_toyblocks_r5"); print("downloaded r5", sha)
P
  ) >> $L 2>&1
}
while :; do
  get_r5; next=""; open=0
  for j in r4:201 r5:201 r4:202 r5:202 r5h25:301 r5h25:302 r3:103 r2:103 r4:104 r3:104 r2:104; do
    m=${j%:*}; s=${j#*:}; o=logs_eval/fair_${m}_s$s
    grep -qs "Final success rate" $o/run.log && continue
    open=1; [ -d checkpoints/smolvla_toyblocks_${m%h25} ] && { next=$j; break; }
  done
  [ $open = 0 ] && { echo "$(date '+%F %T') ALL DONE" >> $L; exit 0; }
  [ -e logs_fair/STOP ] && { echo "$(date '+%F %T') stopped" >> $L; exit 0; }
  [ -z "$next" ] && { sleep 120; continue; }
  m=${next%:*}; s=${next#*:}; o=logs_eval/fair_${m}_s$s
  [ -e $o ] && mv $o ${o}_aborted_$(date +%s)
  echo "$(date '+%F %T') start $m $s" >> $L
  h=50; [[ $m == *h25 ]] && h=25
  my_tools/eval_rec.sh checkpoints/smolvla_toyblocks_${m%h25} $s 6 $h 50 $o
  echo "$(date '+%F %T') $m seed $s $(tail -1 $o/run.log) $(grep -o 'Final.*' $o/run.log)" | tee -a $L >> logs_fair/summary.txt
  grep -qs "Final success rate" $o/run.log || { fails=$((fails+1)); [ $fails -ge 3 ] && { echo "3 failures, stopping" >> $L; exit 1; }; }
done
