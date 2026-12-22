#!/bin/bash
# r7 end to end on this PC (user approved 2026-12-16): trim pauses -> clip checks -> merge (merge_r7.py, r6 counts) -> train 30k (r6 recipe)
# -> copy + private upload (model and dataset) -> paired tests on seeds 205-208 with the new official rollout (queue_new.sh).
# Stops at the first failed step. Resumable: finished steps are skipped. Progress: logs_r7/build_r7.txt. Run under my_tools/robot_guard.sh.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
export ROS_DOMAIN_ID=87 ROS_LOCALHOST_ONLY=1 PYTHONUNBUFFERED=1
L=logs_r7; S=$L/build_r7.txt; R=datasets/fanii1; PY=.venv/bin/python
say() { echo "$(date '+%F %T') $*" >> $S; }
die() { say "FAILED: $*"; exit 1; }
say "build start"
# 1. trim pauses (same method as r5/r6; episodes keep their index)
for n in normal recovery aim_a_9901 aim_a_9902 aim_a_9903 aim_b_9921 corr_miss_hc_9911 corr_miss_pc corr_freeze_9811; do
  src=toyblocks_r7_$n; dst=${src}_trim
  if [ -f $R/$dst/meta/info.json ] && tail -n1 $L/trim_$n.log 2>/dev/null | command grep -q '^OK'; then continue; fi
  [ -e $R/$dst ] && mv $R/$dst $R/${dst}_partial_$(date +%H%M)
  nice -n 10 $PY my_tools/trim_dataset.py $src $dst > $L/trim_$n.log 2>&1
  tail -n1 $L/trim_$n.log | command grep -q '^OK' || die "trim $n: $(tail -n1 $L/trim_$n.log)"
  say "trim $n: $(tail -n1 $L/trim_$n.log)"
done
# 2. clip checks (writes meta/exclude.json) for aim clips and corrections, as for r6
$PY my_tools/check_new_clips.py toyblocks_r7_aim_a_9901_trim toyblocks_r7_aim_a_9902_trim toyblocks_r7_aim_a_9903_trim toyblocks_r7_aim_b_9921_trim \
  toyblocks_r7_corr_miss_hc_9911_trim toyblocks_r7_corr_miss_pc_trim toyblocks_r7_corr_freeze_9811_trim > $L/check_r7.log 2>&1 || die "checks"
say "checks: $(command grep -c excluded $L/check_r7.log) datasets checked; $(command grep excluded $L/check_r7.log | awk '{s+=$3} END {print s}') clips excluded"
# 3. merge
if ! { [ -f $R/toyblocks_r7/meta/info.json ] && command grep -q '^OK' $L/merge_r7.log 2>/dev/null; }; then
  [ -e $R/toyblocks_r7 ] && mv $R/toyblocks_r7 $R/toyblocks_r7_partial_$(date +%H%M)
  nice -n 10 $PY my_tools/merge_r7.py > $L/merge_r7.log 2>&1
  command grep -q '^OK' $L/merge_r7.log || die "merge: $(tail -n2 $L/merge_r7.log | tr '\n' ' ')"
fi
say "merge: $(command grep '^OK' $L/merge_r7.log)"
rm -rf $R/toyblocks_r7_*_trim_clean   # temporary copies made by merge_r7.py (delete_episodes); the merged dataset is checked above
say "disk free: $(df -h . | tail -1 | awk '{print $4}')"
# 4. train (same recipe as r6: train_patched.py, batch 32, 30,000 steps, seed 1000)
if ! { tail -n1 $L/train_r7.log 2>/dev/null | command grep -q '^exit=0$' && command grep -q "End of training" $L/train_r7.log; }; then
  [ -e outputs/train/smolvla_toyblocks_r7 ] && mv outputs/train/smolvla_toyblocks_r7 outputs/train/smolvla_toyblocks_r7_aborted_$(date +%H%M)
  say "training start"
  bash my_tools/train_r7.sh
  tail -n1 $L/train_r7.log | command grep -q '^exit=0$' && command grep -q "End of training" $L/train_r7.log || die "training: $(tail -n3 $L/train_r7.log | tr '\n' ' ')"
fi
say "training done"
# 5. copy the final model, upload model and dataset privately, check the model hash
M=outputs/train/smolvla_toyblocks_r7/checkpoints/030000/pretrained_model
[ -f $M/model.safetensors ] || die "no 030000 checkpoint"
mkdir -p checkpoints/smolvla_toyblocks_r7 && cp $M/* checkpoints/smolvla_toyblocks_r7/
( set -a; . ./.env.local; set +a; $PY - <<'P' ) > $L/upload_r7.log 2>&1 || die "upload: $(tail -n2 $L/upload_r7.log | tr '\n' ' ')"
import hashlib
from huggingface_hub import HfApi
a = HfApi()
h = hashlib.sha256(open('checkpoints/smolvla_toyblocks_r7/model.safetensors', 'rb').read()).hexdigest()
a.create_repo('fanii1/smolvla_toyblocks_r7', private=True, exist_ok=True)
a.upload_folder(repo_id='fanii1/smolvla_toyblocks_r7', folder_path='checkpoints/smolvla_toyblocks_r7', commit_message='SmolVLA r7, 30,000 steps')
i = a.model_info('fanii1/smolvla_toyblocks_r7', files_metadata=True)
r = [s.lfs.sha256 for s in i.siblings if s.rfilename == 'model.safetensors'][0]
assert h == r, (h, r)
print('MODEL commit', i.sha, 'private', i.private, 'sha256 match', h == r, flush=True)
a.create_repo('fanii1/toyblocks_r7', repo_type='dataset', private=True, exist_ok=True)
a.upload_folder(repo_id='fanii1/toyblocks_r7', repo_type='dataset', folder_path='datasets/fanii1/toyblocks_r7', commit_message='toyblocks_r7: green grasp target 1 cm forward; r6 counts')
d = a.dataset_info('fanii1/toyblocks_r7')
print('DATASET commit', d.sha, 'private', d.private)
P
say "upload: $(command grep -E 'MODEL|DATASET' $L/upload_r7.log | tr '\n' ' ')"
# 6. paired tests with the new official rollout, same seeds as r6 (205/206 on hucenrotia-ai, 207/208 here; same starts per seed)
my_tools/queue_new.sh r7:207 r7:208 r7:205 r7:206
say "tests: $(command grep ' r7 seed ' logs_fair/summary_new_pc.txt | tail -4 | awk '{print $4, $NF}' | tr '\n' ' ')"
say "ALL DONE"
