#!/bin/bash
# r8 end to end on this PC (user asked 2026-12-17): wait for the r7 captures (9604-9606 here, 9601-9603 from hucenrotia-ai via the private
# HF repo fanii1/toyblocks_tools) -> corrections from all snapshots (green target as r7, seed 9611) -> trim -> clip checks -> merge
# (toyblocks_r7 + corrections) -> train 30k (r7 recipe) -> copy + private upload -> tests r8 on seeds 205-209 here (210-212 on hucenrotia-ai).
# Stops at the first failed step. Resumable: finished steps are skipped. Progress: logs_r8/build_r8.txt. Run under my_tools/robot_guard.sh.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
export ROS_DOMAIN_ID=87 ROS_LOCALHOST_ONLY=1 PYTHONUNBUFFERED=1
L=logs_r8; mkdir -p $L; S=$L/build_r8.txt; R=datasets/fanii1; PY=.venv/bin/python
say() { echo "$(date '+%F %T') $*" >> $S; }
die() { say "FAILED: $*"; exit 1; }
say "build start"
# 1. captures
until command grep -q "CAPTURE LOCAL DONE" logs_r7/capture_local_summary.txt 2>/dev/null; do sleep 60; done
for s in 9604 9605 9606; do [ "$(tail -1 logs_r7/capture_r7_$s/run.log)" = "exit=0" ] || die "local capture $s"; done
until [ -f logs_r7/capture_r7_9603/run.log ] && [ "$(tail -1 logs_r7/capture_r7_9603/run.log)" = "exit=0" ]; do
  ( set -a; . ./.env.local; set +a; $PY - <<'P' ) >> $L/fetch_hc.log 2>&1
import shutil
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download
a = HfApi(); fs = a.list_repo_files('fanii1/toyblocks_tools', repo_type='dataset')
want = [f'logs_r7/capture_r7_{s}' for s in (9601, 9602, 9603)]
if all(f'{w}/run.log' in fs and f'{w}/snapshots.jsonl' in fs for w in want):
    p = snapshot_download('fanii1/toyblocks_tools', repo_type='dataset', allow_patterns=[f'{w}/*' for w in want], local_dir='logs_eval/.hc_r8')
    for w in want:
        assert open(f'{p}/{w}/run.log').read().strip().endswith('exit=0'), w
    for w in want:
        if not Path(w).exists():
            shutil.copytree(f'{p}/{w}', w)
    print('fetched', want, flush=True)
else:
    print('waiting for hucenrotia upload', flush=True)
P
  [ -f logs_r7/capture_r7_9603/run.log ] || sleep 300
done
SN=$(echo logs_r7/capture_r7_960{1,2,3,4,5,6} | tr ' ' ',')
say "captures: $(cat logs_r7/capture_r7_960?/snapshots.jsonl | wc -l) snapshots from 300 episodes"
# 2. corrections (both triggers, crowded starts skipped, as before)
log=$L/corr_9611.log
if ! { [ -f $log ] && tail -1 $log | command grep -q '^exit=0$'; }; then
  [ -e $R/toyblocks_r8_corr ] && mv $R/toyblocks_r8_corr $R/toyblocks_r8_corr_partial_$(date +%H%M)
  N=$($PY my_tools/corr_rounds.py $SN 2>>$L/corr_plan.txt) || die "plan"
  say "corrections: $N rounds"
  ( source scripts/sim_env.sh >/dev/null; export GREEN_GRASP_OFFSET=-0.005,0.0 CORR_SNAPSHOTS=$SN
    python -u my_tools/green_target.py my_tools/generate_corrections.py --task HCIS-ToyBlocksCollection-SingleArm-v0 --num_envs 6 \
      --num_demos $((6 * N)) --device cuda --enable_cameras --headless --seed 9611 --record --use_lerobot_recorder \
      --lerobot_dataset_repo_id fanii1/toyblocks_r8_corr > $log 2>&1; echo "exit=$?" >> $log )
  tail -1 $log | command grep -q '^exit=0$' || die "corrections: $(tail -3 $log | tr '\n' ' ')"
fi
say "corrections: $(command grep -oP '"total_episodes": \K\d+' $R/toyblocks_r8_corr/meta/info.json) episodes saved"
# 3. trim + checks
if ! { [ -f $R/toyblocks_r8_corr_trim/meta/info.json ] && tail -n1 $L/trim_corr.log 2>/dev/null | command grep -q '^OK'; }; then
  [ -e $R/toyblocks_r8_corr_trim ] && mv $R/toyblocks_r8_corr_trim $R/toyblocks_r8_corr_trim_partial_$(date +%H%M)
  nice -n 10 $PY my_tools/trim_dataset.py toyblocks_r8_corr toyblocks_r8_corr_trim > $L/trim_corr.log 2>&1
  tail -n1 $L/trim_corr.log | command grep -q '^OK' || die "trim: $(tail -n1 $L/trim_corr.log)"
fi
say "trim: $(tail -n1 $L/trim_corr.log)"
$PY my_tools/check_new_clips.py toyblocks_r8_corr_trim > $L/check_r8.log 2>&1 || die "checks"
say "checks: $(command grep excluded $L/check_r8.log)"
# 4. merge
if ! { [ -f $R/toyblocks_r8/meta/info.json ] && command grep -q '^OK' $L/merge_r8.log 2>/dev/null; }; then
  [ -e $R/toyblocks_r8 ] && mv $R/toyblocks_r8 $R/toyblocks_r8_partial_$(date +%H%M)
  nice -n 10 $PY my_tools/merge_r8.py > $L/merge_r8.log 2>&1
  command grep -q '^OK' $L/merge_r8.log || die "merge: $(tail -n2 $L/merge_r8.log | tr '\n' ' ')"
fi
say "merge: $(command grep -E '^(corrections added|OK)' $L/merge_r8.log | tr '\n' ' ')"
rm -rf $R/toyblocks_r8_corr_trim_clean
say "disk free: $(df -h . | tail -1 | awk '{print $4}')"
# 5. train
if ! { tail -n1 $L/train_r8.log 2>/dev/null | command grep -q '^exit=0$' && command grep -q "End of training" $L/train_r8.log; }; then
  [ -e outputs/train/smolvla_toyblocks_r8 ] && mv outputs/train/smolvla_toyblocks_r8 outputs/train/smolvla_toyblocks_r8_aborted_$(date +%H%M)
  say "training start"
  bash my_tools/train_r8.sh
  tail -n1 $L/train_r8.log | command grep -q '^exit=0$' && command grep -q "End of training" $L/train_r8.log || die "training: $(tail -n3 $L/train_r8.log | tr '\n' ' ')"
fi
say "training done"
# 6. copy + private upload (model, dataset), hash check
M=outputs/train/smolvla_toyblocks_r8/checkpoints/030000/pretrained_model
[ -f $M/model.safetensors ] || die "no 030000 checkpoint"
mkdir -p checkpoints/smolvla_toyblocks_r8 && cp $M/* checkpoints/smolvla_toyblocks_r8/
( set -a; . ./.env.local; set +a; $PY - <<'P' ) > $L/upload_r8.log 2>&1 || die "upload: $(tail -n2 $L/upload_r8.log | tr '\n' ' ')"
import hashlib
from huggingface_hub import HfApi
a = HfApi()
h = hashlib.sha256(open('checkpoints/smolvla_toyblocks_r8/model.safetensors', 'rb').read()).hexdigest()
a.create_repo('fanii1/smolvla_toyblocks_r8', private=True, exist_ok=True)
a.upload_folder(repo_id='fanii1/smolvla_toyblocks_r8', folder_path='checkpoints/smolvla_toyblocks_r8', commit_message='SmolVLA r8, 30,000 steps')
i = a.model_info('fanii1/smolvla_toyblocks_r8', files_metadata=True)
r = [s.lfs.sha256 for s in i.siblings if s.rfilename == 'model.safetensors'][0]
assert h == r, (h, r)
print('MODEL commit', i.sha, 'private', i.private, 'sha256', h, flush=True)
a.create_repo('fanii1/toyblocks_r8', repo_type='dataset', private=True, exist_ok=True)
a.upload_folder(repo_id='fanii1/toyblocks_r8', repo_type='dataset', folder_path='datasets/fanii1/toyblocks_r8', commit_message='toyblocks_r8: r7 + corrections from r7 failures')
d = a.dataset_info('fanii1/toyblocks_r8')
print('DATASET commit', d.sha, 'private', d.private)
P
say "upload: $(command grep -E 'MODEL|DATASET' $L/upload_r8.log | tr '\n' ' ')"
# 7. tests (6 envs: as fast as 10 here); hucenrotia-ai runs r8 on 210-212 and r7 on 209-212
NENV=6 my_tools/queue_new.sh r8:207 r8:208 r8:205 r8:206 r8:209
say "tests: $(command grep ' r8 seed ' logs_fair/summary_new_pc.txt | tail -5 | awk '{print $4, $NF}' | tr '\n' ' ')"
say "ALL DONE"
