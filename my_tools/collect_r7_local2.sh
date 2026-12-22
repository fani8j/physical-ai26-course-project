#!/bin/bash
# r7 data on this PC (green target 1 cm forward, see green_target.py): part 2: the correction clips (same snapshots and rounds as r6), after collect_r7_local.sh.
# Resumable: a run whose log ends with exit=0 is skipped. Summary: logs_r7/summary_pc.txt
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source scripts/sim_env.sh >/dev/null
export ROS_DOMAIN_ID=87 ROS_LOCALHOST_ONLY=1 PYTHONUNBUFFERED=1 GREEN_GRASP_OFFSET=-0.005,0.0
L=logs_r7; mkdir -p $L; N=6
n() { [ -f "datasets/$1/meta/info.json" ] && grep -oP '"total_episodes": \K\d+' "datasets/$1/meta/info.json" || echo 0; }
run() {  # run <repo> <seed> <rounds> <script> [VAR=value ...]
  local repo=$1 s=$2 r=$3 sc=$4; shift 4; local log=$L/$(basename $repo)_$s.log
  if [ -f $log ] && tail -1 $log | grep -q '^exit=0$'; then echo "skip $log"; return 0; fi
  local b=$(n $repo) x
  if [ "$b" -gt 0 ]; then x=(--resume --num_demos $((b + N * r))); else x=(--num_demos $((N * r))); fi
  env "$@" python -u my_tools/green_target.py $sc --task HCIS-ToyBlocksCollection-SingleArm-v0 --num_envs $N --device cuda \
    --enable_cameras --headless --seed $s --record --use_lerobot_recorder --lerobot_dataset_repo_id $repo "${x[@]}" > $log 2>&1
  echo "exit=$?" >> $log
  echo "$(date '+%F %T') $repo seed $s: $b -> $(n $repo) episodes, $(tail -1 $log)" >> $L/summary_pc.txt
  tail -1 $log | grep -q '^exit=0$'
}
until grep -q "ALL DONE" $L/summary_pc.txt 2>/dev/null; do sleep 20; done
S=logs_r5/capture_r5_9300,logs_r5/capture_r5_9301,logs_r5/capture_r5_9302
run fanii1/toyblocks_r7_corr_freeze 9811 8 my_tools/generate_corrections.py CORR_ONLY=freeze CORR_SNAPSHOTS=$S || exit 1
run fanii1/toyblocks_r7_corr_miss_pc 9812 $(sed -n 2p logs_r6/miss_here.txt) my_tools/generate_corrections.py CORR_ONLY=miss CORR_SNAPSHOTS=$S CORR_SIDS=$(sed -n 1p logs_r6/miss_here.txt) || exit 1
echo "$(date '+%F %T') PART 2 DONE" >> $L/summary_pc.txt
