#!/bin/bash
# r7 data on hucenrotia-ai (green target 1 cm forward, see green_target.py): aim clips (as toyblocks_aim_pc_a and _b for r6),
# One dataset per seed, so a killed run only loses its own seed. Start detached: setsid nohup my_tools/collect_r7_hucen.sh > logs_r7/hucen.out 2>&1 < /dev/null &
# then the miss corrections from the r5 failure snapshots (as toyblocks_corr_r5_trim_a: CORR_ONLY=miss, first 10 rounds).
# Resumable: a run whose log ends with exit=0 is skipped. Summary: logs_r7/summary_hucen.txt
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
  echo "$(date '+%F %T') $repo seed $s: $b -> $(n $repo) episodes, $(tail -1 $log)" >> $L/summary_hucen.txt
  tail -1 $log | grep -q '^exit=0$'
}
for s in 9901 9902 9903; do run fanii1/toyblocks_r7_aim_a_$s $s 20 my_tools/generate_aim.py || exit 1; done
run fanii1/toyblocks_r7_aim_b_9921 9921 12 my_tools/generate_aim.py AIM_YAW_ERR=0.7 AIM_PLAN=G,G,G,G,G,G,G,G,G,G,G,G || exit 1
S=logs_r5/capture_r5_9300,logs_r5/capture_r5_9301,logs_r5/capture_r5_9302
run fanii1/toyblocks_r7_corr_miss_hc_9911 9911 10 my_tools/generate_corrections.py CORR_ONLY=miss CORR_MAX_ROUNDS=10 CORR_SNAPSHOTS=$S || exit 1
echo "$(date '+%F %T') ALL DONE" >> $L/summary_hucen.txt
