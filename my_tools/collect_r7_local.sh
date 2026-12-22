#!/bin/bash
# r7 data on this PC (green target 1 cm forward, see green_target.py): normal expert demos, then recovery demos (v2).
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
for s in 9801 9802 9803 9804; do run fanii1/toyblocks_r7_normal $s 8 scripts/datagen/generate.py || exit 1; done
P1="GB:near,B:near,GR:near,-:near"; P2="GB:near,GB:carry,B:near,B:carry"; P3="GB:near,GR:near,GB:carry,GR:carry"
for it in 9851:$P1 9852:$P1 9853:$P1 9854:$P2 9855:$P2 9856:$P3 9857:$P3 9858:-:near,G:near,-:carry,B:near; do
  run fanii1/toyblocks_r7_recovery ${it%%:*} 4 my_tools/generate_recovery_v2.py REC_PLAN=${it#*:} || exit 1
done
echo "$(date '+%F %T') ALL DONE" >> $L/summary_pc.txt
