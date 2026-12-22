#!/bin/bash
# stress_queue.sh: r8 under wider-than-official conditions (my_tools/stress_eval.py), 6 envs, horizon 50, 50 episodes.
# Run 0 uses the official ranges through the stress copy, as a check that the copy matches eval/ (pairs with new_r8_s205).
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source scripts/sim_env.sh >/dev/null
export ROS_DOMAIN_ID=87 ROS_LOCALHOST_ONLY=1 PYTHONUNBUFFERED=1
CK=checkpoints/smolvla_toyblocks_r8; L=logs_eval/stress_queue.log
run() {  # run NAME SEED POS INT CT
  local d="logs_eval/stress_r8_$1"
  if [ -f "$d/run.log" ] && grep -q "exit=0" "$d/run.log"; then return; fi
  rm -rf "$d"; mkdir -p "$d"; echo "$(date +%T) start $1 seed=$2 pos=$3 int=$4 ct=$5" >> "$L"
  STRESS_POS=$3 STRESS_INT=$4 STRESS_CT=$5 REC_DIR="$d" python -u my_tools/rollout_record.py \
    --task=my_tools/stress_eval.py --policy_type=lerobot-smolvla --policy_checkpoint_path="$CK" --device=cuda \
    --enable_cameras --headless --seed=$2 --num_envs=6 --policy_action_horizon=50 --eval_rounds=50 > "$d/run.log" 2>&1
  echo "exit=$?" >> "$d/run.log"
  echo "$(date +%T) end $1 $(grep -o 'Final success rate.*' "$d/run.log")" >> "$L"
}
run check_s205   205 0.03  2500,8000 3000,6500
run pos045_s301  301 0.045 2500,8000 3000,6500
run pos060_s302  302 0.06  2500,8000 3000,6500
run dimwarm_s303 303 0.03  2500,3000 3000,3500
run brcool_s304  304 0.03  7500,8000 6000,6500
echo "$(date +%T) ALL DONE" >> "$L"
