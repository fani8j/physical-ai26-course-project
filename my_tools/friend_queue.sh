#!/bin/bash
# friend_queue.sh: test cssam's public models (downloaded to the Passport) on the official eval, seeds 205 then 206,
# 6 envs, 50 episodes each, each model at its own checkpoint action horizon. Pairs with logs_eval/new_r8_s205/206.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source scripts/sim_env.sh >/dev/null
export ROS_DOMAIN_ID=87 ROS_LOCALHOST_ONLY=1 PYTHONUNBUFFERED=1
M="/media/farhan/My Passport/cssam_models"; L=logs_eval/friend_queue.log
MODELS="act_toy_blocks_d1:lerobot-act:100 act_toy_blocks_d1_d2_full_150k:lerobot-act:100 act_toy_blocks_d1_d2_full_photo_150k:lerobot-act:100 diffusion_fixed_d1_d2_full_60k:lerobot-diffusion:48 smolvla_unfrozen_d1_d2_full_30k:lerobot-smolvla:50 smolvla_base_d1_d2_full_30k:lerobot-smolvla:50"
for s in 205 206; do for spec in $MODELS; do
  IFS=: read -r m t h <<<"$spec"; d="logs_eval/friend_${m}_s$s"
  if [ -f "$d/run.log" ] && grep -q "exit=0" "$d/run.log"; then continue; fi
  rm -rf "$d"; mkdir -p "$d"; echo "$(date +%T) start $m s$s ($t h=$h)" >> "$L"
  REC_DIR="$d" python -u my_tools/rollout_record.py --task=eval/toy_blocks_collection_eval.py --policy_type=$t \
    --policy_checkpoint_path="$M/$m" --device=cuda --enable_cameras --headless --seed=$s --num_envs=6 \
    --policy_action_horizon=$h --eval_rounds=50 > "$d/run.log" 2>&1
  echo "exit=$?" >> "$d/run.log"
  echo "$(date +%T) end $m s$s $(grep -o 'Final success rate.*' "$d/run.log") $(tail -1 "$d/run.log")" >> "$L"
done; done
echo "$(date +%T) ALL DONE" >> "$L"
