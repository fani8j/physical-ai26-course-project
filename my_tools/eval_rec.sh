#!/bin/bash
# eval_rec.sh <checkpoint> <seed> <num_envs> <horizon> <rounds> <outdir>
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source scripts/sim_env.sh >/dev/null
export ROS_DOMAIN_ID=87 ROS_LOCALHOST_ONLY=1 PYTHONUNBUFFERED=1 REC_DIR="$6"
mkdir -p "$6"
python -u my_tools/rollout_record.py --task=eval/toy_blocks_collection_eval.py --policy_type=lerobot-smolvla \
  --policy_checkpoint_path="$1" --device=cuda --enable_cameras --headless \
  --seed="$2" --num_envs="$3" --policy_action_horizon="$4" --eval_rounds="$5" > "$6/run.log" 2>&1
echo "exit=$?" >> "$6/run.log"
