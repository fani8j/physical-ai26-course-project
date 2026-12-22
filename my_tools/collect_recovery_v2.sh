#!/bin/bash
# collect_recovery.sh <repo_id> <seed> <num_envs> <rounds> <plan> <logfile> [extra generate.py flags, e.g. --resume]
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source scripts/sim_env.sh >/dev/null
export ROS_DOMAIN_ID=87 ROS_LOCALHOST_ONLY=1 PYTHONUNBUFFERED=1 REC_PLAN="$5"
python -u my_tools/generate_recovery_v2.py --task HCIS-ToyBlocksCollection-SingleArm-v0 --num_envs "$3" --num_demos $(( $3 * $4 )) \
  --device cuda --enable_cameras --headless --seed "$2" --record --use_lerobot_recorder --lerobot_dataset_repo_id "$1" "${@:7}" > "$6" 2>&1
echo "exit=$?" >> "$6"
