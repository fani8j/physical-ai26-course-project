#!/bin/bash
# collect_corrections.sh <repo_id> <seed> <num_envs> <rounds> <snapshots(,...)> <logfile> [extra generate flags, e.g. --resume]
# <rounds> = number of rounds in the plan ("[corr] plan: N rounds" is printed at the start); extra rounds record nothing.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
source scripts/sim_env.sh >/dev/null
export ROS_DOMAIN_ID=87 ROS_LOCALHOST_ONLY=1 PYTHONUNBUFFERED=1 CORR_SNAPSHOTS="$5"
python -u my_tools/generate_corrections.py --task HCIS-ToyBlocksCollection-SingleArm-v0 --num_envs "$3" --num_demos $(( $3 * $4 )) \
  --device cuda --enable_cameras --headless --seed "$2" --record --use_lerobot_recorder --lerobot_dataset_repo_id "$1" "${@:7}" > "$6" 2>&1
echo "exit=$?" >> "$6"
