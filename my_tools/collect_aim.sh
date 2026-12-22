#!/bin/bash
# Single run (test seeds 9200-9299):
#   collect_aim.sh <repo_id> <seed> <num_envs> <rounds> <plan e.g. G,R,G,B> <logfile> [extra generate flags]
# Several seeds into ONE dataset, resumable (the large collection; AIM_PLAN and the other AIM_* variables are inherited, defaults in generate_aim.py):
#   collect_aim.sh --many <repo_id> <num_envs> <rounds per seed> <logdir> <seed> [<seed> ...]
#   Every seed is one run of <rounds> rounds; the first run creates the dataset, the next ones add to it (--resume, --num_demos = episodes so far + envs*rounds).
#   A seed whose log ends with exit=0 is skipped, so the same command can be repeated after an interruption. A seed whose run was interrupted
#   (log without exit=0) is moved to <log>.partial<k> and run again with seed + 1000*k, so the same scenes are not recorded twice;
#   the episodes it had already saved stay in the dataset. Logs: <logdir>/aim_<seed>.log. Progress line per seed: <logdir>/aim_summary.txt.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
if [ "$1" = "--many" ]; then
  shift; REPO=$1; ENVS=$2; ROUNDS=$3; LOGDIR=$4; shift 4; mkdir -p "$LOGDIR"
  D=datasets/$REPO
  n() { [ -f $D/meta/info.json ] && grep -oP '"total_episodes": \K\d+' $D/meta/info.json || echo 0; }
  for s in "$@"; do
    L=$LOGDIR/aim_$s.log
    if [ -f "$L" ] && tail -n1 "$L" | grep -q '^exit=0$'; then echo "seed $s already done, skipped"; continue; fi
    k=0; es=$s
    if [ -f "$L" ]; then k=1; while [ -e "$L.partial$k" ]; do k=$((k+1)); done; mv "$L" "$L.partial$k"; es=$((s + 1000 * k)); fi
    b=$(n); x=(); [ "$b" -gt 0 ] && x=(--resume --num_demos $((b + ENVS * ROUNDS)))
    "$0" "$REPO" "$es" "$ENVS" "$ROUNDS" "${AIM_PLAN:-G,G,R,G,R,G,G,R,G,R,G,G,R,G,G,R,G,R,G,G}" "$L" "${x[@]}"
    echo "$(date '+%F %T') seed $s (run seed $es): $b -> $(n) episodes, $(tail -n1 "$L"), $(grep 'round .* done' "$L" | grep -oE 'saved [0-9]+/[0-9]+' | paste -sd' ')" >> "$LOGDIR/aim_summary.txt"
    tail -n1 "$L" | grep -q '^exit=0$' || exit 1
  done
  exit 0
fi
source scripts/sim_env.sh >/dev/null
export ROS_DOMAIN_ID=87 ROS_LOCALHOST_ONLY=1 PYTHONUNBUFFERED=1 AIM_PLAN="$5"
python -u my_tools/generate_aim.py --task HCIS-ToyBlocksCollection-SingleArm-v0 --num_envs "$3" --num_demos $(( $3 * $4 )) \
  --device cuda --enable_cameras --headless --seed "$2" --record --use_lerobot_recorder --lerobot_dataset_repo_id "$1" "${@:7}" > "$6" 2>&1
echo "exit=$?" >> "$6"
