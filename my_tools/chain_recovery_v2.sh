#!/bin/bash
# chain_recovery_v2.sh <repo_id> <num_envs> <seed:plan> [<seed:plan> ...]  one 4-round run per item, same dataset
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
ID=$1; N=$2; shift 2; D=datasets/$ID; T=$(basename $ID); mkdir -p logs_r3
n() { [ -f $D/meta/info.json ] && grep -oP '"total_episodes": \K\d+' $D/meta/info.json || echo 0; }
for it in "$@"; do
  s=${it%%:*}; plan=${it#*:}; b=$(n); x=(); [ "$b" -gt 0 ] && x=(--resume --num_demos $((b + N * 4)))
  my_tools/collect_recovery_v2.sh $ID $s $N 4 "$plan" logs_r3/${T}_$s.log "${x[@]}"
  echo "$(date '+%F %T') seed $s: $b -> $(n) episodes, $(tail -1 logs_r3/${T}_$s.log), $(grep 'Round done' logs_r3/${T}_$s.log | grep -oE '[0-9]+/[0-9]+' | paste -sd' ')" >> logs_r3/${T}_summary.txt
  tail -1 logs_r3/${T}_$s.log | grep -q '^exit=0$' || exit 1
done
