#!/bin/bash
# 180 recovery attempts on this PC (6 envs), separate dataset so it can be merged with any other collection.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
ID=fanii1/toyblocks_rec_local; D=datasets/$ID
n() { [ -f $D/meta/info.json ] && grep -oP '"total_episodes": \K\d+' $D/meta/info.json || echo 0; }
run() { # seed rounds plan
  local b=$(n) x=(); [ "$b" -gt 0 ] && x=(--resume --num_demos $((b + 6 * $2)))
  my_tools/collect_recovery.sh $ID $1 6 $2 "$3" logs_r3/local_$1.log "${x[@]}"
  echo "$(date '+%F %T') seed $1: $b -> $(n) episodes, $(tail -1 logs_r3/local_$1.log), rounds $(grep -c 'Round done' logs_r3/local_$1.log)/$2" >> logs_r3/local_summary.txt
  tail -1 logs_r3/local_$1.log | grep -q '^exit=0$' || exit 1
}
run 5001 8 "GB:near,GB:carry,-:near,G:near"
run 5002 8 "GB:near,B:near,GR:near,-:near"
run 5003 8 "GB:carry,G:carry,BR:near,-:carry"
run 5004 6 "GB:near,B:carry,GB:near"
