#!/bin/bash
# r7 DAgger capture on this PC: seeds 9604-9606, 50 episodes each, CAP_MAX_MISS=4, 6 envs, horizon 50.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
export CAP_MAX_MISS=4 ROS_DOMAIN_ID=87 ROS_LOCALHOST_ONLY=1
S=logs_r7/capture_local_summary.txt
for seed in 9604 9605 9606; do
  d=logs_r7/capture_r7_$seed
  if [ -f "$d/run.log" ] && [ "$(tail -1 "$d/run.log")" = "exit=0" ]; then echo "$(date '+%F %T') seed $seed already done, skip" >> $S; continue; fi
  for try in 1 2; do
    while [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -lt 7500 ]; do sleep 60; done
    [ -d "$d" ] && mv "$d" "${d}_fail$(date +%s)"
    bash my_tools/capture_failures.sh checkpoints/smolvla_toyblocks_r7 $seed 6 50 50 "$d"
    last=$(tail -1 "$d/run.log")
    ep=$(wc -l < "$d/episodes.jsonl" 2>/dev/null || echo 0)
    sn=$(wc -l < "$d/snapshots.jsonl" 2>/dev/null || echo 0)
    mi=$(command grep -c '"trigger": "miss"' "$d/snapshots.jsonl" 2>/dev/null || echo 0)
    fr=$(command grep -c '"trigger": "freeze"' "$d/snapshots.jsonl" 2>/dev/null || echo 0)
    echo "$(date '+%F %T') seed $seed try $try $last episodes $ep snapshots $sn miss $mi freeze $fr" >> $S
    [ "$last" = "exit=0" ] && break
  done
done
echo "$(date '+%F %T') CAPTURE LOCAL DONE" >> $S
