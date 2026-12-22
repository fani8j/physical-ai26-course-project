#!/bin/bash
# Remaining fair-test runs while the real robot is on (user decision 2026-12-14). Same tests as after_train_r4.sh, but: lowest priority,
# never on CPUs 0-7, first in line for the kernel's out-of-memory killer, and stopped by itself when free memory stays below 2 GB.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE
for s in 101 102 103 104; do for m in r4 r3 r2; do
  o=logs_eval/fair_${m}_s$s; grep -qs "Final success rate" $o/run.log && continue
  [ -e logs_fair/STOP ] && { echo "stopped before $m $s" >> logs_fair/beside_robot.txt; exit; }
  [ -e $o ] && mv $o ${o}_aborted_$(date +%s)
  setsid taskset -c 8-27 choom -n 1000 -- nice -n 19 my_tools/eval_rec.sh checkpoints/smolvla_toyblocks_$m $s 6 50 50 $o & p=$!
  sleep 1; g=$(ps -o pgid= -p $p | tr -d ' '); [ "$g" = "$p" ] || { echo "no own process group ($p/$g)" >> logs_fair/beside_robot.txt; exit 1; }
  echo "$(date '+%F %T') start $m $s group $g" >> logs_fair/beside_robot.txt; low=0
  while kill -0 $p 2>/dev/null; do
    a=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo); [ $a -lt 2048 ] && low=$((low+1)) || low=0
    [ $low -ge 4 ] && { echo "$(date '+%F %T') memory $a MB: stopping own group $g" >> logs_fair/beside_robot.txt; kill -INT -- -$g; sleep 20; kill -0 $p 2>/dev/null && kill -KILL -- -$g; exit 1; }
    sleep 2
  done; wait $p
  echo "$(date '+%F %T') $m seed $s $(tail -1 $o/run.log) $(grep -o 'Final.*' $o/run.log)" >> logs_fair/summary.txt
  grep -qs '^exit=0$' $o/run.log || exit 1
done; done
