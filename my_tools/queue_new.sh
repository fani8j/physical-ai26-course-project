#!/bin/bash
# queue_new.sh model:seed ... : new-rollout tests on this PC, one line per run in logs_fair/summary_new_pc.txt. A run counts with "Final success rate [k/50]" and exit=0.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
for job in "$@"; do m=${job%%:*}; s=${job##*:}; d=logs_eval/new_${m}_s$s
  if [ -f $d/run.log ] && tail -n1 $d/run.log | command grep -q '^exit=0$'; then continue; fi
  [ -e $d ] && mv $d ${d}_aborted_$(date +%H%M)
  t0=$(date +%s); n=${NENV:-10}; my_tools/eval_rec.sh checkpoints/smolvla_toyblocks_$m $s $n 50 50 $d
  if ! tail -n1 $d/run.log | command grep -q '^exit=0$' && [ $n != 6 ]; then  # e.g. out of GPU memory: redo with the old 6 envs
    mv $d ${d}_failed_env$n; n=6; t0=$(date +%s); my_tools/eval_rec.sh checkpoints/smolvla_toyblocks_$m $s 6 50 50 $d; fi
  echo "$(date '+%F %T') $m seed $s $(tail -n1 $d/run.log) envs $n minutes $(( ($(date +%s)-t0)/60 )) $(command grep 'Final success' $d/run.log | tail -1 | cut -c1-60)" >> logs_fair/summary_new_pc.txt
done
