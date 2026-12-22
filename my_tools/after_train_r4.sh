#!/bin/bash
# waits for training, then runs the same 50-episode test as the baseline (seed 43, 6 envs, horizon 50) on a copy of the model
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
until grep -q '^exit=' logs_r4/train_r4.log; do sleep 10; done
tail -1 logs_r4/train_r4.log | grep -q '^exit=0$' || { echo "training failed" > logs_r4/after_train.txt; exit 1; }
sleep 20; cp -rL outputs/train/smolvla_toyblocks_r4/checkpoints/020000/pretrained_model checkpoints/smolvla_toyblocks_r4 || exit 1
date > logs_r4/after_train.txt
nice -n 10 my_tools/eval_rec.sh checkpoints/smolvla_toyblocks_r4 43 6 50 50 logs_eval/r4_s43_h50
date >> logs_r4/after_train.txt
# fair test (logs_fair/PROTOCOL.txt), models interleaved; waits while the real robot runs; "touch logs_fair/STOP" ends the queue after the current run
robot() { ps -eo args= | grep -E 'ros2_control_node|quest_dual_arm_teleop.py' | grep -vE 'grep|claude|/bin/(ba)?sh -c' >/dev/null; }
for s in 101 102 103 104; do for m in r4 r3 r2; do
  o=logs_eval/fair_${m}_s$s; grep -qs '^exit=0$' $o/run.log && continue
  while robot; do sleep 20; done; [ -e logs_fair/STOP ] && { echo "stopped before $m $s" >> logs_fair/summary.txt; exit; }
  nice -n 10 my_tools/eval_rec.sh checkpoints/smolvla_toyblocks_$m $s 6 50 50 $o
  echo "$(date '+%F %T') $m seed $s $(tail -1 $o/run.log) $(grep -o 'Final.*' $o/run.log)" >> logs_fair/summary.txt
done; done
