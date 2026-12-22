#!/bin/bash
# waits for training, then runs the same 50-episode test as the baseline (seed 43, 6 envs, horizon 50) on a copy of the model
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
until grep -q '^exit=' logs_r3/train_r3.log; do sleep 10; done
tail -1 logs_r3/train_r3.log | grep -q '^exit=0$' || { echo "training failed" > logs_r3/after_train.txt; exit 1; }
sleep 20; cp -rL outputs/train/smolvla_toyblocks_r3/checkpoints/020000/pretrained_model checkpoints/smolvla_toyblocks_r3 || exit 1
date > logs_r3/after_train.txt
nice -n 10 my_tools/eval_rec.sh checkpoints/smolvla_toyblocks_r3 43 6 50 50 logs_eval/r3_s43_h50
date >> logs_r3/after_train.txt
