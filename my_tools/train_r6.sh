#!/bin/bash
# same recipe as train_r5.sh (SmolVLA from checkpoints/smolvla_base_clean, batch 32, 8 workers, seed 1000; 30,000 steps instead of 20,000 because toyblocks_r6 has ~1.5x the frames (same ~1.2 passes over the data),
# W&B project physical-ai-toyblocks), dataset toyblocks_r6, started through my_tools/train_patched.py (SmolVLA padding mask fix) instead of lerobot-train.
# Not started yet: needs the merged dataset (my_tools/merge_r6.py) and a review.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
mkdir -p logs_r6
set -a; source .env.local; set +a; export PYTHONUNBUFFERED=1
PY=.venv-train/bin/python; [ -x "$PY" ] || PY=.venv/bin/python
FEATURES='{"observation.state":{"type":"STATE","shape":[9]},"observation.images.front":{"type":"VISUAL","shape":[3,480,640]},"observation.images.wrist":{"type":"VISUAL","shape":[3,480,640]}}'
nice -n 10 $PY my_tools/train_patched.py --dataset.repo_id=fanii1/toyblocks_r6 --dataset.root=datasets/fanii1/toyblocks_r6 --policy.path=checkpoints/smolvla_base_clean --policy.device=cuda "--policy.input_features=$FEATURES" --policy.push_to_hub=false --batch_size=32 --num_workers=8 --steps=30000 --save_freq=10000 --log_freq=100 --seed=1000 --output_dir=outputs/train/smolvla_toyblocks_r6 --job_name=smolvla_toyblocks_r6 --wandb.enable=true --wandb.project=physical-ai-toyblocks > logs_r6/train_r6.log 2>&1
echo "exit=$?" >> logs_r6/train_r6.log
