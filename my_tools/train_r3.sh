#!/bin/bash
# same recipe as smolvla_toyblocks_r2, dataset toyblocks_r3
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
set -a; source .env.local; set +a; export PYTHONUNBUFFERED=1
FEATURES='{"observation.state":{"type":"STATE","shape":[9]},"observation.images.front":{"type":"VISUAL","shape":[3,480,640]},"observation.images.wrist":{"type":"VISUAL","shape":[3,480,640]}}'
nice -n 10 .venv-train/bin/lerobot-train --dataset.repo_id=fanii1/toyblocks_r3 --dataset.root=datasets/fanii1/toyblocks_r3 --policy.path=checkpoints/smolvla_base_clean --policy.device=cuda "--policy.input_features=$FEATURES" --policy.push_to_hub=false --batch_size=32 --num_workers=8 --steps=20000 --save_freq=5000 --log_freq=100 --seed=1000 --output_dir=outputs/train/smolvla_toyblocks_r3 --job_name=smolvla_toyblocks_r3 --wandb.enable=true --wandb.project=physical-ai-toyblocks > logs_r3/train_r3.log 2>&1
echo "exit=$?" >> logs_r3/train_r3.log
