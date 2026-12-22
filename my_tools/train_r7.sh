#!/bin/bash
# r7: same recipe as train_r6.sh (SmolVLA base, batch 32, 8 workers, seed 1000, 30,000 steps, train_patched.py padding fix), dataset toyblocks_r7.
# Started by my_tools/build_r7.sh after merge_r7.py.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
mkdir -p logs_r7
set -a; source .env.local; set +a; export PYTHONUNBUFFERED=1
PY=.venv-train/bin/python; [ -x "$PY" ] || PY=.venv/bin/python
FEATURES='{"observation.state":{"type":"STATE","shape":[9]},"observation.images.front":{"type":"VISUAL","shape":[3,480,640]},"observation.images.wrist":{"type":"VISUAL","shape":[3,480,640]}}'
nice -n 10 $PY my_tools/train_patched.py --dataset.repo_id=fanii1/toyblocks_r7 --dataset.root=datasets/fanii1/toyblocks_r7 --policy.path=checkpoints/smolvla_base_clean --policy.device=cuda "--policy.input_features=$FEATURES" --policy.push_to_hub=false --batch_size=32 --num_workers=8 --steps=30000 --save_freq=10000 --log_freq=100 --seed=1000 --output_dir=outputs/train/smolvla_toyblocks_r7 --job_name=smolvla_toyblocks_r7 --wandb.enable=true --wandb.project=physical-ai-toyblocks > logs_r7/train_r7.log 2>&1
echo "exit=$?" >> logs_r7/train_r7.log
