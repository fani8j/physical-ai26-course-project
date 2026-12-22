#!/bin/bash
# After r6 training on this PC: copy the final model to checkpoints/, upload model and dataset (both private), verify the model hash.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
until command grep -q FINISHED logs_r6/guard_train.txt; do sleep 20; done
tail -n1 logs_r6/train_r6.log | command grep -q '^exit=0$' && command grep -q "End of training" logs_r6/train_r6.log || { echo "TRAINING FAILED"; exit 1; }
M=outputs/train/smolvla_toyblocks_r6/checkpoints/030000/pretrained_model
[ -f $M/model.safetensors ] || { echo "no 30000 checkpoint"; exit 1; }
mkdir -p checkpoints/smolvla_toyblocks_r6 && cp $M/* checkpoints/smolvla_toyblocks_r6/
set -a; . ./.env.local; set +a
.venv/bin/python - <<'P' 2>&1 | command grep -viE "warn|it/s|B/s"
import hashlib
from huggingface_hub import HfApi
a=HfApi()
h=hashlib.sha256(open('checkpoints/smolvla_toyblocks_r6/model.safetensors','rb').read()).hexdigest()
a.create_repo('fanii1/smolvla_toyblocks_r6',private=True,exist_ok=True)
c=a.upload_folder(repo_id='fanii1/smolvla_toyblocks_r6',folder_path='checkpoints/smolvla_toyblocks_r6',commit_message='SmolVLA r6, 30,000 steps')
i=a.model_info('fanii1/smolvla_toyblocks_r6',files_metadata=True)
r=[s.lfs.sha256 for s in i.siblings if s.rfilename=='model.safetensors'][0]
print('MODEL commit',i.sha,'private',i.private,'sha256',h,'match',h==r,flush=True)
a.create_repo('fanii1/toyblocks_r6',repo_type='dataset',private=True,exist_ok=True)
a.upload_folder(repo_id='fanii1/toyblocks_r6',repo_type='dataset',folder_path='datasets/fanii1/toyblocks_r6',commit_message='toyblocks_r6: r5 + 401 aim clips + 64 miss + 22 freeze corrections')
print('DATASET commit',a.dataset_info('fanii1/toyblocks_r6').sha)
P
echo DONE
