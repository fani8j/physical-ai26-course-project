#!/bin/bash
# r8 was stopped at step 28,713 by the 09:30 rule (user, 2026-12-17); the user then asked to continue. Resume from the last saved
# checkpoint (020000, optimizer/scheduler/rng state included) to 30,000, appending to logs_r8/train_r8.log, then rerun build_r8.sh,
# which skips the finished steps and does the upload and the r8 tests.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
set -a; source .env.local; set +a; export PYTHONUNBUFFERED=1 ROS_DOMAIN_ID=87 ROS_LOCALHOST_ONLY=1
PY=.venv-train/bin/python; [ -x "$PY" ] || PY=.venv/bin/python
echo "$(date '+%F %T') training resume from $(readlink outputs/train/smolvla_toyblocks_r8/checkpoints/last)" >> logs_r8/build_r8.txt
echo "=== RESUME $(date) ===" >> logs_r8/train_r8.log
nice -n 10 $PY my_tools/train_patched.py --config_path=outputs/train/smolvla_toyblocks_r8/checkpoints/last/pretrained_model/train_config.json --resume=true >> logs_r8/train_r8.log 2>&1
echo "exit=$?" >> logs_r8/train_r8.log
tail -n1 logs_r8/train_r8.log | command grep -q '^exit=0$' && command grep -q "End of training" logs_r8/train_r8.log || { echo "$(date '+%F %T') FAILED: resume $(tail -n3 logs_r8/train_r8.log | tr '\n' ' ')" >> logs_r8/build_r8.txt; exit 1; }
exec bash my_tools/build_r8.sh
