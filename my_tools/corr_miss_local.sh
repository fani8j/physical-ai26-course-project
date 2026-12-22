#!/bin/bash
# After the freeze corrections on this PC: the miss corrections that hucenrotia-ai does not do (logs_r6/miss_here.txt from miss_split.py 10), under the robot guard.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
until command grep -q "FINISHED" logs_r6/guard_freeze.txt; do sleep 15; done
export CORR_ONLY=miss CORR_SIDS="$(sed -n 1p logs_r6/miss_here.txt)"; N=$(sed -n 2p logs_r6/miss_here.txt)
exec my_tools/robot_guard.sh logs_r6/guard_miss.txt 10 my_tools/collect_corrections.sh fanii1/toyblocks_corr_r5_miss_pc 9412 6 "$N" logs_r5/capture_r5_9300,logs_r5/capture_r5_9301,logs_r5/capture_r5_9302 logs_r6/corr_miss_pc.log
