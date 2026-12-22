#!/bin/bash
# Waits for the aim collection on this PC, then records the freeze corrections (39 r5 snapshots, 8 rounds of 6) under the robot guard.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
until command grep -q "FINISHED" logs_r6/guard_collect.txt; do sleep 15; done
command grep -q "FINISHED exit=0" logs_r6/guard_collect.txt || { echo "aim collection failed, not started"; exit 1; }
export CORR_ONLY=freeze
exec my_tools/robot_guard.sh logs_r6/guard_freeze.txt 10 my_tools/collect_corrections.sh fanii1/toyblocks_corr_r5_freeze 9411 6 8 logs_r5/capture_r5_9300,logs_r5/capture_r5_9301,logs_r5/capture_r5_9302 logs_r6/corr_freeze.log
