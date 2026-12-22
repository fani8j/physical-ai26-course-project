#!/bin/bash
# Aim clips for toyblocks_r6 on this PC (resumable: finished seeds are skipped). a = default settings, b = green with large hand-yaw error.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
my_tools/collect_aim.sh --many fanii1/toyblocks_aim_pc_a 6 20 logs_r6/aim_a 9500 9501 9502 || exit 1
AIM_YAW_ERR=0.7 AIM_PLAN=G,G,G,G,G,G,G,G,G,G,G,G my_tools/collect_aim.sh --many fanii1/toyblocks_aim_pc_b 6 12 logs_r6/aim_b 9520
