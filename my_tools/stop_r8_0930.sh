#!/bin/bash
# User rule (2026-12-17): if r8 training has not finished by 09:30, stop it. Stops only the r8-build unit this session started.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
S=logs_r8/build_r8.txt
if command grep -q "training done" $S; then echo "$(date '+%F %T') 09:30 check: training already done, nothing stopped" >> $S; exit 0; fi
systemctl --user is-active --quiet r8-build || { echo "$(date '+%F %T') 09:30 check: r8-build not running" >> $S; exit 0; }
echo "$(date '+%F %T') 09:30 DEADLINE: training not finished ($(command grep -oE '[0-9]+/30000' logs_r8/train_r8.log 2>/dev/null | tail -1)), stopping r8-build" >> $S
systemctl --user stop r8-build
echo "$(date '+%F %T') r8-build stopped: $(systemctl --user is-active r8-build)" >> $S
