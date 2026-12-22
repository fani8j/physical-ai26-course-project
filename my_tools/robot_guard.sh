#!/bin/bash
# robot_guard.sh <statefile> <idle_seconds> <command...>
# Starts <command> only after no real-robot process was seen for <idle_seconds>; freezes it (SIGSTOP) while one
# runs and continues it once the robot has been off for <idle_seconds>. It only looks at robot processes and
# only ever signals the process group it started itself.
ST="$1"; IDLE="$2"; shift 2
PAT="${ROBOT_PAT:-ros2_control_node|dual_arm_driver.launch.py|quest_dual_arm_teleop.py}"
log() { echo "$(date '+%F %T') $*" >> "$ST"; }
robot() { ps -eo pid=,args= | grep -E -- "$PAT" | grep -vE 'grep|robot_guard|claude|/bin/(ba)?sh -c' >/dev/null; }
last=$(date +%s); log "WAITING for robot to be off ${IDLE}s"
while [ $(( $(date +%s) - last )) -lt "$IDLE" ]; do robot && last=$(date +%s); sleep 2; done
setsid nice -n 10 "$@" & PG=$!
log "STARTED pgid=$PG"; frozen=0
while kill -0 "$PG" 2>/dev/null; do
  if robot; then
    last=$(date +%s)
    [ $frozen = 0 ] && kill -STOP -- "-$PG" && frozen=1 && log "PAUSED (robot running)"
  elif [ $frozen = 1 ] && [ $(( $(date +%s) - last )) -ge "$IDLE" ]; then
    kill -CONT -- "-$PG"; frozen=0; log "CONTINUED"
  fi
  sleep 2
done
wait "$PG"; log "FINISHED exit=$?"
