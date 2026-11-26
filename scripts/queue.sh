#!/bin/bash
# Sequential job queue pinned to one GPU: scripts/queue.sh <gpu> <name> <cmd1> ;; <cmd2> ;; ...
# Each command runs to completion before the next starts; the log carries all of them.
source "$(dirname "$0")/../env.sh"
cd $SE_ROOT
GPU=$1; NAME=$2; shift 2
LOG=$SE_ROOT/logs/queue_$NAME.log   # always written, whatever the caller does with stdout
IFS=';;' read -ra CMDS <<< "$*"
for c in "${CMDS[@]}"; do
  c=$(echo "$c" | sed 's/^ *//;s/ *$//'); [ -z "$c" ] && continue
  echo "=== [$(date +%H:%M:%S)] gpu$GPU START: $c ===" | tee -a "$LOG"
  eval "$PYTHON $c --gpu $GPU" 2>&1 | tee -a "$LOG"
  echo "=== [$(date +%H:%M:%S)] gpu$GPU DONE (exit ${PIPESTATUS[0]}): $c ===" | tee -a "$LOG"
done
