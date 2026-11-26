#!/bin/bash
# queue_after.sh <gpu> <name> <pattern-to-wait-for> "cmd1 ;; cmd2"
# Waits until no OTHER process matches the pattern, then runs the queue on that GPU.
# The waiter's own command line contains the pattern, so pgrep must exclude this
# shell and its parent -- without that the wait never ends (found 13-hour-old waiters).
GPU=$1; NAME=$2; PAT=$3; shift 3
while pgrep -f "$PAT" | grep -vxE "$$|$PPID" | grep -q .; do sleep 60; done
exec "$(dirname "$0")/queue.sh" $GPU $NAME "$@"
