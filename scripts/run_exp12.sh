#!/bin/bash
source "$(dirname "$0")/../env.sh"
cd $SE_ROOT
exec $PYTHON experiments/exp12_blind_canonicalization.py "$@"
