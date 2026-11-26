#!/bin/bash
source "$(dirname "$0")/../env.sh"
cd $SE_ROOT
exec $PYTHON experiments/exp10_freebase_cvt.py "$@"
