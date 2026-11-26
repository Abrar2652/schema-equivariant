#!/bin/bash
source "$(dirname "$0")/../env.sh"
cd $SE_ROOT
DS=$1; GPU=$2; shift 2
exec $PYTHON experiments/exp08_view_training.py --dataset $DS --gpu $GPU "$@"
