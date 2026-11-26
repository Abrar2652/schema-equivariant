#!/bin/bash
# usage: run_exp01.sh <dataset> <gpu> <batch_size> [extra args...]
source "$(dirname "$0")/../env.sh"
cd $SE_ROOT
DS=$1; GPU=$2; BS=$3; shift 3
exec $PYTHON experiments/exp01_brittleness.py --dataset $DS --gpu $GPU --batch-size $BS "$@"
