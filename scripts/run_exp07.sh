#!/bin/bash
source "$(dirname "$0")/../env.sh"
cd $SE_ROOT
DS=$1; GPU=$2; BS=$3; shift 3
exec $PYTHON experiments/exp07_canonicalization.py --dataset $DS --gpu $GPU --batch-size $BS "$@"
