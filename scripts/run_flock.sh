#!/bin/bash
source "$(dirname "$0")/../env.sh"
cd $SE_ROOT/third_party/flock
mkdir -p output-entity
CFG=$1; DS=$2; GPU=$3; shift 3
exec $PYTHON src_entity/run.py --config src_entity/config/$CFG --gpus "[$GPU]" \
  --ckpt $SE_ROOT/third_party/flock/checkpoints/flock_entity.pth \
  --dataset $DS --epochs 0 --bpe null "$@"
