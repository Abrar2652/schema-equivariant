#!/bin/bash
source "$(dirname "$0")/../env.sh"
cd $SE_ROOT/third_party/ultra
for ds in ConceptNet100k DBpedia100k AristoV4 Hetionet YAGO310 NELL995; do
  for ck in ultra_3g; do
    printf "%-16s %-10s " $ds $ck
    timeout 5400 $PYTHON script/run.py -c config/transductive/inference.yaml \
      --dataset $ds --epochs 0 --bpe null --gpus "[0]" \
      --ckpt $SE_ROOT/third_party/ultra/ckpts/$ck.pth 2>&1 \
      | grep -A6 "Evaluate on test" | grep -E "mrr:|hits@10:" | tr '\n' ' ' \
      | sed 's/[0-9]*:[0-9]*:[0-9]*  //g'
    echo
  done
done
