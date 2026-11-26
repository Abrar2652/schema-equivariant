#!/bin/bash
# CPU exact-recovery audit of the normalizer on every graph. Usage: scripts/run_recovery_audit.sh [default|position_indexed]
source "$(dirname "$0")/../env.sh"; cd "$SE_ROOT"
if [ "${1:-default}" = position_indexed ]; then
  L=logs; O=results/recovery_audit_position_indexed; CF="C:2:0.9,C:1:0.9"
  run(){ tag=$1; shift; setsid nohup $PYTHON experiments/exp25_exact_recovery_audit.py "$@" --configs $CF --out $O > $L/e01c_$tag.log 2>&1 & disown; }
  run CoDExSmall --dataset CoDExSmall --depth2-folds 1 --depth3-folds ""
  run WN18RR --dataset WN18RR --depth2-folds 1 --depth3-folds ""
  run AristoV4 --dataset AristoV4 --depth2-folds 1 --depth3-folds ""
  run DBpedia100k --dataset DBpedia100k --depth2-folds 1
  run Hetionet --dataset Hetionet --depth2-folds "" --views untouched,T2,MIXED
  run FB15k237 --dataset FB15k237 --views untouched,FBCVT,T2
  run ConceptNet100k --dataset ConceptNet100k --views untouched,T2 --depth2-folds ""
  run YAGO310 --dataset YAGO310 --views untouched --folds ""
else
  L=logs
  run(){ tag=$1; shift; setsid nohup $PYTHON experiments/exp25_exact_recovery_audit.py "$@" > $L/e01_$tag.log 2>&1 & disown; }
  run CoDExSmall --dataset CoDExSmall --depth2-folds 0,1,2,3,4 --depth3-folds 1
  run WN18RR --dataset WN18RR --depth2-folds 0,1,2,3,4 --depth3-folds 1
  run AristoV4 --dataset AristoV4 --depth2-folds 1,2 --depth3-folds 1
  run DBpedia100k --dataset DBpedia100k --depth2-folds 1,2
  run Hetionet --dataset Hetionet --depth2-folds 1 --views untouched,T2,MIXED,depth
  run FB15k237 --dataset FB15k237 --views untouched,FBCVT,T2
  run ConceptNet100k --dataset ConceptNet100k --views untouched,T2 --depth2-folds ""
  run YAGO310 --dataset YAGO310 --views untouched --folds ""
fi
