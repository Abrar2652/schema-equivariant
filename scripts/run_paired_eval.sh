#!/bin/bash
# Paired-evaluation queues: backbones, sensitivity grid, ConceptNet100k, Wikidata statements, FLOCK replicates.
# Usage: scripts/run_paired_eval.sh q1|q2|q3|q4   (each queue runs sequentially on the GPU named in its --gpu flags)
source "$(dirname "$0")/../env.sh"; cd "$SE_ROOT"
R="$PYTHON experiments/exp26_paired_evaluation.py --mem-gb 6.5"
q1() {
  $R --gpu 1 --dataset CoDExSmall --backbone ultra --cap 800 --views original,T2,ROLESHARE,MIXED,depth2 --norm-views original,T2,ROLESHARE,MIXED,depth2 --repeat-folds 0,1,2,3,4 --configs A:1:0:single,A:1:0:cap6,A:1:0:yield5,A:1:0.5:single,A:1:0.5:cap6,A:1:0.5:yield5,A:1:0.7:single,A:1:0.7:cap6,A:1:0.7:yield5,A:1:0.9:single,A:1:0.9:cap6,A:1:0.9:yield5,A:1:1:single,A:1:1:cap6,A:1:1:yield5,A:2:0:single,A:2:0:cap6,A:2:0:yield5,A:2:0.5:single,A:2:0.5:cap6,A:2:0.5:yield5,A:2:0.7:single,A:2:0.7:cap6,A:2:0.7:yield5,A:2:0.9:single,A:2:0.9:cap6,A:2:0.9:yield5,A:2:1:single,A:2:1:cap6,A:2:1:yield5,A:3:0:single,A:3:0:cap6,A:3:0:yield5,A:3:0.5:single,A:3:0.5:cap6,A:3:0.5:yield5,A:3:0.7:single,A:3:0.7:cap6,A:3:0.7:yield5,A:3:0.9:single,A:3:0.9:cap6,A:3:0.9:yield5,A:3:1:single,A:3:1:cap6,A:3:1:yield5,A:5:0:single,A:5:0:cap6,A:5:0:yield5,A:5:0.5:single,A:5:0.5:cap6,A:5:0.5:yield5,A:5:0.7:single,A:5:0.7:cap6,A:5:0.7:yield5,A:5:0.9:single,A:5:0.9:cap6,A:5:0.9:yield5,A:5:1:single,A:5:1:cap6,A:5:1:yield5,B:1:0.5:single,B:1:0.7:single,B:1:0.9:single,B:1:1:single,B:2:0.5:single,B:2:0.7:single,B:2:0.9:single,B:2:1:single,B:3:0.5:single,B:3:0.7:single,B:3:0.9:single,B:3:1:single,B:5:0.5:single,B:5:0.7:single,B:5:0.9:single,B:5:1:single --tag e3grid
  $R --gpu 1 --dataset WN18RR --backbone ultra --cap 600 --views original,T2,ROLESHARE,MIXED,depth2 --norm-views original,T2,ROLESHARE,MIXED,depth2 --repeat-folds 0,1,2,3,4 --configs A:1:0:single,A:1:0:cap6,A:1:0:yield5,A:1:0.5:single,A:1:0.5:cap6,A:1:0.5:yield5,A:1:0.7:single,A:1:0.7:cap6,A:1:0.7:yield5,A:1:0.9:single,A:1:0.9:cap6,A:1:0.9:yield5,A:1:1:single,A:1:1:cap6,A:1:1:yield5,A:2:0:single,A:2:0:cap6,A:2:0:yield5,A:2:0.5:single,A:2:0.5:cap6,A:2:0.5:yield5,A:2:0.7:single,A:2:0.7:cap6,A:2:0.7:yield5,A:2:0.9:single,A:2:0.9:cap6,A:2:0.9:yield5,A:2:1:single,A:2:1:cap6,A:2:1:yield5,A:3:0:single,A:3:0:cap6,A:3:0:yield5,A:3:0.5:single,A:3:0.5:cap6,A:3:0.5:yield5,A:3:0.7:single,A:3:0.7:cap6,A:3:0.7:yield5,A:3:0.9:single,A:3:0.9:cap6,A:3:0.9:yield5,A:3:1:single,A:3:1:cap6,A:3:1:yield5,A:5:0:single,A:5:0:cap6,A:5:0:yield5,A:5:0.5:single,A:5:0.5:cap6,A:5:0.5:yield5,A:5:0.7:single,A:5:0.7:cap6,A:5:0.7:yield5,A:5:0.9:single,A:5:0.9:cap6,A:5:0.9:yield5,A:5:1:single,A:5:1:cap6,A:5:1:yield5,B:1:0.5:single,B:1:0.7:single,B:1:0.9:single,B:1:1:single,B:2:0.5:single,B:2:0.7:single,B:2:0.9:single,B:2:1:single,B:3:0.5:single,B:3:0.7:single,B:3:0.9:single,B:3:1:single,B:5:0.5:single,B:5:0.7:single,B:5:0.9:single,B:5:1:single --tag e3grid
  for b in trix motif; do for d in WN18RR:600 CoDExSmall:1200; do
    $R --gpu 1 --dataset ${d%%:*} --backbone $b --cap ${d##*:} --views original,deleted,T2,ROLESHARE,MIXED,depth2 --norm-views original,T2,ROLESHARE,MIXED,depth2 --repeat-folds 0,1,2,3,4 --configs A:2:0.9:single,A:1:0.9:single,B:2:0.9:single,A:2:0.9:cap6,A:1:0.9:cap6 --tag e2
  done; done
  $R --gpu 1 --dataset ConceptNet100k --backbone ultra --cap 1200 --views original,deleted,noise,T2,MIXED --norm-views original,T2,MIXED --repeat-folds 0,1,2,3,4 --configs A:2:0.9:single,A:1:0.9:single,B:2:0.9:single,A:2:0.9:cap6,A:1:0.9:cap6 --tag e5
  $PYTHON experiments/exp28_wikidata_statements.py --gpu 1 --mem-gb 6.5 --cap 400 --tag main
}
q2() {
  $R --gpu 2 --dataset DBpedia100k --backbone trix --cap 300 --views original,T2,MIXED --norm-views original,T2,MIXED --repeat-folds 0 --configs A:2:0.9:single,A:1:0.9:single,B:2:0.9:single,A:2:0.9:cap6,A:1:0.9:cap6 --tag e2
  $R --gpu 2 --dataset DBpedia100k --backbone motif --cap 200 --views original,T2,MIXED --norm-views original,T2,MIXED --repeat-folds 0 --configs A:2:0.9:single,A:1:0.9:single,B:2:0.9:single,A:2:0.9:cap6,A:1:0.9:cap6 --tag e2
  $R --gpu 2 --dataset DBpedia100k --backbone ultra --cap 500 --folds 1,2 --views original,T2,MIXED,depth2 --norm-views original,T2,MIXED,depth2 --repeat-folds 1 --configs A:1:0:single,A:1:0:cap6,A:1:0:yield5,A:1:0.5:single,A:1:0.5:cap6,A:1:0.5:yield5,A:1:0.7:single,A:1:0.7:cap6,A:1:0.7:yield5,A:1:0.9:single,A:1:0.9:cap6,A:1:0.9:yield5,A:1:1:single,A:1:1:cap6,A:1:1:yield5,A:2:0:single,A:2:0:cap6,A:2:0:yield5,A:2:0.5:single,A:2:0.5:cap6,A:2:0.5:yield5,A:2:0.7:single,A:2:0.7:cap6,A:2:0.7:yield5,A:2:0.9:single,A:2:0.9:cap6,A:2:0.9:yield5,A:2:1:single,A:2:1:cap6,A:2:1:yield5,A:3:0:single,A:3:0:cap6,A:3:0:yield5,A:3:0.5:single,A:3:0.5:cap6,A:3:0.5:yield5,A:3:0.7:single,A:3:0.7:cap6,A:3:0.7:yield5,A:3:0.9:single,A:3:0.9:cap6,A:3:0.9:yield5,A:3:1:single,A:3:1:cap6,A:3:1:yield5,A:5:0:single,A:5:0:cap6,A:5:0:yield5,A:5:0.5:single,A:5:0.5:cap6,A:5:0.5:yield5,A:5:0.7:single,A:5:0.7:cap6,A:5:0.7:yield5,A:5:0.9:single,A:5:0.9:cap6,A:5:0.9:yield5,A:5:1:single,A:5:1:cap6,A:5:1:yield5,B:2:0.9:single,B:1:0.9:single --tag e3grid
  $R --gpu 2 --dataset AristoV4 --backbone trix --cap 200 --views original,T2,MIXED --norm-views original,T2,MIXED --repeat-folds 0 --configs A:2:0.9:single,A:1:0.9:single,B:2:0.9:single,A:2:0.9:cap6,A:1:0.9:cap6 --tag e2
  $R --gpu 2 --dataset AristoV4 --backbone ultra --cap 200 --views original,T2,MIXED --norm-views original,T2,MIXED --repeat-folds 0 --configs A:2:0.9:single,A:1:0.9:single,B:2:0.9:single,A:2:0.9:cap6,A:1:0.9:cap6 --tag e2
}
q3() {
  $R --gpu 1 --dataset FB15k237 --backbone ultra --cap 600 --views original,FBCVT --norm-views original,FBCVT --repeat-folds 0 --configs A:2:0.9:single,C:2:0.9:single,A:1:0.9:single,C:1:0.9:single --tag e1c
  for b in ultra trix motif; do for d in CoDExSmall:1200 WN18RR:600; do
    $R --gpu 1 --dataset ${d%%:*} --backbone $b --cap ${d##*:} --views original,MIXED --norm-views original,MIXED --configs A:2:0.9:single,C:2:0.9:single,A:1:0.9:single,C:1:0.9:single --tag e1c
  done; done
  for d in CoDExSmall:1200 WN18RR:600; do
    $R --gpu 1 --dataset ${d%%:*} --backbone ultra --cap ${d##*:} --views original,deleted,noise,T2 --norm-views none --tag scr
    $R --gpu 1 --dataset ${d%%:*} --backbone ultra --cap ${d##*:} --seed 1 --views original,deleted,noise,T2 --norm-views none --tag scr
  done
  $PYTHON experiments/exp27_flock_replicates.py --gpu 1 --mem-gb 6.5 --dataset CoDExSmall --walk-num 16 --test-samples 16 --cap 150 --folds 0,1 --replicates 10
}
q4() {
  $R --gpu 2 --dataset DBpedia100k --backbone ultra --cap 500 --views original,deleted,T2,MIXED --norm-views original,T2,MIXED --repeat-folds 0 --configs A:2:0.9:single,C:2:0.9:single,A:1:0.9:single,C:1:0.9:single --tag e1c_scr
  $R --gpu 2 --dataset AristoV4 --backbone trix --cap 200 --views original,MIXED --norm-views MIXED --configs A:2:0.9:single,C:2:0.9:single,A:1:0.9:single,C:1:0.9:single --tag e1c
}
"$@"
