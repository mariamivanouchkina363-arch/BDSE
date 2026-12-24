#!/usr/bin/env bash
# One official-Chemprop run with a swapped readout (PREREGISTRATION_p3.md). Usage: chemprop_plug_job.sh TASK VARIANT SEED
# VARIANT: mean | sum | sumlin | add. Results go to runs_plug/<task>/cp_<variant>/seed<k>/.
set -uo pipefail
cd "$(dirname "$0")/.."
t=$1; v=$2; s=$3
OODPY=${OODPY:-${PYTHON:-python}}
CPY=${CPY:-${PYTHON:-python}}
case $v in
  mean)   A="--aggregation mean" ;;
  sum)    A="--aggregation sum" ;;
  sumlin) A="--aggregation sum --ffn-num-layers 0" ;;
  add)    A="--aggregation addsum --ffn-num-layers 0" ;;
  addbn)  A="--aggregation addsum --ffn-num-layers 0 --batch-norm" ;;
  sumlinbn) A="--aggregation sum --ffn-num-layers 0 --batch-norm" ;;
  meanbn) A="--aggregation mean --batch-norm" ;;
  sumbn)  A="--aggregation sum --batch-norm" ;;
  addsc)  A="--aggregation addsum20 --ffn-num-layers 0" ;;
  addscbn) A="--aggregation addsum20 --ffn-num-layers 0 --batch-norm" ;;
  addlr)  A="--aggregation addsum --ffn-num-layers 0 --max-lr 3e-4 --init-lr 3e-5 --final-lr 3e-5" ;;
  *) echo "bad variant $v"; exit 2 ;;
esac
d=ext/chemprop_plug/$t/$v/seed$s
log=logs/cpplug_${t}_${v}_${s}.log
[ -f runs_plug/$t/cp_$v/seed$s/metrics.json ] && exit 0
mkdir -p logs ext/chemprop_plug
$CPY scripts/chemprop_plug.py train --data-path export/$t/train.csv export/$t/val.csv export/$t/id.csv \
  -s smiles --target-columns y --task-type regression $A \
  --epochs 100 --pytorch-seed $s --save-dir $d > $log 2>&1 || { echo "TRAIN FAILED $t $v $s"; exit 1; }
for sp in id ood; do
  $CPY scripts/chemprop_plug.py predict --test-path export/$t/$sp.csv --model-paths $d --preds-path $d/${sp}_preds.csv >> $log 2>&1 \
    || { echo "PREDICT FAILED $t $v $s"; exit 1; }
done
$OODPY scripts/import_preds.py --task $t --model cp_$v --seed $s --out runs_plug \
  --preds $d/id_preds.csv $d/ood_preds.csv --pred-col y >> $log 2>&1 && echo "done $t $v seed$s $(date +%H:%M)"
