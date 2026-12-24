#!/usr/bin/env bash
# One official-Chemprop run for gates 1-3 of PREREGISTRATION_gate.md. Usage: gate_cp_job.sh GATE TASK VARIANT SEED [CFG]
#   gate 1: default hyperparameters               -> runs_gate1/<task>/cp_<variant>/seed<k>/
#   gate 2: configuration CFG (0-7, cfg0 default)  -> runs_gate2/cfg<CFG>/<task>/cp_<variant>/seed<k>/
#   gate 3: CheMeleon foundation weights           -> runs_gate3/<task>/cm_<variant>/seed<k>/
# VARIANT: mean | sum | meanbn | sumbn | sumlinbn | addbn. Validation predictions are imported too (gate 2 selects on them).
set -uo pipefail
cd "$(dirname "$0")/.."
g=$1; t=$2; v=$3; s=$4; k=${5:-0}
OODPY=${OODPY:-${PYTHON:-python}}
CPY=${CPY:-${PYTHON:-python}}
case $v in
  mean)     A="--aggregation mean" ;;
  sum)      A="--aggregation sum" ;;
  meanbn)   A="--aggregation mean --batch-norm" ;;
  sumbn)    A="--aggregation sum --batch-norm" ;;
  sumlinbn) A="--aggregation sum --ffn-num-layers 0 --batch-norm" ;;
  addbn)    A="--aggregation addsum --ffn-num-layers 0 --batch-norm" ;;
  *) echo "bad variant $v"; exit 2 ;;
esac
# run_hp.configs(): lr hidden depth dropout batch_size (checked against results_p0/p0.md)
CFGS=("1e-3 300 3 0.0 64" "3e-3 200 2 0.1 64" "1e-3 200 3 0.1 64" "3e-3 500 4 0.1 128"
      "3e-4 500 3 0.0 32" "3e-4 500 4 0.1 32" "1e-3 300 4 0.0 64" "1e-3 500 3 0.0 64")
case $g in
  1) root=runs_gate1; name=cp_$v; H=""; dh=300 ;;
  2) root=runs_gate2/cfg$k; name=cp_$v
     read -r lr hid dep drop bs <<< "${CFGS[$k]}"
     lr10=$($OODPY -c "print('%g' % ($lr / 10))")
     H="--max-lr $lr --init-lr $lr10 --final-lr $lr10 --message-hidden-dim $hid --ffn-hidden-dim $hid --depth $dep --dropout $drop --batch-size $bs"
     dh=$hid ;;
  3) root=runs_gate3; name=cm_$v; H="--from-foundation CheMeleon"; dh=2048 ;;
  *) echo "bad gate $g"; exit 2 ;;
esac
tag=gate${g}$([ "$g" = 2 ] && echo "_cfg$k")
d=ext/$tag/$t/$v/seed$s
log=logs/${tag}_${t}_${v}_${s}.log
[ -f $root/$t/$name/seed$s/metrics.json ] && exit 0
mkdir -p logs ext/$tag
ADDOOD_DH=$dh $CPY scripts/chemprop_plug.py train --data-path export/$t/train.csv export/$t/val.csv export/$t/id.csv \
  -s smiles --target-columns y --task-type regression $A $H \
  --epochs 100 --pytorch-seed $s --save-dir $d > $log 2>&1 || { echo "TRAIN FAILED $tag $t $v $s"; exit 1; }
for sp in val id ood; do
  $CPY scripts/chemprop_plug.py predict --test-path export/$t/$sp.csv --model-paths $d --preds-path $d/${sp}_preds.csv >> $log 2>&1 \
    || { echo "PREDICT FAILED $tag $t $v $s"; exit 1; }
done
$OODPY scripts/import_preds.py --task $t --model $name --seed $s --out $root \
  --preds $d/val_preds.csv $d/id_preds.csv $d/ood_preds.csv --pred-col y >> $log 2>&1 && echo "done $tag $t $v seed$s $(date +%H:%M)"
