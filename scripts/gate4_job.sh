#!/usr/bin/env bash
# One gate-4 run (PREREGISTRATION_gate.md). Usage: gate4_job.sh TASK MODEL_READOUT SEED, e.g. qm9_alpha@boom g3d_sumbnlin 0
# MODEL: g3d (Graphormer-3D) | mbert (ModernBERT); READOUT: mean | sum | sumbnlin. -> runs_gate4/<task>/<model>_<readout>/seed<k>/
set -uo pipefail
cd "$(dirname "$0")/.."
t=$1; mr=$2; s=$3
m=${mr%%_*}; r=${mr#*_}
GPY=${GPY:-${PYTHON:-python}}
OODPY=${OODPY:-${PYTHON:-python}}
d=ext/gate4/$t/$mr/seed$s
log=logs/gate4_${t}_${mr}_${s}.log
[ -f runs_gate4/$t/$mr/seed$s/metrics.json ] && exit 0
mkdir -p logs $d
$GPY scripts/gate4_$m.py --task $t --readout $r --seed $s --out-dir $d >> $log 2>&1 || { echo "TRAIN FAILED gate4 $t $mr $s"; exit 1; }
$OODPY scripts/import_preds.py --task $t --model $mr --seed $s --out runs_gate4 \
  --preds $d/val_preds.csv $d/id_preds.csv $d/ood_preds.csv --pred-col y >> $log 2>&1 && echo "done gate4 $t $mr seed$s $(date +%H:%M)"
