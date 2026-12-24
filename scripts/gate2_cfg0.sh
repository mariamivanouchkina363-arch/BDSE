#!/usr/bin/env bash
# Gate 2, configuration 0 (Chemprop defaults): reuse the P3 runs instead of retraining (PREREGISTRATION_gate.md).
# For each existing run, predict the validation set with the saved model (selection needs it), then import the new
# validation predictions together with the original id/ood predictions into runs_gate2/cfg0/<task>/cp_<v>/seed<k>/.
# The original run directories are not modified. Prints only "same"/"DIFFERENT" for the re-imported id/ood metrics.
set -uo pipefail
cd "$(dirname "$0")/.."
OODPY=${OODPY:-${PYTHON:-python}}
CPY=${CPY:-${PYTHON:-python}}
mkdir -p logs
for t in 10k_hof 10k_mr 10k_logp qm9_alpha qm9_cv qm9_zpve; do
  for v in sum sumbn sumlinbn addbn; do
    for s in 0 1 2 3 4; do
      if [ $v = sum ] && [ $s -le 2 ]; then src=ext/chemprop/$t/sum/seed$s; old=runs/$t/chemprop_sum/seed$s
      else src=ext/chemprop_plug/$t/$v/seed$s; old=runs_plug/$t/cp_$v/seed$s; fi
      [ -f $old/metrics.json ] || continue
      out=runs_gate2/cfg0/$t/cp_$v/seed$s
      [ -f $out/metrics.json ] && continue
      d=ext/gate2_cfg0/$t/$v/seed$s; log=logs/gate2_cfg0_${t}_${v}_${s}.log
      mkdir -p $d
      if [ ! -d $src ]; then echo "MISSING MODEL $src"; continue; fi
      $CPY scripts/chemprop_plug.py predict --test-path export/$t/val.csv --model-paths $src --preds-path $d/val_preds.csv > $log 2>&1 \
        || { echo "PREDICT FAILED $t $v $s"; continue; }
      $OODPY scripts/import_preds.py --task $t --model cp_$v --seed $s --out runs_gate2/cfg0 \
        --preds $d/val_preds.csv $src/id_preds.csv $src/ood_preds.csv --pred-col y >> $log 2>&1 || { echo "IMPORT FAILED $t $v $s"; continue; }
      $OODPY - "$old/metrics.json" "$out/metrics.json" <<'PY'
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:])
same = all(abs(a[s]["rmse"] - b[s]["rmse"]) <= 1e-9 * max(1.0, abs(a[s]["rmse"])) for s in ("id", "ood"))
print(("same " if same else "DIFFERENT ") + sys.argv[2])
PY
    done
  done
done
