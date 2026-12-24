#!/usr/bin/env bash
# Server-side preparation for PREREGISTRATION_gate.md (idempotent; prints no metric).
#   bash scripts/gate_setup.sh /path/to/chemeleon_mp.pt
set -euo pipefail
cd "$(dirname "$0")/.."
OODPY=${OODPY:-${PYTHON:-python}}
# 1. CheMeleon weights where Chemprop's --from-foundation CheMeleon looks for them (no download at run time)
mkdir -p $HOME/.chemprop
[ -f $HOME/.chemprop/chemeleon_mp.pt ] || cp "$1" $HOME/.chemprop/chemeleon_mp.pt
echo "6a80b54fdb7de37ef0374d302f01e8ce  $HOME/.chemprop/chemeleon_mp.pt" | md5sum -c -
# 2. train/val/id/ood CSVs of the BOOM QM9 splits (gate 1 and gate 4)
sha256sum -c data/splits/boom_splits.sha256
$OODPY scripts/export_splits.py --out export --tasks qm9_mu@boom qm9_alpha@boom qm9_homo@boom qm9_lumo@boom qm9_gap@boom \
  qm9_r2@boom qm9_zpve@boom qm9_cv@boom
# 3. gate 2, cfg0: validation predictions of the existing default-configuration models
bash scripts/gate2_cfg0.sh
# 4. what is free
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader
