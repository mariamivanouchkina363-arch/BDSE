#!/usr/bin/env bash
# End-to-end smoke test (~1 min on a laptop CPU): tests, every model on a 1500-molecule subset, analysis.
set -euo pipefail
cd "$(dirname "$0")/.."
DEVICE=${DEVICE:-cpu}
python -m pytest tests -q
python scripts/run_grid.py --grid main --tasks 10k_logp 10k_hof --seeds 0 --out smoke_runs \
  --max-mols 1500 --epochs 2 --rf-trees 50 --blt-epochs 3 --device "$DEVICE" --overwrite
python scripts/analyze.py --runs smoke_runs --out smoke_results
echo "smoke test OK -> smoke_results/"
