#!/usr/bin/env bash
# PREREGISTRATION_abc.md multi-GPU launcher (4 GPUs). Per GPU: one ModernBERT worker (E-A) and two D-MPNN
# workers (E-C, then E-B). ridge_env1 for E-B runs once on CPU. Queues are lock directories (GNU mkdir is atomic here).
# Logs end with OOD numbers: monitor only with `python scripts/analyze_abc.py status` and `grep -c FAILED logs/abc_*`.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
# accelerate refuses RTX 40-series without these (single-GPU runs: no inter-GPU communication happens anyway)
export NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1
# revision 1: cap CPU threads per process (12 GPU workers share 20 cores; unbounded torch/OpenMP threads starved the
# D-MPNN collation, 13.5 s -> 75 s per epoch). Affects speed only.
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
mkdir -p logs runs_abc runs_abc_ea .locks_abc/ea .locks_abc/c .locks_abc/b
echo "ABC start $(date)" >> logs/abc_main.log

ea_worker() {  # $1 = GPU
  for task in qm9_alpha@boom qm9_cv@boom qm9_zpve@boom; do
    for ro in atomsumbnlin atomsum sumbnlin mean; do
      for seed in 0 1 2; do
        mkdir ".locks_abc/ea/${task}__${ro}__${seed}" 2>/dev/null || continue
        out="runs_abc_ea/${task}/${ro}/seed${seed}"
        [ -f "$out/run.json" ] && continue
        echo "start ${task} ${ro} ${seed} $(date)"
        if ! CUDA_VISIBLE_DEVICES=$1 $PY scripts/abc_mbert.py --task "$task" --readout "$ro" --seed "$seed" --out-dir "$out"; then
          echo "FAILED ${task} ${ro} ${seed}"
        fi
        rm -rf "$out"/checkpoint-* 2>/dev/null
        echo "done ${task} ${ro} ${seed} $(date)"
      done
    done
  done
}

gnn_worker() {  # $1 = GPU
  CUDA_VISIBLE_DEVICES=$1 $PY scripts/run_grid.py --grid abc_c --queue .locks_abc/c --out runs_abc --feat-workers 4
  CUDA_VISIBLE_DEVICES=$1 $PY scripts/run_grid.py --grid abc_b --queue .locks_abc/b --out runs_abc --feat-workers 4
}

# featurise every D-MPNN task once before the workers start (the cache write is atomic)
$PY - >> logs/abc_main.log 2>&1 <<'PYEOF'
import sys; sys.path.insert(0, ".")
from addood.data import load_task
from addood.train import get_graphs
from scripts.run_grid import GRIDS
for t in GRIDS["abc_c"]["tasks"] + GRIDS["abc_b"]["tasks"]:
    get_graphs(t, load_task(t).smiles.tolist(), "none", 16, True)
    print("featurised", t, flush=True)
PYEOF

pids=()
for g in 0 1 2 3; do
  ea_worker $g > logs/abc_ea_w$g.log 2>&1 &
  pids+=($!); sleep 2
  for k in 0 1; do
    gnn_worker $g > logs/abc_gnn_w${g}_$k.log 2>&1 &
    pids+=($!); sleep 2
  done
done
CUDA_VISIBLE_DEVICES= $PY scripts/run_grid.py --grid abc_b_ridge --out runs_abc --device cpu > logs/abc_ridge.log 2>&1 &
pids+=($!)
for p in "${pids[@]}"; do wait "$p" || echo "worker $p exited non-zero" >> logs/abc_main.log; done
echo "ABC DONE $(date)" >> logs/abc_main.log
