#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs_local

OODPY=${OODPY:-${PYTHON:-python}}
GATEPY=${GATEPY:-${PYTHON:-python}}

echo "[$(date -u +%FT%TZ)] === Phase-1 Master Queue START (PID=$$) ==="

echo "[$(date -u +%FT%TZ)] [1/4] EXP-V6-T1 Chemprop bias_free_sum_mlp (35 runs, 4x4090)..."
$OODPY scripts/run_biasfree_v6.py --gpus 0,1,2,3 --jobs-per-gpu 2 --seeds 0,1,2,3,4 \
  > logs_local/v6_t1_cp.log 2>&1
E1=$?
echo "[$(date -u +%FT%TZ)] [1/4] DONE exit=$E1"

echo "[$(date -u +%FT%TZ)] [2/4] EXP-V6-T1 PyG GINE bias_free_sum_mlp + sum_linear_nobias (70 runs, 4x4090)..."
$GATEPY scripts/run_gine_biasfree_v6.py --gpus 0,1,2,3 --jobs-per-gpu 2 --readouts bias_free_sum_mlp,sum_linear_nobias --seeds 0,1,2,3,4 \
  > logs_local/v6_t1_gine.log 2>&1
E2=$?
echo "[$(date -u +%FT%TZ)] [2/4] DONE exit=$E2"

echo "[$(date -u +%FT%TZ)] [3/4] EXP-V6-T2 Exp C2 completion to 5 seeds (42 new runs, 4x4090)..."
$OODPY scripts/run_norm_ablation_expc2.py --gpus 0,1,2,3 --jobs-per-gpu 2 --seeds 0,1,2,3,4 \
  > logs_local/v6_t2_c2.log 2>&1
E3=$?
echo "[$(date -u +%FT%TZ)] [3/4] DONE exit=$E3"

echo "[$(date -u +%FT%TZ)] [4/4] Re-running Chemprop Z1-Z5 diag to include 5-seed Exp C2..."
CUDA_VISIBLE_DEVICES=0 $OODPY scripts/run_icml_v6_diagnostics.py \
  > logs_local/v6_diag_cp_5seed.log 2>&1
E4=$?
echo "[$(date -u +%FT%TZ)] [4/4] DONE exit=$E4"

echo "[$(date -u +%FT%TZ)] === Phase-1 Master Queue COMPLETE exits=$E1,$E2,$E3,$E4 ==="
