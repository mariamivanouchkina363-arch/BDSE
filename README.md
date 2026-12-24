# BDSE: Bias Dilution Breaks Size Extrapolation in Molecular Graph Neural Networks

Core library, readout hooks, training scripts, zero-retrain diagnostics, and figure/table generation code for **Bias Dilution Breaks Size Extrapolation in Molecular Graph Neural Networks: Homogeneous Readouts Restore It**.

Sum-pooled molecular GNNs (Chemprop D-MPNN and PyTorch Geometric GINE) lose accuracy when extrapolating to larger molecules because post-summation additive biases stay constant while summed atom embeddings grow linearly with heavy-atom count. This repository provides:

- **First-order homogeneous readouts**: bias-free 1-positively-homogeneous `sum-MLP` (`bias_free_sum_mlp`), zero-intercept linear (`sum_linear_nobias`), batch-normalized affine (`sum_bn_linear`), and atom-wise additive (`addsum`) heads for Chemprop v2.2.4 and PyG GINE.
- **Zero-retrain diagnostics and surgery**: bias-free skeleton analysis, intercept-share decomposition, 4-quadrant ReLU shutdown/wake-up autopsy, support-aware gated frozen-encoder ridge surgery, and the label-free molecular duplication diagnostic $f(kA)/(k f(A))$.
- **Controlled baselines and cross-backbone transfer**: equal-budget 8-configuration tuning, per-atom $y/n$ normalization, explicit-H stoichiometric $\Delta$-learning, expressive pooling (max / 4-head PMA / multi-agg), CheMeleon, Graphormer-3D, ModernBERT, and synthetic non-additivity controls.

Datasets, generated splits, training logs, and saved checkpoints are intentionally excluded from this repository.

## Repository Layout

```text
.
├── addood/                 # Core D-MPNN / GIN / SchNet library, dataset builders, fragment baselines, metrics
├── scripts/
│   ├── *_plug.py           # Chemprop v2.2.4 readout & homogeneity CLI hooks
│   ├── icml_readouts.py    # Candidate pooling readouts (H1/mean+size, max, 4-head PMA, multi-agg)
│   ├── prepare_*.py        # QM9, BOOM 10k, and QM40 split/geometry preparation
│   ├── run_*.py            # Core training, ablation, tuning, diagnostic, and verification runners
│   ├── gate*.{py,sh}       # Controlled Chemprop, CheMeleon, Graphormer-3D, and ModernBERT transfer scripts
│   ├── abc_mbert.py        # ModernBERT atom-token masking study
│   ├── probe_*.py          # Boundary gating and active-ReLU probes
│   ├── analyze*.py         # Run aggregation and statistical analysis
│   └── make_icml_*.py      # Summary table and publication figure scripts
├── third_party/boom/       # Vendored Apache-2.0 BOOM split & backbone modules (Graphormer-3D, ModernBERT)
└── tests/                  # CPU unit tests for readouts, additivity, QM40 cleaning, and evaluators
```

## Environment Setup

Install PyTorch matching your CUDA version first, then install dependencies and the local `addood` package:

```bash
pip install -r requirements.txt
pip install -e . --no-build-isolation --no-deps
```

Run the CPU unit tests to verify the installation:

```bash
pytest tests -q
```

Multi-script launchers resolve paths relative to the repository root automatically. If you use separate Python environments for Chemprop and PyG, set `BDSE_PYTHON` / `BDSE_GATE_PYTHON` (or `OODPY` / `CPY` / `GATEPY` for shell scripts).

## Data Preparation

All datasets are materialized locally under `data/` (ignored by git):

```bash
# 1. Download raw BOOM 10k / QM9 sources and materialize within-dataset splits
python scripts/prepare_data.py --workers 8

# 2. Rebuild BOOM QM9 splits and 3D geometries (required for Graphormer-3D / ModernBERT)
python scripts/build_boom_qm9.py
python scripts/build_boom_qm9_3d.py --xyz data/raw/boom_qm9/qm9/dsgdb9nsd.xyz.tar.bz2 --out data/qm9_3d_boom.npz

# 3. Clean QM40 v1 archive (figshare DOI: 10.6084/m9.figshare.25993060.v1)
python scripts/prepare_qm40.py extract-v1 <QM40_archive.zip> data/qm40/raw
python scripts/prepare_qm40.py prepare-structures data/qm40/raw data/qm40/derived \
  --main-sha256 <SHA256_MAIN> --xyz-sha256 <SHA256_XYZ>

# 4. Export train/val/id/ood CSV splits for Chemprop CLI jobs
python scripts/export_splits.py --out export
```

## Core Training Scripts

### 1. Homogeneous & Bias-Free Readouts (Chemprop & PyG GINE)

```bash
# Chemprop bias-free 1-positively-homogeneous sum-MLP (7 benchmarks x 5 seeds)
python scripts/run_biasfree_v6.py --gpus 0,1,2,3 --jobs-per-gpu 2 --seeds 0,1,2,3,4

# Independent PyG GINE 4-layer backbone (5 standard/affine readouts x 7 benchmarks x 5 seeds)
python scripts/run_gine_expb.py --gpus 0,1,2,3 --jobs-per-gpu 2

# PyG GINE bias-free sum-MLP and zero-intercept linear readouts
python scripts/run_gine_biasfree_v6.py --gpus 0,1,2,3 --jobs-per-gpu 2 \
  --readouts bias_free_sum_mlp,sum_linear_nobias --seeds 0,1,2,3,4

# Normalization & intercept ablation (sum_linear, sum_ln_linear, sum_linear_nobias)
python scripts/run_norm_ablation_expc2.py --gpus 0,1,2,3 --jobs-per-gpu 2 --seeds 0,1,2,3,4
```

Use `--smoke` on any of the above scripts for a fast single-run sanity check, or run the full Phase-1 queue via `bash scripts/launch_v6_phase1_queue.sh`.

### 2. Equal-Budget 8-Config Tuning, $\Delta$-Learning, and Explicit-H ZPVE

```bash
# Equal-budget 8-config validation tuning for homogeneous readouts
python scripts/run_equal_budget_v6.py --variants sum_bn_linear,sum_linear_nobias,bias_free_sum_mlp --gpus 0,1,2,3 --jobs-per-gpu 2

# Equal-budget 8-config validation tuning for per-atom y/n + mean-MLP
python scripts/run_per_atom_expa2.py --gpus 0,1,2,3 --jobs-per-gpu 2

# Equal-budget 8-config validation tuning for expressive pooling (max, 4-head PMA, multi-agg)
python scripts/run_expressive_expd1.py --gpus 0,1,2,3 --jobs-per-gpu 2

# Explicit-H stoichiometric Delta-learning + 4 residual readouts
python scripts/run_delta_learning_expa1.py --gpus 0,1,2,3 --jobs-per-gpu 2

# Explicit-H (--add-h) QM9->QM40 ZPVE & within-QM40 ceiling progression
python scripts/run_zpve_explicith_expd2.py --gpus 0,1,2,3 --jobs-per-gpu 2
```

### 3. Controlled Readouts, Cross-Backbone Transfer & Boundary Suites

```bash
# Chemprop default / 8-config tuning / CheMeleon / Graphormer-3D / ModernBERT queues
bash scripts/run_gate.sh g1 w0        # phase: g1 | g2search | g2final | g3 | g4

# Single-run cross-backbone examples
python scripts/gate4_g3d.py --task qm9_alpha@boom --readout sumbnlin --seed 0 --out-dir runs_gate4/qm9_alpha@boom/g3d_sumbnlin/seed0
python scripts/gate4_mbert.py --task qm9_alpha@boom --readout sumbnlin --seed 0 --out-dir runs_gate4/qm9_alpha@boom/mbert_sumbnlin/seed0
python scripts/abc_mbert.py --task qm9_alpha@boom --readout atomsumbnlin --seed 0 --out-dir runs_abc_ea/qm9_alpha@boom/atomsumbnlin/seed0

# Composition ablation (E-C), synthetic non-additivity (E-B), and atom-token masking (E-A)
bash scripts/run_abc.sh
```

### 4. Zero-Retrain Diagnostics, Gated Surgery & Verification

```bash
# Mechanism autopsy (4-quadrant ReLU drift, centroid tangent, frozen-encoder ridge swap)
python scripts/run_theory_bridge_exp3.py
python scripts/run_mechanism_expc1.py

# Unified diagnostics (Z1 skeleton, Z2 intercept share, Z3 duplication check, Z4/Z5 gated surgery)
python scripts/run_icml_v6_diagnostics.py
python scripts/run_gine_v6_diagnostics.py

# Fixed-encoder OLS, Adam optimization, and 4-way static normalization ablations
python scripts/run_w2_ols_verify.py
python scripts/run_w2_fixed_verify.py
python scripts/run_w2_abl4_verify.py

# Soft-ramp boundary & active-ReLU probes
python scripts/probe_w5_q3_cp.py
python scripts/probe_q3_gine.py
```

### 5. Analysis & Plotting

```bash
python scripts/compute_revision_stats.py
python scripts/make_icml_tables.py
python scripts/make_icml_v6_figures.py --figs 1,2,3,4
```

## Smoke Test

Run a fast end-to-end CPU smoke check (unit tests + small subset D-MPNN/baseline run + analysis):

```bash
bash scripts/smoke_test.sh
```

## Third-Party Code

`third_party/boom/` contains unmodified files from [FLASK-LLNL/BOOM](https://github.com/FLASK-LLNL/BOOM) (commit `2bb1d835e62cd2c6a0d1d0321e2f283f7d802ea3`) under the Apache-2.0 license (see [third_party/boom/LICENSE](third_party/boom/LICENSE)).
