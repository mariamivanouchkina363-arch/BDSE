#!/usr/bin/env python3
"""ICML 2027 Phase-1 Zero-Retrain Diagnostics & Support-Aware Surgery (Chemprop).

Runs from the repository root on 1 GPU.
Contract: EXP-V6-DIAG (Claims C1, C2, C4) — ZERO encoder retraining!

Modules implemented strictly on saved checkpoints (X4-a, X4-b, X5-Qp, ExpC2_norm):
  Z1. Bias-Free Asymptotic Skeleton Law Verification (sum-MLP & sum+BN):
      - Evaluates exact bias-free skeleton psi^0(z) = y_scale * w2^T ReLU(W1_raw z)
        across QM40 heavy-atom bins (12..37) and within-dataset size splits.
      - Measures per-atom convergence of orig_pred/n to skeleton/n (Pearson r, gap ratio,
        and bias offset share on train vs OOD).
  Z2. Effective Intercept & Conditioning Autopsy (sum-BN-linear vs Exp C2 linear variants):
      - Extracts exact folded affine map y = beta^T z + b_eff in original target units.
      - Decomposes b_eff / mean(y_tr), intercept share |b_eff|/(|beta^T z| + |b_eff|),
        effective per-atom slope vs true y/n, and SVD condition number of Z_tr vs BN(Z_tr).
      - Directly explains why sum-BN-linear preserves slope while free-bias sum_linear fails.
  Z3. Label-Free Non-Interacting Molecular Duplication Test f(kA)/(k*f(A)) (k=2,3,4):
      - Evaluates exact disconnected k-copy scaling z_{kA} = k*z_A on QM9 val/ID molecules
        (zero large-molecule labels!) across all saved readouts.
      - Computes cross-readout Spearman correlation between |f(3A)/(3*f(A)) - 1| and
        actual QM40 compression |1 - ood_slope|.
  Z5. Support-Aware Post-Hoc Surgery (Eliminating the ID-OOD Tradeoff):
      - Evaluates zero-retrain centroid tangent, frozen-encoder closed-form ridge (affine),
        and frozen-encoder closed-form zero-intercept ridge (f(0)=0) on all 7 core tasks.
      - Evaluates two leak-free gating rules:
          (a) rad_gate  : smooth ramp on ||z||_2 between train Q95 and Q99.5
          (b) size_gate : zero-hyperparameter indicator n_heavy > n_max_train
      - Reports BOTH ID RMSE and OOD RMSE vs original sum-MLP and end-to-end sum-BN-linear.

Usage:
  Smoke (alpha@sizeood seed0 only):
    python scripts/run_icml_v6_diagnostics.py --smoke
  Full run (~15 min on 1x RTX 4090):
    python scripts/run_icml_v6_diagnostics.py

Outputs: results_table_inputs/icml_v6_diag_chemprop.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import chemprop_plug  # noqa: F401,E402  (registers addsum)
import expc2_plug  # noqa: F401,E402     (registers sum_ln)
from expc2_plug import SumLayerNormAggregation  # noqa: F401,E402  (expose on __main__ for ExpC2 sum_ln checkpoints)
if hasattr(torch.serialization, "add_safe_globals"):
    torch.serialization.add_safe_globals([SumLayerNormAggregation])
from chemprop.models import MPNN  # noqa: E402
from run_mechanism_expc1 import QM40_BINS, aggregate_seed_dicts, extract_head_params  # noqa: E402
from run_theory_bridge_exp3 import (  # noqa: E402
    DEVICE,
    build_dataloaders_for_split,
    fill_x5_truth,
    load_raw_truth_maps,
    mean_std_dict,
    ols_slope,
    rmse,
)

CORE_TASKS = [
    ("X4-a", "qm9_alpha", "sizeood"),
    ("X4-a", "qm9_cv", "sizeood"),
    ("X4-a", "qm9_zpve", "sizeood"),
    ("X4-b", "10k_mr", "sizeood"),
    ("X5-Qp", "qm9_alpha", "qm40qp"),
    ("X5-Qp", "qm9_cv", "qm40qp"),
    ("X5-Qp", "qm9_zpve", "qm40qp"),
]


def utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


@torch.no_grad()
def extract_features_general(model: MPNN, loaders: dict) -> dict:
    """Extract raw pre-LN sum features z_sum, post-agg z_agg, post-BN z_bn, and exact model preds."""
    model.eval().to(DEVICE)
    has_ln = hasattr(model.agg, "ln")
    out = {}
    for sp, loader in loaders.items():
        zs_sum, zs_bn, preds = [], [], []
        for batch in loader:
            bmg = batch.bmg
            bmg.to(DEVICE)
            hv = model.message_passing(bmg)
            if has_ln:
                size = int(bmg.batch.max()) + 1
                buf = torch.zeros(size, hv.shape[1], dtype=hv.dtype, device=hv.device)
                z_sum = buf.index_add_(0, bmg.batch, hv)
                z_agg = model.agg.ln(z_sum)
            else:
                z_sum = model.agg(hv, bmg.batch)
                z_agg = z_sum
            z_bn = model.bn(z_agg)
            yhat = model.predictor(z_bn).squeeze(-1)
            zs_sum.append(z_sum.cpu().numpy().astype(np.float32))
            zs_bn.append(z_bn.cpu().numpy().astype(np.float32))
            preds.append(yhat.cpu().numpy().astype(np.float64))
        out[sp] = {
            "z_raw": np.concatenate(zs_sum, axis=0),
            "z_bn": np.concatenate(zs_bn, axis=0),
            "y_pred": np.concatenate(preds, axis=0),
        }
    return out


def extract_affine_params_any(model: MPNN) -> dict:
    """Extract exact folded affine parameters y = beta^T z + b_eff for any 0-hidden-layer linear head."""
    ot = model.predictor.output_transform
    y_mean = float(ot.mean.detach().cpu().numpy().reshape(-1)[0])
    y_scale = float(ot.scale.detach().cpu().numpy().reshape(-1)[0])
    has_bn = isinstance(model.bn, torch.nn.BatchNorm1d)
    lin = model.predictor.ffn[0][0]
    w = lin.weight.detach().cpu().numpy().astype(np.float64).reshape(-1)
    b = float(lin.bias.detach().cpu().numpy().reshape(-1)[0]) if lin.bias is not None else 0.0
    if has_bn:
        bn_mean = model.bn.running_mean.detach().cpu().numpy().astype(np.float64)
        bn_var = model.bn.running_var.detach().cpu().numpy().astype(np.float64)
        bn_eps = float(model.bn.eps)
        bn_gamma = model.bn.weight.detach().cpu().numpy().astype(np.float64)
        bn_beta = model.bn.bias.detach().cpu().numpy().astype(np.float64)
        bn_scale = bn_gamma / np.sqrt(bn_var + bn_eps)
        bn_shift = bn_beta - bn_scale * bn_mean
        beta = y_scale * (w * bn_scale)
        b_eff = y_mean + y_scale * (b + float(np.dot(w, bn_shift)))
    else:
        bn_scale = None
        bn_shift = None
        beta = y_scale * w
        b_eff = y_mean + y_scale * b
    return {
        "has_bn": has_bn,
        "w_raw": w,
        "b_raw": b,
        "beta": beta,
        "b_eff": b_eff,
        "y_mean": y_mean,
        "y_scale": y_scale,
    }


def eval_duplication_ratio(model: MPNN, z_ref: np.ndarray, ks: tuple[int, ...] = (2, 3, 4)) -> dict:
    """Z3: Exact label-free non-interacting k-copy duplication test f(k*z_A) / (k * f(z_A))."""
    model.eval().to(DEVICE)
    has_ln = hasattr(model.agg, "ln")
    z_t = torch.from_numpy(z_ref.astype(np.float32)).to(DEVICE)

    @torch.no_grad()
    def pred_from_zsum(z_in: torch.Tensor) -> np.ndarray:
        outs = []
        bs = 2048
        for i in range(0, len(z_in), bs):
            zb = z_in[i : i + bs]
            za = model.agg.ln(zb) if has_ln else zb
            yb = model.predictor(model.bn(za)).squeeze(-1)
            outs.append(yb.cpu().numpy().astype(np.float64))
        return np.concatenate(outs, axis=0)

    y1 = pred_from_zsum(z_t)
    scale_floor = max(1e-6, 1e-3 * float(np.median(np.abs(y1))))
    valid = np.abs(y1) > scale_floor
    out = {"valid_frac": float(np.mean(valid))}
    for k in ks:
        yk = pred_from_zsum(z_t * float(k))
        ratio = yk[valid] / (float(k) * y1[valid])
        dev = np.abs(ratio - 1.0)
        out[f"k{k}"] = {
            "ratio_median": float(np.median(ratio)),
            "ratio_mean": float(np.mean(ratio)),
            "ratio_p10": float(np.percentile(ratio, 10)),
            "ratio_p90": float(np.percentile(ratio, 90)),
            "abs_dev_median": float(np.median(dev)),
            "abs_dev_mean": float(np.mean(dev)),
            "signed_bias_median": float(np.median(ratio - 1.0)),
        }
    return out


def analyze_z1_skeleton(
    z_tr: np.ndarray,
    y_tr: np.ndarray,
    n_tr: np.ndarray,
    z_ood: np.ndarray,
    y_ood: np.ndarray,
    n_ood: np.ndarray,
    yp_ood_model: np.ndarray,
    params: dict,
    bins: list[tuple[str, int, int]],
    is_qm40: bool,
) -> dict:
    """Z1: Verify bias-free asymptotic skeleton psi^0(z) = y_scale * w2^T ReLU(W1_raw z)."""
    W1_raw = params["W1_raw"]
    b1_raw = params["b1_raw"]
    w2 = params["w2"]
    b2 = params["b2"]
    y_mean = params["y_mean"]
    y_scale = params["y_scale"]

    z_tr64 = z_tr.astype(np.float64)
    z_ood64 = z_ood.astype(np.float64)
    n_tr64 = np.maximum(n_tr.astype(np.float64), 1.0)
    n_ood64 = np.maximum(n_ood.astype(np.float64), 1.0)

    # Exact forward check
    yp_tr = y_mean + y_scale * ((np.maximum(z_tr64 @ W1_raw.T + b1_raw[None, :], 0.0) @ w2) + b2)
    yp_ood = y_mean + y_scale * ((np.maximum(z_ood64 @ W1_raw.T + b1_raw[None, :], 0.0) @ w2) + b2)
    max_err = float(np.max(np.abs(yp_ood - yp_ood_model)))
    assert max_err < 1e-3, f"Z1 analytic mismatch: {max_err}"

    # Exact bias-free skeleton: psi^0(z) = y_scale * w2^T ReLU(W1_raw z)
    skel_tr = y_scale * (np.maximum(z_tr64 @ W1_raw.T, 0.0) @ w2)
    skel_ood = y_scale * (np.maximum(z_ood64 @ W1_raw.T, 0.0) @ w2)

    orig_pa_tr = yp_tr / n_tr64
    skel_pa_tr = skel_tr / n_tr64
    true_pa_tr = y_tr / n_tr64

    orig_pa_ood = yp_ood / n_ood64
    skel_pa_ood = skel_ood / n_ood64
    true_pa_ood = y_ood / n_ood64

    # Bias-induced offset share in prediction: |orig - skel| / (|orig| + 1e-12)
    tr_bias_pred_share = float(np.mean(np.abs(yp_tr - skel_tr) / np.maximum(np.abs(yp_tr), 1e-12)))
    ood_bias_pred_share = float(np.mean(np.abs(yp_ood - skel_ood) / np.maximum(np.abs(yp_ood), 1e-12)))

    def subset_metrics(mask: np.ndarray) -> dict:
        op, sp, tp = orig_pa_ood[mask], skel_pa_ood[mask], true_pa_ood[mask]
        gap_skel = float(np.mean(np.abs(op - sp)))
        gap_true = float(np.mean(np.abs(op - tp)))
        r_pear = float(stats.pearsonr(op, sp).statistic) if (np.std(op) > 1e-12 and np.std(sp) > 1e-12) else float("nan")
        r_spear = float(stats.spearmanr(op, sp).statistic) if len(op) > 2 else float("nan")
        return {
            "count": int(mask.sum()),
            "orig_pa_mean": float(np.mean(op)),
            "skel_pa_mean": float(np.mean(sp)),
            "true_pa_mean": float(np.mean(tp)),
            "gap_orig_to_skel": gap_skel,
            "gap_orig_to_true": gap_true,
            "gap_ratio_skel_over_true": float(gap_skel / max(gap_true, 1e-12)),
            "pearson_orig_vs_skel": r_pear,
            "spearman_orig_vs_skel": r_spear,
            "orig_rmse": rmse(y_ood[mask], yp_ood[mask]),
            "skel_rmse": rmse(y_ood[mask], skel_ood[mask]),
            "skel_slope": ols_slope(y_ood[mask], skel_ood[mask]),
        }

    bin_stats = {}
    for bname, lo, hi in bins:
        m = (n_ood >= lo) & (n_ood <= hi)
        if m.sum() > 0:
            bin_stats[bname] = subset_metrics(m)

    res = {
        "max_analytic_err": max_err,
        "train_orig_pa_mean": float(np.mean(orig_pa_tr)),
        "train_skel_pa_mean": float(np.mean(skel_pa_tr)),
        "train_true_pa_mean": float(np.mean(true_pa_tr)),
        "train_bias_pred_share": tr_bias_pred_share,
        "ood_bias_pred_share": ood_bias_pred_share,
        "ood_all": subset_metrics(np.ones(len(y_ood), dtype=bool)),
        "bins": bin_stats,
    }
    if is_qm40:
        large_m = n_ood >= 30
        if large_m.sum() > 0:
            res["large_bin_30_37"] = subset_metrics(large_m)
    return res


def analyze_z2_intercept(
    z_tr: np.ndarray,
    y_tr: np.ndarray,
    n_tr: np.ndarray,
    z_ood: np.ndarray,
    y_ood: np.ndarray,
    n_ood: np.ndarray,
    z_bn_tr: np.ndarray,
    yp_ood_model: np.ndarray,
    aff: dict,
) -> dict:
    """Z2: Intercept absorption, effective per-atom slope, and feature conditioning."""
    z_tr64 = z_tr.astype(np.float64)
    z_ood64 = z_ood.astype(np.float64)
    beta = aff["beta"]
    b_eff = aff["b_eff"]

    lin_tr = z_tr64 @ beta
    lin_ood = z_ood64 @ beta
    yp_ood_chk = lin_ood + b_eff
    max_err = float(np.max(np.abs(yp_ood_chk - yp_ood_model)))
    assert max_err < 1e-3, f"Z2 affine mismatch: {max_err}"

    y_tr_mean = float(np.mean(y_tr))
    n_tr64 = np.maximum(n_tr.astype(np.float64), 1.0)
    n_ood64 = np.maximum(n_ood.astype(np.float64), 1.0)

    # Conditioning of raw z_tr vs z_bn_tr (top/median/effective rank)
    def svd_stats(X: np.ndarray) -> dict:
        Xc = X - X.mean(axis=0, keepdims=True)
        s = np.linalg.svd(Xc, compute_uv=False)
        smax = float(s[0]) if len(s) else 0.0
        eff_rank = int(np.sum(s > smax * 1e-6))
        cond_top50 = float(s[0] / max(s[min(49, len(s) - 1)], 1e-12)) if len(s) > 1 else 1.0
        # Collinearity between pooled features and constant vector: cos(1, span(Z))
        ones = np.ones(len(X), dtype=np.float64)
        ones /= np.linalg.norm(ones)
        U, sv, _ = np.linalg.svd(X, full_matrices=False)
        keep = sv > (sv[0] * 1e-6)
        proj = U[:, keep] @ (U[:, keep].T @ ones)
        cos_ones = float(np.linalg.norm(proj))
        return {"smax": smax, "eff_rank": eff_rank, "cond_top50": cond_top50, "cos_ones_in_colZ": cos_ones}

    # Subsample 8000 train rows deterministically for fast exact SVD
    idx = np.linspace(0, len(z_tr64) - 1, min(len(z_tr64), 8000), dtype=int)
    raw_svd = svd_stats(z_tr64[idx])
    bn_svd = svd_stats(z_bn_tr[idx].astype(np.float64))

    return {
        "max_analytic_err": max_err,
        "has_bn": float(aff["has_bn"]),
        "b_eff": float(b_eff),
        "b_eff_over_ytr_mean": float(b_eff / max(abs(y_tr_mean), 1e-12)),
        "abs_b_eff_over_ytr_mean": float(abs(b_eff) / max(abs(y_tr_mean), 1e-12)),
        "intercept_share_train": float(np.mean(abs(b_eff) / np.maximum(np.abs(lin_tr) + abs(b_eff), 1e-12))),
        "intercept_share_ood": float(np.mean(abs(b_eff) / np.maximum(np.abs(lin_ood) + abs(b_eff), 1e-12))),
        "beta_l2": float(np.linalg.norm(beta)),
        "w_raw_l2": float(np.linalg.norm(aff["w_raw"])),
        "b_raw": float(aff["b_raw"]),
        "eff_slope_per_atom_tr": float(np.mean(lin_tr / n_tr64)),
        "true_per_atom_tr": float(np.mean(y_tr / n_tr64)),
        "slope_ratio_tr": float(np.mean(lin_tr / n_tr64) / max(abs(float(np.mean(y_tr / n_tr64))), 1e-12)),
        "eff_slope_per_atom_ood": float(np.mean(lin_ood / n_ood64)),
        "true_per_atom_ood": float(np.mean(y_ood / n_ood64)),
        "slope_ratio_ood": float(np.mean(lin_ood / n_ood64) / max(abs(float(np.mean(y_ood / n_ood64))), 1e-12)),
        "ood_rmse": rmse(y_ood, yp_ood_chk),
        "ood_slope": ols_slope(y_ood, yp_ood_chk),
        "raw_svd_cond_top50": raw_svd["cond_top50"],
        "raw_svd_eff_rank": float(raw_svd["eff_rank"]),
        "raw_cos_ones_in_colZ": raw_svd["cos_ones_in_colZ"],
        "bn_svd_cond_top50": bn_svd["cond_top50"],
        "bn_svd_eff_rank": float(bn_svd["eff_rank"]),
    }


def fit_zero_intercept_ridge(z_tr, y_tr, z_val, y_val, z_id, z_ood):
    """Closed-form strictly homogeneous ridge y = w^T z (f(0) = 0), alpha chosen strictly on val."""
    # Scale features by a SINGLE global scalar s0 so f(0)=0 is preserved exactly!
    s0 = float(np.sqrt(np.mean(z_tr ** 2)))
    s0 = s0 if s0 > 1e-12 else 1.0
    x_tr = z_tr / s0
    x_val = z_val / s0
    x_id = z_id / s0
    x_ood = z_ood / s0

    best_alpha, best_val, best_w = None, float("inf"), None
    for alpha in (1e-6, 1e-4, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0):
        reg = Ridge(alpha=alpha, fit_intercept=False, solver="cholesky")
        reg.fit(x_tr, y_tr)
        vr = rmse(y_val, reg.predict(x_val))
        if vr < best_val:
            best_val = vr
            best_alpha = alpha
            best_w = reg.coef_.astype(np.float64).reshape(-1) / s0
    return {
        "best_alpha": float(best_alpha),
        "val_rmse": float(best_val),
        "yp_id": z_id @ best_w,
        "yp_ood": z_ood @ best_w,
    }


def fit_affine_ridge(z_tr, y_tr, z_val, y_val, z_id, z_ood):
    """Closed-form standardized affine ridge, alpha chosen strictly on val."""
    mu = z_tr.mean(axis=0, keepdims=True)
    sd = z_tr.std(axis=0, keepdims=True)
    sd = np.where(sd > 1e-8, sd, 1.0)
    x_tr = (z_tr - mu) / sd
    x_val = (z_val - mu) / sd
    x_id = (z_id - mu) / sd
    x_ood = (z_ood - mu) / sd

    best_alpha, best_val, best_reg = None, float("inf"), None
    for alpha in (1e-6, 1e-4, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0):
        reg = Ridge(alpha=alpha, fit_intercept=True, solver="cholesky")
        reg.fit(x_tr, y_tr)
        vr = rmse(y_val, reg.predict(x_val))
        if vr < best_val:
            best_val = vr
            best_alpha = alpha
            best_reg = reg
    return {
        "best_alpha": float(best_alpha),
        "val_rmse": float(best_val),
        "yp_id": best_reg.predict(x_id).astype(np.float64),
        "yp_ood": best_reg.predict(x_ood).astype(np.float64),
    }


def analyze_z5_surgery(
    z_tr: np.ndarray,
    y_tr: np.ndarray,
    n_tr: np.ndarray,
    z_val: np.ndarray,
    y_val: np.ndarray,
    z_id: np.ndarray,
    y_id: np.ndarray,
    n_id: np.ndarray,
    yp_id_orig: np.ndarray,
    z_ood: np.ndarray,
    y_ood: np.ndarray,
    n_ood: np.ndarray,
    yp_ood_orig: np.ndarray,
    params: dict,
) -> dict:
    """Z5: Zero-retrain post-hoc surgery + leak-free support-aware gating (ID & OOD)."""
    z_tr64 = z_tr.astype(np.float64)
    z_val64 = z_val.astype(np.float64)
    z_id64 = z_id.astype(np.float64)
    z_ood64 = z_ood.astype(np.float64)

    # 1. Zero-refit first-order centroid tangent
    W1_raw = params["W1_raw"]
    b1_raw = params["b1_raw"]
    w2 = params["w2"]
    b2 = params["b2"]
    y_mean = params["y_mean"]
    y_scale = params["y_scale"]

    z_bar = z_tr64.mean(axis=0)
    pre_bar = W1_raw @ z_bar + b1_raw
    act_bar = pre_bar > 0.0
    yhat_bar = float(y_mean + y_scale * (np.dot(np.maximum(pre_bar, 0.0), w2) + b2))
    g_bar = y_scale * ((act_bar.astype(np.float64) * w2) @ W1_raw)

    tan_id = yhat_bar + (z_id64 - z_bar[None, :]) @ g_bar
    tan_ood = yhat_bar + (z_ood64 - z_bar[None, :]) @ g_bar

    # 2. Frozen-encoder closed-form affine ridge & zero-intercept ridge
    aff_r = fit_affine_ridge(z_tr64, y_tr, z_val64, y_val, z_id64, z_ood64)
    nob_r = fit_zero_intercept_ridge(z_tr64, y_tr, z_val64, y_val, z_id64, z_ood64)

    # 3. Leak-free gating functions (fit strictly on train split!)
    r_tr = np.linalg.norm(z_tr64, axis=1)
    r_id = np.linalg.norm(z_id64, axis=1)
    r_ood = np.linalg.norm(z_ood64, axis=1)
    r_lo = float(np.percentile(r_tr, 95.0))
    r_hi = float(np.percentile(r_tr, 99.5))
    denom = max(r_hi - r_lo, 1e-12)
    g_rad_id = np.clip((r_id - r_lo) / denom, 0.0, 1.0)
    g_rad_ood = np.clip((r_ood - r_lo) / denom, 0.0, 1.0)

    # Zero-hyperparameter size gate: n > n_max_train
    n_max_tr = int(np.max(n_tr))
    g_size_id = (n_id > n_max_tr).astype(np.float64)
    g_size_ood = (n_ood > n_max_tr).astype(np.float64)

    orig_id_rmse = rmse(y_id, yp_id_orig)
    orig_ood_rmse = rmse(y_ood, yp_ood_orig)

    def pack(yp_i: np.ndarray, yp_o: np.ndarray) -> dict:
        ir = rmse(y_id, yp_i)
        or_ = rmse(y_ood, yp_o)
        return {
            "id_rmse": ir,
            "id_ratio_vs_orig": float(ir / max(orig_id_rmse, 1e-12)),
            "ood_rmse": or_,
            "ood_reduction_vs_orig": float(1.0 - or_ / max(orig_ood_rmse, 1e-12)),
            "ood_slope": ols_slope(y_ood, yp_o),
        }

    heads = {
        "tan_centroid": (tan_id, tan_ood),
        "frozen_ridge_affine": (aff_r["yp_id"], aff_r["yp_ood"]),
        "frozen_ridge_nobias": (nob_r["yp_id"], nob_r["yp_ood"]),
    }

    res = {
        "orig": pack(yp_id_orig, yp_ood_orig),
        "gate_stats": {
            "r_lo_q95": r_lo,
            "r_hi_q995": r_hi,
            "g_rad_id_mean": float(np.mean(g_rad_id)),
            "g_rad_ood_mean": float(np.mean(g_rad_ood)),
            "n_max_tr": float(n_max_tr),
            "g_size_id_mean": float(np.mean(g_size_id)),
            "g_size_ood_mean": float(np.mean(g_size_ood)),
        },
        "ungated": {},
        "rad_gated": {},
        "size_gated": {},
    }
    for name, (hi, ho) in heads.items():
        res["ungated"][name] = pack(hi, ho)
        res["rad_gated"][name] = pack(
            (1.0 - g_rad_id) * yp_id_orig + g_rad_id * hi,
            (1.0 - g_rad_ood) * yp_ood_orig + g_rad_ood * ho,
        )
        res["size_gated"][name] = pack(
            (1.0 - g_size_id) * yp_id_orig + g_size_id * hi,
            (1.0 - g_size_ood) * yp_ood_orig + g_size_ood * ho,
        )
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Run 1 task x 1 seed smoke check")
    args = ap.parse_args()

    t0 = time.time()
    print(f"EXP-V6-DIAG (Chemprop) starting on {DEVICE}", flush=True)
    qm9_truth, qm40_truth = load_raw_truth_maps()

    tasks = CORE_TASKS[:1] if args.smoke else CORE_TASKS
    max_seeds = 1 if args.smoke else 5

    # Cache dataloaders per split family (smiles sequence)
    loader_cache: dict[str, tuple[dict, dict]] = {}

    out = {
        "schema": "icml2027-v6-diag-chemprop",
        "generated_utc": utc(),
        "device": str(DEVICE),
        "z1_skeleton": {},
        "z2_intercept": {},
        "z3_duplication": {},
        "z5_surgery": {},
    }

    dup_corr_pairs = []  # (task, readout, k3_abs_dev_med, qm40_slope_gap, qm40_rmse)

    for block, task, split in tasks:
        tk = f"{task}@{split}"
        is_qm40 = split == "qm40qp"
        split_csv = ROOT / "data" / "splits" / f"{tk}.csv"
        df = pd.read_csv(split_csv, low_memory=False)
        if is_qm40:
            df = fill_x5_truth(df, task.removeprefix("qm9_"), qm9_truth, qm40_truth)

        fam = f"{'qm9' if task.startswith('qm9_') else task}@{split}"
        if fam not in loader_cache:
            loader_cache[fam] = build_dataloaders_for_split(split_csv, batch_size=1024)
        loaders, meta = loader_cache[fam]

        y_tr = df[df["split"] == "train"]["y"].to_numpy(dtype=np.float64)
        y_val = df[df["split"] == "val"]["y"].to_numpy(dtype=np.float64)
        y_id = df[df["split"] == "id"]["y"].to_numpy(dtype=np.float64)
        y_ood = df[df["split"] == "ood"]["y"].to_numpy(dtype=np.float64)
        n_tr = meta["train"]["n_heavy"]
        n_id = meta["id"]["n_heavy"]
        n_ood = meta["ood"]["n_heavy"]
        bins = QM40_BINS if is_qm40 else [("ood_all", int(n_ood.min()), int(n_ood.max()))]

        print(f"\n=== Task {tk} (block={block}) ===", flush=True)
        out["z1_skeleton"][tk] = {}
        out["z2_intercept"][tk] = {}
        out["z3_duplication"][tk] = {}
        out["z5_surgery"][tk] = {}

        # --- 1. Main archived checkpoints: cp_sum, cp_sumbn, cp_sumlinbn ---
        for rd in ("cp_sum", "cp_sumbn", "cp_sumlinbn"):
            z1_seeds, z2_seeds, z3_seeds, z5_seeds = [], [], [], []
            ood_slopes, ood_rmses = [], []
            for s in range(max_seeds):
                ckpt = ROOT / "runs_icml" / block / tk / rd / f"seed{s}" / "chemprop" / "model_0" / "best.pt"
                if not ckpt.is_file():
                    continue
                m = MPNN.load_from_file(ckpt)
                feats = extract_features_general(m, loaders)
                ood_slopes.append(ols_slope(y_ood, feats["ood"]["y_pred"]))
                ood_rmses.append(rmse(y_ood, feats["ood"]["y_pred"]))

                # Z3 duplication strictly on validation split features (label-free!)
                z3_seeds.append(eval_duplication_ratio(m, feats["val"]["z_raw"]))

                if rd in ("cp_sum", "cp_sumbn"):
                    params = extract_head_params(m, rd)
                    z1_seeds.append(
                        analyze_z1_skeleton(
                            feats["train"]["z_raw"], y_tr, n_tr,
                            feats["ood"]["z_raw"], y_ood, n_ood, feats["ood"]["y_pred"],
                            params, bins, is_qm40,
                        )
                    )
                    if rd == "cp_sum":
                        z5_seeds.append(
                            analyze_z5_surgery(
                                feats["train"]["z_raw"], y_tr, n_tr,
                                feats["val"]["z_raw"], y_val,
                                feats["id"]["z_raw"], y_id, n_id, feats["id"]["y_pred"],
                                feats["ood"]["z_raw"], y_ood, n_ood, feats["ood"]["y_pred"],
                                params,
                            )
                        )
                else:
                    aff = extract_affine_params_any(m)
                    z2_seeds.append(
                        analyze_z2_intercept(
                            feats["train"]["z_raw"], y_tr, n_tr,
                            feats["ood"]["z_raw"], y_ood, n_ood,
                            feats["train"]["z_bn"], feats["ood"]["y_pred"], aff,
                        )
                    )

            if z1_seeds:
                agg1 = aggregate_seed_dicts(z1_seeds)
                out["z1_skeleton"][tk][rd] = agg1
                if rd == "cp_sum" and is_qm40 and "large_bin_30_37" in agg1:
                    lb = agg1["large_bin_30_37"]
                    print(
                        f"  [Z1 {tk} {rd}] bin30-37: orig/n={lb['orig_pa_mean']['mean']:.4g}, "
                        f"skel/n={lb['skel_pa_mean']['mean']:.4g}, true/n={lb['true_pa_mean']['mean']:.4g} | "
                        f"r={lb['pearson_orig_vs_skel']['mean']:.4f}, gap_ratio={lb['gap_ratio_skel_over_true']['mean']:.3f}",
                        flush=True,
                    )
            if z2_seeds:
                agg2 = aggregate_seed_dicts(z2_seeds)
                out["z2_intercept"][tk][rd] = agg2
                print(
                    f"  [Z2 {tk} {rd:17s}] b_eff={agg2['b_eff']['mean']:+.4g} "
                    f"(|b|/ytr={agg2['abs_b_eff_over_ytr_mean']['mean']:.3f}) | "
                    f"slope_tr/true={agg2['slope_ratio_tr']['mean']:.3f} | ood={agg2['ood_rmse']['mean']:.4g}",
                    flush=True,
                )
            if z3_seeds:
                agg3 = aggregate_seed_dicts(z3_seeds)
                out["z3_duplication"][tk][rd] = agg3
                if is_qm40:
                    dup_corr_pairs.append({
                        "task": tk,
                        "readout": rd,
                        "k3_abs_dev_med": agg3["k3"]["abs_dev_median"]["mean"],
                        "k3_ratio_med": agg3["k3"]["ratio_median"]["mean"],
                        "qm40_slope": float(np.mean(ood_slopes)),
                        "qm40_abs_slope_err": float(abs(1.0 - np.mean(ood_slopes))),
                        "qm40_ood_rmse": float(np.mean(ood_rmses)),
                    })
            if z5_seeds:
                agg5 = aggregate_seed_dicts(z5_seeds)
                out["z5_surgery"][tk][rd] = agg5
                o_id = agg5["orig"]["id_rmse"]["mean"]
                o_ood = agg5["orig"]["ood_rmse"]["mean"]
                rt = agg5["rad_gated"]["tan_centroid"]
                rr = agg5["rad_gated"]["frozen_ridge_affine"]
                sr = agg5["size_gated"]["frozen_ridge_affine"]
                print(
                    f"  [Z5 {tk} {rd}] orig ID/OOD={o_id:.4g}/{o_ood:.4g} | "
                    f"rad_tan={rt['id_rmse']['mean']:.4g}/{rt['ood_rmse']['mean']:.4g} | "
                    f"rad_ridge={rr['id_rmse']['mean']:.4g}/{rr['ood_rmse']['mean']:.4g} | "
                    f"size_ridge={sr['id_rmse']['mean']:.4g}/{sr['ood_rmse']['mean']:.4g}",
                    flush=True,
                )

        # --- 2. Exp C2 checkpoints: sum_linear, sum_ln_linear, sum_linear_nobias ---
        for var in ("sum_linear", "sum_ln_linear", "sum_linear_nobias"):
            z2_seeds, z3_seeds = [], []
            ood_slopes, ood_rmses = [], []
            for s in range(max_seeds):
                ckpt = ROOT / "runs_icml" / "ExpC2_norm" / tk / var / f"seed{s}" / "chemprop" / "model_0" / "best.pt"
                if not ckpt.is_file():
                    continue
                m = MPNN.load_from_file(ckpt)
                feats = extract_features_general(m, loaders)
                ood_slopes.append(ols_slope(y_ood, feats["ood"]["y_pred"]))
                ood_rmses.append(rmse(y_ood, feats["ood"]["y_pred"]))
                z3_seeds.append(eval_duplication_ratio(m, feats["val"]["z_raw"]))
                if var != "sum_ln_linear":
                    aff = extract_affine_params_any(m)
                    z2_seeds.append(
                        analyze_z2_intercept(
                            feats["train"]["z_raw"], y_tr, n_tr,
                            feats["ood"]["z_raw"], y_ood, n_ood,
                            feats["train"]["z_bn"], feats["ood"]["y_pred"], aff,
                        )
                    )
            if z2_seeds:
                agg2 = aggregate_seed_dicts(z2_seeds)
                out["z2_intercept"][tk][var] = agg2
                print(
                    f"  [Z2 {tk} {var:17s}] b_eff={agg2['b_eff']['mean']:+.4g} "
                    f"(|b|/ytr={agg2['abs_b_eff_over_ytr_mean']['mean']:.3f}) | "
                    f"slope_tr/true={agg2['slope_ratio_tr']['mean']:.3f} | ood={agg2['ood_rmse']['mean']:.4g} (n={len(z2_seeds)})",
                    flush=True,
                )
            if z3_seeds:
                agg3 = aggregate_seed_dicts(z3_seeds)
                out["z3_duplication"][tk][var] = agg3
                if is_qm40:
                    dup_corr_pairs.append({
                        "task": tk,
                        "readout": var,
                        "k3_abs_dev_med": agg3["k3"]["abs_dev_median"]["mean"],
                        "k3_ratio_med": agg3["k3"]["ratio_median"]["mean"],
                        "qm40_slope": float(np.mean(ood_slopes)),
                        "qm40_abs_slope_err": float(abs(1.0 - np.mean(ood_slopes))),
                        "qm40_ood_rmse": float(np.mean(ood_rmses)),
                    })

    # Cross-readout Z3 correlation summary on QM40
    if len(dup_corr_pairs) >= 4:
        xs = np.asarray([p["k3_abs_dev_med"] for p in dup_corr_pairs], dtype=np.float64)
        ys = np.asarray([p["qm40_abs_slope_err"] for p in dup_corr_pairs], dtype=np.float64)
        sp_r = stats.spearmanr(xs, ys)
        out["z3_qm40_cross_model_summary"] = {
            "n_pairs": len(dup_corr_pairs),
            "spearman_k3_dev_vs_slope_err": float(sp_r.statistic),
            "spearman_p_value": float(sp_r.pvalue),
            "pairs": dup_corr_pairs,
        }
        print(
            f"\n[Z3 QM40 Summary] Spearman(|f(3A)/(3f(A))-1|, |1-slope|) = "
            f"{sp_r.statistic:.4f} (p={sp_r.pvalue:.3e}, n={len(dup_corr_pairs)})",
            flush=True,
        )

    out_p = ROOT / "results_table_inputs" / ("icml_v6_diag_chemprop_smoke.json" if args.smoke else "icml_v6_diag_chemprop.json")
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nDone in {time.time() - t0:.1f}s. Wrote {out_p} ({out_p.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
