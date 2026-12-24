#!/usr/bin/env python3
"""Exp C1: Zero-Retrain Compression Mechanism Autopsy on Saved Chemprop Checkpoints.

Runs from the repository root on GPU.
Analyzes WHY SGD-trained sum-MLP systematically compresses downward (slope ~0.41) and
WHY sum+BN explodes even worse (1.9x-3.1x on QM9 sizeood; 104 / 63.6 / 0.341 on QM40),
whereas sum-BN-linear preserves exact slope (0.94-0.99):

1. Exact analytical ReLU activation masks a(z) = 1[W1 z_tilde + b1 > 0] across n = 1..37:
   - Active ReLU fraction on train vs. QM40 heavy-atom bins.
   - ReLU cone flip rate relative to training centroid a(mu_tr).
   - Violations of training-invariant units (always-active units turning OFF; always-dead turning ON).
2. Exact analytical local radial slope s_loc(G) = <grad_z y_hat(z_G), z_G / n_G> across n:
   - Compares local per-atom slope in-distribution (n <= 9) vs. QM40 (n = 12..37) and true y/n.
   - Signed decomposition of slope drift Delta_s = <g(z_G) - g(z_bar_tr), z_G / n_G> into:
       (a) deactivated units (active at train centroid, dead on OOD)
       (b) newly activated units (dead at train centroid, active on OOD)
3. Zero-Refit First-Order Interior Tangent Linearization Test:
   - Evaluates the trained MLP's OWN first-order Taylor expansion at the training centroid
     y_tan(z) = y_hat(z_bar_tr) + <g(z_bar_tr), z - z_bar_tr>
     and using mean training Jacobian g_bar_tr = E_train[g(z_i)]
     WITHOUT fitting a single new parameter!
   - Isolates how much of the slope collapse occurs strictly from crossing exterior ReLU kinks.
4. BN Radial Amplification Diagnosis (sum-MLP vs. sum+BN vs. sum-BN-linear):
   - Compares ||z_ood|| / max_tr ||z_tr|| vs. ||BN(z_ood)|| / max_tr ||BN(z_tr)||
     explaining why centering at mu_tr before ReLU amplifies cone flips in sum+BN while
     folding algebraically into a single affine map in sum-BN-linear.

Outputs: results_table_inputs/mechanism_expc1_v5.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import chemprop_plug  # noqa: F401,E402
from chemprop.models import MPNN  # noqa: E402
from run_theory_bridge_exp3 import (  # noqa: E402
    DEVICE,
    build_dataloaders_for_split,
    extract_features_and_preds,
    fill_x5_truth,
    load_raw_truth_maps,
    mean_std_dict,
    ols_slope,
    rmse,
)

QM40_BINS = [
    ("12", 12, 12),
    ("15", 15, 15),
    ("20", 20, 20),
    ("25", 25, 25),
    ("30", 30, 30),
    ("35", 35, 35),
    ("36-37", 36, 37),
]


def extract_head_params(model: MPNN, readout: str) -> dict:
    """Extract exact float64 affine/MLP head weights & BN/output_transform scalars."""
    ot = model.predictor.output_transform
    y_mean = float(ot.mean.detach().cpu().numpy().reshape(-1)[0])
    y_scale = float(ot.scale.detach().cpu().numpy().reshape(-1)[0])

    has_bn = isinstance(model.bn, torch.nn.BatchNorm1d)
    if has_bn:
        bn_mean = model.bn.running_mean.detach().cpu().numpy().astype(np.float64)
        bn_var = model.bn.running_var.detach().cpu().numpy().astype(np.float64)
        bn_eps = float(model.bn.eps)
        bn_gamma = model.bn.weight.detach().cpu().numpy().astype(np.float64)
        bn_beta = model.bn.bias.detach().cpu().numpy().astype(np.float64)
        bn_scale = bn_gamma / np.sqrt(bn_var + bn_eps)
        bn_shift = bn_beta - bn_scale * bn_mean
    else:
        bn_scale = None
        bn_shift = None

    ffn = model.predictor.ffn
    if readout == "cp_sumlinbn":
        lin = ffn[0][0]
        w = lin.weight.detach().cpu().numpy().astype(np.float64).reshape(-1)
        b = float(lin.bias.detach().cpu().numpy().reshape(-1)[0])
        # Effective affine map on raw z: y = beta^T z + c
        beta = y_scale * (w * bn_scale if has_bn else w)
        intercept = y_mean + y_scale * (b + (float(np.dot(w, bn_shift)) if has_bn else 0.0))
        return {
            "kind": "affine",
            "has_bn": has_bn,
            "bn_scale": bn_scale,
            "bn_shift": bn_shift,
            "beta": beta,
            "intercept": intercept,
            "y_mean": y_mean,
            "y_scale": y_scale,
        }
    else:
        lin1 = ffn[0][0]
        lin2 = ffn[1][2]
        W1 = lin1.weight.detach().cpu().numpy().astype(np.float64)  # (H, D)
        b1 = lin1.bias.detach().cpu().numpy().astype(np.float64)    # (H,)
        w2 = lin2.weight.detach().cpu().numpy().astype(np.float64).reshape(-1)  # (H,)
        b2 = float(lin2.bias.detach().cpu().numpy().reshape(-1)[0])
        # Fold BN into effective W1_raw, b1_raw acting directly on raw z_G:
        # W1 * (bn_scale * z + bn_shift) + b1 = (W1 * bn_scale) * z + (W1 @ bn_shift + b1)
        if has_bn:
            W1_raw = W1 * bn_scale[None, :]
            b1_raw = W1 @ bn_shift + b1
        else:
            W1_raw = W1.copy()
            b1_raw = b1.copy()
        return {
            "kind": "relu_mlp",
            "has_bn": has_bn,
            "bn_scale": bn_scale,
            "bn_shift": bn_shift,
            "W1": W1,
            "b1": b1,
            "W1_raw": W1_raw,
            "b1_raw": b1_raw,
            "w2": w2,
            "b2": b2,
            "y_mean": y_mean,
            "y_scale": y_scale,
        }


def analyze_mlp_checkpoint(
    z_tr: np.ndarray,
    y_tr: np.ndarray,
    n_tr: np.ndarray,
    z_ood: np.ndarray,
    y_ood: np.ndarray,
    n_ood: np.ndarray,
    yp_ood_model: np.ndarray,
    z_bn_tr: np.ndarray,
    z_bn_ood: np.ndarray,
    params: dict,
    bins: list[tuple[str, int, int]],
) -> dict:
    """Exact analytical autopsy of a trained 1-hidden-layer ReLU MLP head."""
    W1_raw = params["W1_raw"]  # (H, D)
    b1_raw = params["b1_raw"]  # (H,)
    w2 = params["w2"]          # (H,)
    b2 = params["b2"]
    y_mean = params["y_mean"]
    y_scale = params["y_scale"]

    z_tr64 = z_tr.astype(np.float64)
    z_ood64 = z_ood.astype(np.float64)
    H = W1_raw.shape[0]

    # Exact forward & verification against PyTorch output
    pre_tr = z_tr64 @ W1_raw.T + b1_raw[None, :]
    act_tr = pre_tr > 0.0
    yp_tr_chk = y_mean + y_scale * ((np.maximum(pre_tr, 0.0) @ w2) + b2)

    pre_ood = z_ood64 @ W1_raw.T + b1_raw[None, :]
    act_ood = pre_ood > 0.0
    yp_ood_chk = y_mean + y_scale * ((np.maximum(pre_ood, 0.0) @ w2) + b2)
    max_analytic_err = float(np.max(np.abs(yp_ood_chk - yp_ood_model)))
    assert max_analytic_err < 1e-3, f"Analytical head mismatch: {max_analytic_err}"

    # Training centroid & exact local Jacobian at centroid + mean training Jacobian
    z_bar_tr = z_tr64.mean(axis=0)
    pre_bar = W1_raw @ z_bar_tr + b1_raw
    act_bar = pre_bar > 0.0
    yhat_bar = float(y_mean + y_scale * (np.dot(np.maximum(pre_bar, 0.0), w2) + b2))
    g_bar_centroid = y_scale * ((act_bar.astype(np.float64) * w2) @ W1_raw)  # (D,)

    # Mean training Jacobian: E_tr[g(z_i)] = y_scale * (p_act_tr * w2) @ W1_raw
    p_act_tr = act_tr.mean(axis=0)  # (H,)
    g_mean_tr = y_scale * ((p_act_tr * w2) @ W1_raw)
    yhat_mean_tr = float(yp_tr_chk.mean())

    # Zero-refit first-order interior tangent linearizations!
    yp_tan_centroid = yhat_bar + (z_ood64 - z_bar_tr[None, :]) @ g_bar_centroid
    yp_tan_meanjac = yhat_mean_tr + (z_ood64 - z_bar_tr[None, :]) @ g_mean_tr

    # Per-molecule local radial slope s_loc(G) = <g(z_G), z_G / n_G>
    # Notice: <g(z_G), h_bar> = y_scale * sum_j a_j(z_G) * w2_j * (W1_raw[j] @ h_bar)
    # Using vectorized dot product:
    # Let U_tr = (z_tr64 / n_tr[:, None]) @ W1_raw.T  (N_tr, H) -> per-atom pre-act slope of each unit!
    hbar_tr = z_tr64 / np.maximum(n_tr[:, None].astype(np.float64), 1.0)
    hbar_ood = z_ood64 / np.maximum(n_ood[:, None].astype(np.float64), 1.0)

    unit_slope_tr = (hbar_tr @ W1_raw.T) * (y_scale * w2[None, :])      # (N_tr, H)
    unit_slope_ood = (hbar_ood @ W1_raw.T) * (y_scale * w2[None, :])    # (N_ood, H)

    s_loc_tr = np.sum(act_tr * unit_slope_tr, axis=1)
    s_loc_ood = np.sum(act_ood * unit_slope_ood, axis=1)
    # Reference interior slope evaluated along OOD molecule's own composition direction hbar_ood
    s_ref_centroid_ood = np.sum(act_bar[None, :] * unit_slope_ood, axis=1)
    s_ref_meanjac_ood = hbar_ood @ g_mean_tr

    # Signed decomposition of slope drift relative to training centroid mask act_bar:
    # delta_s = s_loc_ood - s_ref_centroid_ood
    #         = sum_{newly ON} (+unit_slope) + sum_{turned OFF} (-unit_slope)
    turned_off = act_bar[None, :] & (~act_ood)
    turned_on = (~act_bar[None, :]) & act_ood
    drift_from_off = -np.sum(turned_off * unit_slope_ood, axis=1)
    drift_from_on = np.sum(turned_on * unit_slope_ood, axis=1)
    drift_total = s_loc_ood - s_ref_centroid_ood

    # Also decompose unit_slope sign for turned_off and turned_on
    # For a unit j to turn OFF as n grows from n_tr to n_ood, we must have W1_raw_j @ h_bar < 0 while b1_raw_j > 0.
    # For a unit j to turn ON as n grows, we must have W1_raw_j @ h_bar > 0 while b1_raw_j < 0.
    # So:
    #   - If w2_j > 0 and unit turns OFF -> unit_slope < 0 -> -unit_slope > 0 (pushes slope UP!)
    #   - If w2_j < 0 and unit turns OFF -> unit_slope > 0 -> -unit_slope < 0 (pushes slope DOWN!)
    #   - If w2_j > 0 and unit turns ON  -> unit_slope > 0 -> +unit_slope > 0 (pushes slope UP!)
    #   - If w2_j < 0 and unit turns ON  -> unit_slope < 0 -> +unit_slope < 0 (pushes slope DOWN!)
    # Check exact counts & slope contributions of all 4 quadrants!
    pos_w2 = (w2 > 0)[None, :]
    neg_w2 = (w2 < 0)[None, :]
    q_off_pos_w2 = -np.sum((turned_off & pos_w2) * unit_slope_ood, axis=1)
    q_off_neg_w2 = -np.sum((turned_off & neg_w2) * unit_slope_ood, axis=1)
    q_on_pos_w2 = np.sum((turned_on & pos_w2) * unit_slope_ood, axis=1)
    q_on_neg_w2 = np.sum((turned_on & neg_w2) * unit_slope_ood, axis=1)

    # Training-invariant units: always active (>99% train) or always dead (<1% train)
    always_on_tr = p_act_tr > 0.99
    always_off_tr = p_act_tr < 0.01
    n_always_on = int(always_on_tr.sum())
    n_always_off = int(always_off_tr.sum())

    # Flip rates
    flip_tr_vs_centroid = np.mean(act_tr != act_bar[None, :], axis=1)
    flip_ood_vs_centroid = np.mean(act_ood != act_bar[None, :], axis=1)

    # Radial extrusion ratios in raw z_G and in post-BN space (if BN exists)
    tr_raw_norm = np.linalg.norm(z_tr64, axis=1)
    ood_raw_norm = np.linalg.norm(z_ood64, axis=1)
    raw_ratio = ood_raw_norm / max(float(tr_raw_norm.max()), 1e-12)

    tr_bn_norm = np.linalg.norm(z_bn_tr.astype(np.float64), axis=1)
    ood_bn_norm = np.linalg.norm(z_bn_ood.astype(np.float64), axis=1)
    bn_ratio = ood_bn_norm / max(float(tr_bn_norm.max()), 1e-12)

    # Also standardized distance from training centroid ||x - mu_tr|| / max_tr ||x_tr - mu_tr||
    tr_c_norm = np.linalg.norm(z_tr64 - z_bar_tr[None, :], axis=1)
    ood_c_norm = np.linalg.norm(z_ood64 - z_bar_tr[None, :], axis=1)
    centered_raw_ratio = ood_c_norm / max(float(tr_c_norm.max()), 1e-12)

    # Bias dominance: median |b1_j| / (|W1_j @ z| + |b1_j|) across units on train vs ood
    lin_tr_abs = np.abs(z_tr64 @ W1_raw.T)
    lin_ood_abs = np.abs(z_ood64 @ W1_raw.T)
    b_abs = np.abs(b1_raw)[None, :]
    bias_share_tr = float(np.mean(b_abs / np.maximum(lin_tr_abs + b_abs, 1e-12)))
    bias_share_ood = float(np.mean(b_abs / np.maximum(lin_ood_abs + b_abs, 1e-12)))

    # Per-bin trajectory
    bin_stats = {}
    for bname, lo, hi in bins:
        mask = (n_ood >= lo) & (n_ood <= hi)
        if mask.sum() == 0:
            continue
        bin_stats[bname] = {
            "count": int(mask.sum()),
            "true_per_atom": float(np.mean(y_ood[mask] / n_ood[mask])),
            "pred_per_atom": float(np.mean(yp_ood_chk[mask] / n_ood[mask])),
            "s_loc_mean": float(np.mean(s_loc_ood[mask])),
            "s_ref_meanjac_mean": float(np.mean(s_ref_meanjac_ood[mask])),
            "s_loc_ratio_vs_meanjac": float(np.mean(s_loc_ood[mask]) / max(abs(float(np.mean(s_ref_meanjac_ood[mask]))), 1e-12)),
            "active_frac": float(np.mean(act_ood[mask])),
            "flip_vs_centroid": float(np.mean(flip_ood_vs_centroid[mask])),
            "drift_total": float(np.mean(drift_total[mask])),
            "drift_from_off": float(np.mean(drift_from_off[mask])),
            "drift_from_on": float(np.mean(drift_from_on[mask])),
            "ood_rmse": rmse(y_ood[mask], yp_ood_chk[mask]),
            "tan_meanjac_rmse": rmse(y_ood[mask], yp_tan_meanjac[mask]),
        }

    return {
        "max_analytic_err": max_analytic_err,
        "orig_ood_rmse": rmse(y_ood, yp_ood_chk),
        "orig_ood_slope": ols_slope(y_ood, yp_ood_chk),
        "tan_centroid_ood_rmse": rmse(y_ood, yp_tan_centroid),
        "tan_centroid_ood_slope": ols_slope(y_ood, yp_tan_centroid),
        "tan_meanjac_ood_rmse": rmse(y_ood, yp_tan_meanjac),
        "tan_meanjac_ood_slope": ols_slope(y_ood, yp_tan_meanjac),
        "tan_meanjac_reduction_vs_orig": float(1.0 - rmse(y_ood, yp_tan_meanjac) / rmse(y_ood, yp_ood_chk)),
        "train_true_per_atom": float(np.mean(y_tr / np.maximum(n_tr, 1))),
        "train_s_loc_mean": float(np.mean(s_loc_tr)),
        "ood_true_per_atom": float(np.mean(y_ood / np.maximum(n_ood, 1))),
        "ood_s_loc_mean": float(np.mean(s_loc_ood)),
        "ood_s_ref_centroid_mean": float(np.mean(s_ref_centroid_ood)),
        "ood_s_ref_meanjac_mean": float(np.mean(s_ref_meanjac_ood)),
        "s_loc_retention_ood_vs_meanjac": float(np.mean(s_loc_ood) / max(abs(float(np.mean(s_ref_meanjac_ood))), 1e-12)),
        "active_frac_train": float(np.mean(act_tr)),
        "active_frac_ood": float(np.mean(act_ood)),
        "flip_rate_train_vs_centroid": float(np.mean(flip_tr_vs_centroid)),
        "flip_rate_ood_vs_centroid": float(np.mean(flip_ood_vs_centroid)),
        "frac_turned_off_ood": float(np.mean(turned_off)),
        "frac_turned_on_ood": float(np.mean(turned_on)),
        "n_always_on_train_units": n_always_on,
        "n_always_off_train_units": n_always_off,
        "frac_always_on_violated_ood": float(np.mean(~act_ood[:, always_on_tr])) if n_always_on > 0 else 0.0,
        "frac_always_off_violated_ood": float(np.mean(act_ood[:, always_off_tr])) if n_always_off > 0 else 0.0,
        "drift_total_mean": float(np.mean(drift_total)),
        "drift_from_off_mean": float(np.mean(drift_from_off)),
        "drift_from_on_mean": float(np.mean(drift_from_on)),
        "drift_quadrants": {
            "off_pos_w2": float(np.mean(q_off_pos_w2)),
            "off_neg_w2": float(np.mean(q_off_neg_w2)),
            "on_pos_w2": float(np.mean(q_on_pos_w2)),
            "on_neg_w2": float(np.mean(q_on_neg_w2)),
        },
        "radial_raw_median": float(np.median(raw_ratio)),
        "radial_raw_p95": float(np.percentile(raw_ratio, 95)),
        "radial_raw_frac_gt1": float(np.mean(raw_ratio > 1.0)),
        "radial_centered_raw_median": float(np.median(centered_raw_ratio)),
        "radial_bn_median": float(np.median(bn_ratio)),
        "radial_bn_p95": float(np.percentile(bn_ratio, 95)),
        "radial_bn_frac_gt1": float(np.mean(bn_ratio > 1.0)),
        "bias_share_train": bias_share_tr,
        "bias_share_ood": bias_share_ood,
        "bins": bin_stats,
    }


def analyze_affine_checkpoint(
    z_tr: np.ndarray,
    y_tr: np.ndarray,
    n_tr: np.ndarray,
    z_ood: np.ndarray,
    y_ood: np.ndarray,
    n_ood: np.ndarray,
    yp_ood_model: np.ndarray,
    z_bn_tr: np.ndarray,
    z_bn_ood: np.ndarray,
    params: dict,
    bins: list[tuple[str, int, int]],
) -> dict:
    beta = params["beta"]
    intercept = params["intercept"]
    z_tr64 = z_tr.astype(np.float64)
    z_ood64 = z_ood.astype(np.float64)
    yp_ood_chk = z_ood64 @ beta + intercept
    max_analytic_err = float(np.max(np.abs(yp_ood_chk - yp_ood_model)))
    assert max_analytic_err < 1e-3, f"Affine mismatch: {max_analytic_err}"

    hbar_tr = z_tr64 / np.maximum(n_tr[:, None].astype(np.float64), 1.0)
    hbar_ood = z_ood64 / np.maximum(n_ood[:, None].astype(np.float64), 1.0)
    s_loc_tr = hbar_tr @ beta
    s_loc_ood = hbar_ood @ beta

    tr_bn_norm = np.linalg.norm(z_bn_tr.astype(np.float64), axis=1)
    ood_bn_norm = np.linalg.norm(z_bn_ood.astype(np.float64), axis=1)
    bn_ratio = ood_bn_norm / max(float(tr_bn_norm.max()), 1e-12)

    bin_stats = {}
    for bname, lo, hi in bins:
        mask = (n_ood >= lo) & (n_ood <= hi)
        if mask.sum() == 0:
            continue
        bin_stats[bname] = {
            "count": int(mask.sum()),
            "true_per_atom": float(np.mean(y_ood[mask] / n_ood[mask])),
            "pred_per_atom": float(np.mean(yp_ood_chk[mask] / n_ood[mask])),
            "s_loc_mean": float(np.mean(s_loc_ood[mask])),
            "ood_rmse": rmse(y_ood[mask], yp_ood_chk[mask]),
        }

    return {
        "max_analytic_err": max_analytic_err,
        "orig_ood_rmse": rmse(y_ood, yp_ood_chk),
        "orig_ood_slope": ols_slope(y_ood, yp_ood_chk),
        "train_s_loc_mean": float(np.mean(s_loc_tr)),
        "ood_s_loc_mean": float(np.mean(s_loc_ood)),
        "radial_bn_median": float(np.median(bn_ratio)),
        "radial_bn_p95": float(np.percentile(bn_ratio, 95)),
        "bins": bin_stats,
    }


def aggregate_seed_dicts(seed_list: list[dict]) -> dict:
    """Aggregate scalar & nested dict metrics across 5 seeds with mean/std."""
    out = {}
    keys = seed_list[0].keys()
    for k in keys:
        v0 = seed_list[0][k]
        if isinstance(v0, (int, float)):
            out[k] = mean_std_dict([float(s[k]) for s in seed_list])
        elif isinstance(v0, dict):
            out[k] = aggregate_seed_dicts([s[k] for s in seed_list])
    return out


def run_suite(block: str, suffix: str, props: list[str], qm9_truth: dict, qm40_truth: dict, bins: list, n_seeds: int = 5):
    print(f"\n=== Exp C1 Mechanism Autopsy: {block} ({suffix}) ===", flush=True)
    ref_csv = ROOT / "data" / "splits" / f"qm9_{props[0]}@{suffix}.csv"
    loaders, meta = build_dataloaders_for_split(ref_csv, batch_size=1024)
    ref_smiles = pd.read_csv(ref_csv, low_memory=False)["smiles"].tolist()

    suite_out = {}
    for prop in props:
        tk = f"qm9_{prop}@{suffix}"
        split_csv = ROOT / "data" / "splits" / f"{tk}.csv"
        df = pd.read_csv(split_csv, low_memory=False)
        if suffix in ("qm40qp", "qm40ap"):
            df = fill_x5_truth(df, prop, qm9_truth, qm40_truth)
        if df["smiles"].tolist() != ref_smiles:
            loaders, meta = build_dataloaders_for_split(split_csv, batch_size=1024)
            ref_smiles = df["smiles"].tolist()

        y_tr = df[df["split"] == "train"]["y"].to_numpy(dtype=np.float64)
        y_ood = df[df["split"] == "ood"]["y"].to_numpy(dtype=np.float64)
        n_tr = meta["train"]["n_heavy"]
        n_ood = meta["ood"]["n_heavy"]

        prop_out = {}
        for rd in ("cp_sum", "cp_sumbn", "cp_sumlinbn"):
            seed_res = []
            for s in range(n_seeds):
                ckpt = ROOT / "runs_icml" / block / tk / rd / f"seed{s}" / "chemprop" / "model_0" / "best.pt"
                m = MPNN.load_from_file(ckpt)
                feats = extract_features_and_preds(m, loaders)
                params = extract_head_params(m, rd)
                if rd == "cp_sumlinbn":
                    r = analyze_affine_checkpoint(
                        feats["train"]["z_raw"], y_tr, n_tr,
                        feats["ood"]["z_raw"], y_ood, n_ood, feats["ood"]["y_pred"],
                        feats["train"]["z_bn"], feats["ood"]["z_bn"],
                        params, bins,
                    )
                else:
                    r = analyze_mlp_checkpoint(
                        feats["train"]["z_raw"], y_tr, n_tr,
                        feats["ood"]["z_raw"], y_ood, n_ood, feats["ood"]["y_pred"],
                        feats["train"]["z_bn"], feats["ood"]["z_bn"],
                        params, bins,
                    )
                seed_res.append(r)

            agg = aggregate_seed_dicts(seed_res)
            prop_out[rd] = agg
            if rd != "cp_sumlinbn":
                print(
                    f"  [{tk} | {rd}] orig={agg['orig_ood_rmse']['mean']:.4g}(sl={agg['orig_ood_slope']['mean']:.3f}) | "
                    f"ZERO-REFIT meanJacTan={agg['tan_meanjac_ood_rmse']['mean']:.4g}(sl={agg['tan_meanjac_ood_slope']['mean']:.3f}, "
                    f"red={agg['tan_meanjac_reduction_vs_orig']['mean']*100:+.1f}%) | "
                    f"s_loc_retain={agg['s_loc_retention_ood_vs_meanjac']['mean']:.3f} | "
                    f"flip(tr->ood)={agg['flip_rate_train_vs_centroid']['mean']*100:.1f}%->{agg['flip_rate_ood_vs_centroid']['mean']*100:.1f}% | "
                    f"drift(off/on)={agg['drift_from_off_mean']['mean']:+.3g}/{agg['drift_from_on_mean']['mean']:+.3g} | "
                    f"bn_rad_med={agg['radial_bn_median']['mean']:.2f}x",
                    flush=True,
                )
            else:
                print(
                    f"  [{tk} | {rd}] orig={agg['orig_ood_rmse']['mean']:.4g}(sl={agg['orig_ood_slope']['mean']:.3f}) | "
                    f"s_loc(tr->ood)={agg['train_s_loc_mean']['mean']:.3g}->{agg['ood_s_loc_mean']['mean']:.3g} | "
                    f"bn_rad_med={agg['radial_bn_median']['mean']:.2f}x",
                    flush=True,
                )
        suite_out[prop] = prop_out
    return suite_out


def main() -> None:
    t0 = time.time()
    print(f"Exp C1 running on {DEVICE}", flush=True)
    qm9_truth, qm40_truth = load_raw_truth_maps()
    sizeood_bins = [("9", 9, 9)]
    res = {
        "schema": "icml2027-mechanism-expc1-v5",
        "device": str(DEVICE),
        "X4_sizeood": run_suite("X4-a", "sizeood", ["alpha", "cv", "zpve"], qm9_truth, qm40_truth, sizeood_bins, n_seeds=5),
        "X5_Qp_QM9_to_QM40": run_suite("X5-Qp", "qm40qp", ["alpha", "cv", "zpve"], qm9_truth, qm40_truth, QM40_BINS, n_seeds=5),
    }
    out_p = ROOT / "results_table_inputs" / "mechanism_expc1_v5.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nDone in {time.time() - t0:.1f}s. Wrote {out_p} ({out_p.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
