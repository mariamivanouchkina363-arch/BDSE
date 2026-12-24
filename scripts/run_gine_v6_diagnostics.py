#!/usr/bin/env python3
"""ICML 2027 Phase-1 Zero-Retrain Diagnostics & Surgery on PyG GINE Checkpoints.

Runs from the repository root on 1 GPU.
Contract: EXP-V6-DIAG (Claims C1, C2, C4) — ZERO encoder retraining!

Modules strictly on saved runs_icml/ExpB_gine checkpoints (7 tasks x 5 seeds):
  G-Z1. Bias-Free Asymptotic Skeleton & ReLU Shutdown Autopsy on GINE sum_mlp (independent 2D MPNN!).
  G-Z3. Label-Free Non-Interacting Duplication Test f(kA)/(k*f(A)) across all 5 GINE readouts.
  G-Z4a. Zero-Retrain Post-Hoc Surgery on GINE sum_mlp (centroid tangent + frozen ridge affine/nobias).
  G-Z4b. GINE add_bn QM40 Instability Autopsy: per-atom pre-sum projection ||phi(h_v)|| norm excursion
         and effective affine parameters across all 5 seeds (explaining why 3 seeds exploded to 155/130).
  G-Z5. Support-Aware Radial & Size-Gated Surgery on GINE sum_mlp (ID & OOD RMSE).

Usage:
  Smoke (qm9_alpha@sizeood seed0):
    python scripts/run_gine_v6_diagnostics.py --smoke
  Full run (~10 min on 1x RTX 4090):
    python scripts/run_gine_v6_diagnostics.py

Outputs: results_table_inputs/icml_v6_diag_gine.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.linear_model import Ridge
from torch_geometric.loader import DataLoader
from torch_geometric.nn import global_add_pool, global_mean_pool

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_gine_expb import (  # noqa: E402
    CACHE_DIR,
    READOUTS,
    RUN_ROOT as GINE_RUN_ROOT,
    TASKS,
    CachedGraphDataset,
    GINEModel,
    fill_x5_truth,
    load_raw_truth_maps,
    ols_slope,
    rmse,
    split_family_key,
    utc,
)

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
QM40_BINS = [("12", 12, 12), ("15", 15, 15), ("20", 20, 20), ("25", 25, 25), ("30", 30, 30), ("35", 35, 35), ("36-37", 36, 37)]


def mean_std_dict(vals: list[float]) -> dict:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "min": float(arr.min()),
        "max": float(arr.max()),
        "values": [float(v) for v in arr],
    }


def aggregate_seed_dicts(seed_list: list[dict]) -> dict:
    out = {}
    for k in seed_list[0].keys():
        v0 = seed_list[0][k]
        if isinstance(v0, (int, float)):
            out[k] = mean_std_dict([float(s[k]) for s in seed_list])
        elif isinstance(v0, dict):
            out[k] = aggregate_seed_dicts([s[k] for s in seed_list])
    return out


def load_gine_ckpt(ckpt_path: Path):
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = GINEModel(
        atom_dim=payload["atom_dim"],
        edge_dim=payload["edge_dim"],
        hidden_dim=payload["hidden_dim"],
        num_layers=payload["num_layers"],
        readout=payload["readout"],
    )
    model.load_state_dict(payload["model_state_dict"])
    model.eval().to(DEVICE)
    return model, float(payload["y_mu"]), float(payload["y_sd"])


@torch.no_grad()
def extract_gine_features(model: GINEModel, y_mu: float, y_sd: float, loaders: dict, track_atom_norms: bool = False) -> dict:
    model.eval().to(DEVICE)
    out = {}
    for sp, loader in loaders.items():
        zs_raw, zs_bn, preds = [], [], []
        hv_norms, phi_norms = [], []
        for batch in loader:
            batch = batch.to(DEVICE)
            hv = model.encode_atoms(batch.x, batch.edge_index, batch.edge_attr)
            if track_atom_norms:
                hv_norms.append(torch.linalg.norm(hv, dim=1).cpu().numpy().astype(np.float32))
            if model.pre_proj is not None:
                hv_post = model.pre_proj(hv)
                if track_atom_norms:
                    phi_norms.append(torch.linalg.norm(hv_post, dim=1).cpu().numpy().astype(np.float32))
            else:
                hv_post = hv
            if model.readout == "mean_mlp":
                z_raw = global_mean_pool(hv_post, batch.batch)
            else:
                z_raw = global_add_pool(hv_post, batch.batch)
            z_bn = model.pool_bn(z_raw)
            yp = model.head(z_bn).squeeze(-1).cpu().numpy().astype(np.float64) * y_sd + y_mu
            zs_raw.append(z_raw.cpu().numpy().astype(np.float32))
            zs_bn.append(z_bn.cpu().numpy().astype(np.float32))
            preds.append(yp)
        rec = {
            "z_raw": np.concatenate(zs_raw, axis=0),
            "z_bn": np.concatenate(zs_bn, axis=0),
            "y_pred": np.concatenate(preds, axis=0),
        }
        if track_atom_norms:
            rec["hv_norm"] = np.concatenate(hv_norms, axis=0)
            if phi_norms:
                rec["phi_norm"] = np.concatenate(phi_norms, axis=0)
        out[sp] = rec
    return out


def extract_gine_mlp_params(model: GINEModel, y_mu: float, y_sd: float) -> dict:
    lin1 = model.head[0]
    lin2 = model.head[2]
    W1 = lin1.weight.detach().cpu().numpy().astype(np.float64)
    b1 = lin1.bias.detach().cpu().numpy().astype(np.float64)
    w2 = lin2.weight.detach().cpu().numpy().astype(np.float64).reshape(-1)
    b2 = float(lin2.bias.detach().cpu().numpy().reshape(-1)[0])
    has_bn = isinstance(model.pool_bn, torch.nn.BatchNorm1d)
    if has_bn:
        bm = model.pool_bn.running_mean.detach().cpu().numpy().astype(np.float64)
        bv = model.pool_bn.running_var.detach().cpu().numpy().astype(np.float64)
        be = float(model.pool_bn.eps)
        bg = model.pool_bn.weight.detach().cpu().numpy().astype(np.float64)
        bb = model.pool_bn.bias.detach().cpu().numpy().astype(np.float64)
        bs = bg / np.sqrt(bv + be)
        bt = bb - bs * bm
        W1_raw = W1 * bs[None, :]
        b1_raw = W1 @ bt + b1
    else:
        W1_raw = W1.copy()
        b1_raw = b1.copy()
    return {"W1_raw": W1_raw, "b1_raw": b1_raw, "w2": w2, "b2": b2, "y_mean": y_mu, "y_scale": y_sd}


def extract_gine_affine_params(model: GINEModel, y_mu: float, y_sd: float) -> dict:
    w = model.head.weight.detach().cpu().numpy().astype(np.float64).reshape(-1)
    b = float(model.head.bias.detach().cpu().numpy().reshape(-1)[0])
    has_bn = isinstance(model.pool_bn, torch.nn.BatchNorm1d)
    if has_bn:
        bm = model.pool_bn.running_mean.detach().cpu().numpy().astype(np.float64)
        bv = model.pool_bn.running_var.detach().cpu().numpy().astype(np.float64)
        be = float(model.pool_bn.eps)
        bg = model.pool_bn.weight.detach().cpu().numpy().astype(np.float64)
        bb = model.pool_bn.bias.detach().cpu().numpy().astype(np.float64)
        bs = bg / np.sqrt(bv + be)
        bt = bb - bs * bm
        beta = y_sd * (w * bs)
        b_eff = y_mu + y_sd * (b + float(np.dot(w, bt)))
    else:
        beta = y_sd * w
        b_eff = y_mu + y_sd * b
    return {"beta": beta, "b_eff": b_eff, "w_raw": w, "b_raw": b}


@torch.no_grad()
def eval_gine_duplication(model: GINEModel, y_mu: float, y_sd: float, z_ref: np.ndarray, ks: tuple[int, ...] = (2, 3, 4)) -> dict:
    """Exact disconnected k-copy test: for mean_mlp z_{kA}=z_A (invariance -> ratio=1/k); for sum/add z_{kA}=k*z_A."""
    model.eval().to(DEVICE)
    z_t = torch.from_numpy(z_ref.astype(np.float32)).to(DEVICE)
    is_mean = model.readout == "mean_mlp"

    def pred_z(z_in: torch.Tensor) -> np.ndarray:
        outs = []
        for i in range(0, len(z_in), 2048):
            zb = z_in[i : i + 2048]
            yb = model.head(model.pool_bn(zb)).squeeze(-1).cpu().numpy().astype(np.float64) * y_sd + y_mu
            outs.append(yb)
        return np.concatenate(outs, axis=0)

    y1 = pred_z(z_t)
    floor = max(1e-6, 1e-3 * float(np.median(np.abs(y1))))
    valid = np.abs(y1) > floor
    out = {"valid_frac": float(np.mean(valid))}
    for k in ks:
        zk = z_t if is_mean else z_t * float(k)
        yk = pred_z(zk)
        ratio = yk[valid] / (float(k) * y1[valid])
        dev = np.abs(ratio - 1.0)
        out[f"k{k}"] = {
            "ratio_median": float(np.median(ratio)),
            "ratio_mean": float(np.mean(ratio)),
            "abs_dev_median": float(np.median(dev)),
            "abs_dev_mean": float(np.mean(dev)),
        }
    return out


def fit_ridge_pair(z_tr, y_tr, z_val, y_val, z_id, z_ood):
    # Affine standardized ridge
    mu = z_tr.mean(axis=0, keepdims=True)
    sd = np.where(z_tr.std(axis=0, keepdims=True) > 1e-8, z_tr.std(axis=0, keepdims=True), 1.0)
    best_a, best_v, best_m = None, float("inf"), None
    for a in (1e-6, 1e-4, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0):
        reg = Ridge(alpha=a, fit_intercept=True, solver="cholesky").fit((z_tr - mu) / sd, y_tr)
        vr = rmse(y_val, reg.predict((z_val - mu) / sd))
        if vr < best_v:
            best_v, best_a, best_m = vr, a, reg
    aff_id = best_m.predict((z_id - mu) / sd).astype(np.float64)
    aff_ood = best_m.predict((z_ood - mu) / sd).astype(np.float64)

    # Zero-intercept strictly homogeneous ridge
    s0 = max(float(np.sqrt(np.mean(z_tr ** 2))), 1e-12)
    best_v2, best_w = float("inf"), None
    for a in (1e-6, 1e-4, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0):
        reg = Ridge(alpha=a, fit_intercept=False, solver="cholesky").fit(z_tr / s0, y_tr)
        vr = rmse(y_val, reg.predict(z_val / s0))
        if vr < best_v2:
            best_v2 = vr
            best_w = reg.coef_.astype(np.float64).reshape(-1) / s0
    nob_id = z_id @ best_w
    nob_ood = z_ood @ best_w
    return (aff_id, aff_ood), (nob_id, nob_ood)


def analyze_gine_sum_mlp(feats, y_tr, n_tr, y_val, y_id, n_id, y_ood, n_ood, params, is_qm40: bool) -> dict:
    W1, b1, w2, b2, ym, ys = params["W1_raw"], params["b1_raw"], params["w2"], params["b2"], params["y_mean"], params["y_scale"]
    z_tr = feats["train"]["z_raw"].astype(np.float64)
    z_val = feats["val"]["z_raw"].astype(np.float64)
    z_id = feats["id"]["z_raw"].astype(np.float64)
    z_ood = feats["ood"]["z_raw"].astype(np.float64)

    pre_tr = z_tr @ W1.T + b1[None, :]
    act_tr = pre_tr > 0.0
    pre_ood = z_ood @ W1.T + b1[None, :]
    act_ood = pre_ood > 0.0
    yp_ood_chk = ym + ys * ((np.maximum(pre_ood, 0.0) @ w2) + b2)
    max_err = float(np.max(np.abs(yp_ood_chk - feats["ood"]["y_pred"])))
    assert max_err < 1e-3, f"GINE analytic mismatch: {max_err}"

    # ReLU shutdown & bias dilution
    z_bar = z_tr.mean(axis=0)
    pre_bar = W1 @ z_bar + b1
    act_bar = pre_bar > 0.0
    yhat_bar = float(ym + ys * (np.dot(np.maximum(pre_bar, 0.0), w2) + b2))
    g_bar = ys * ((act_bar.astype(np.float64) * w2) @ W1)

    hbar_ood = z_ood / np.maximum(n_ood[:, None].astype(np.float64), 1.0)
    unit_slope_ood = (hbar_ood @ W1.T) * (ys * w2[None, :])
    turned_off = act_bar[None, :] & (~act_ood)
    turned_on = (~act_bar[None, :]) & act_ood
    drift_off = -np.sum(turned_off * unit_slope_ood, axis=1)
    drift_on = np.sum(turned_on * unit_slope_ood, axis=1)
    drift_tot = np.sum((act_ood.astype(np.float64) - act_bar[None, :].astype(np.float64)) * unit_slope_ood, axis=1)

    b_abs = np.abs(b1)[None, :]
    bias_share_tr = float(np.mean(b_abs / np.maximum(np.abs(z_tr @ W1.T) + b_abs, 1e-12)))
    bias_share_ood = float(np.mean(b_abs / np.maximum(np.abs(z_ood @ W1.T) + b_abs, 1e-12)))

    # Z1 Skeleton
    skel_ood = ys * (np.maximum(z_ood @ W1.T, 0.0) @ w2)
    n_ood64 = np.maximum(n_ood.astype(np.float64), 1.0)
    mask_l = (n_ood >= 30) if (is_qm40 and np.any(n_ood >= 30)) else np.ones(len(y_ood), dtype=bool)
    op, sp, tp = yp_ood_chk[mask_l] / n_ood64[mask_l], skel_ood[mask_l] / n_ood64[mask_l], y_ood[mask_l] / n_ood64[mask_l]
    gap_skel = float(np.mean(np.abs(op - sp)))
    gap_true = float(np.mean(np.abs(op - tp)))
    r_skel = float(stats.pearsonr(op, sp).statistic) if (np.std(op) > 1e-12 and np.std(sp) > 1e-12) else float("nan")

    # Z4a & Z5 Surgery
    tan_id = yhat_bar + (z_id - z_bar[None, :]) @ g_bar
    tan_ood = yhat_bar + (z_ood - z_bar[None, :]) @ g_bar
    (aff_id, aff_ood), (nob_id, nob_ood) = fit_ridge_pair(z_tr, y_tr, z_val, y_val, z_id, z_ood)

    r_tr = np.linalg.norm(z_tr, axis=1)
    r_lo, r_hi = float(np.percentile(r_tr, 95.0)), float(np.percentile(r_tr, 99.5))
    denom = max(r_hi - r_lo, 1e-12)
    g_rad_id = np.clip((np.linalg.norm(z_id, axis=1) - r_lo) / denom, 0.0, 1.0)
    g_rad_ood = np.clip((np.linalg.norm(z_ood, axis=1) - r_lo) / denom, 0.0, 1.0)

    n_max_tr = int(np.max(n_tr))
    g_size_id = (n_id > n_max_tr).astype(np.float64)
    g_size_ood = (n_ood > n_max_tr).astype(np.float64)

    yp_id_orig = feats["id"]["y_pred"]
    yp_ood_orig = yp_ood_chk
    o_id, o_ood = rmse(y_id, yp_id_orig), rmse(y_ood, yp_ood_orig)

    def pack(yi, yo):
        ir, or_ = rmse(y_id, yi), rmse(y_ood, yo)
        return {
            "id_rmse": ir,
            "id_ratio_vs_orig": float(ir / max(o_id, 1e-12)),
            "ood_rmse": or_,
            "ood_reduction_vs_orig": float(1.0 - or_ / max(o_ood, 1e-12)),
            "ood_slope": ols_slope(y_ood, yo),
        }

    heads = {
        "tan_centroid": (tan_id, tan_ood),
        "frozen_ridge_affine": (aff_id, aff_ood),
        "frozen_ridge_nobias": (nob_id, nob_ood),
    }
    surgery = {"orig": pack(yp_id_orig, yp_ood_orig), "ungated": {}, "rad_gated": {}, "size_gated": {}}
    for k, (hi, ho) in heads.items():
        surgery["ungated"][k] = pack(hi, ho)
        surgery["rad_gated"][k] = pack((1.0 - g_rad_id) * yp_id_orig + g_rad_id * hi, (1.0 - g_rad_ood) * yp_ood_orig + g_rad_ood * ho)
        surgery["size_gated"][k] = pack((1.0 - g_size_id) * yp_id_orig + g_size_id * hi, (1.0 - g_size_ood) * yp_ood_orig + g_size_ood * ho)

    return {
        "max_analytic_err": max_err,
        "mechanism": {
            "active_frac_train": float(np.mean(act_tr)),
            "active_frac_ood": float(np.mean(act_ood)),
            "frac_turned_off_ood": float(np.mean(turned_off)),
            "frac_turned_on_ood": float(np.mean(turned_on)),
            "drift_total_mean": float(np.mean(drift_tot)),
            "drift_from_off_mean": float(np.mean(drift_off)),
            "drift_from_on_mean": float(np.mean(drift_on)),
            "bias_share_train": bias_share_tr,
            "bias_share_ood": bias_share_ood,
        },
        "skeleton_large": {
            "orig_pa_mean": float(np.mean(op)),
            "skel_pa_mean": float(np.mean(sp)),
            "true_pa_mean": float(np.mean(tp)),
            "pearson_orig_vs_skel": r_skel,
            "gap_ratio_skel_over_true": float(gap_skel / max(gap_true, 1e-12)),
            "skel_ood_rmse": rmse(y_ood, skel_ood),
        },
        "surgery": surgery,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    print(f"EXP-V6-DIAG (PyG GINE) starting on {DEVICE}", flush=True)
    qm9_truth, qm40_truth = load_raw_truth_maps()
    tasks = TASKS[:1] if args.smoke else TASKS
    max_seeds = 1 if args.smoke else 5

    cache_mem = {}
    out = {
        "schema": "icml2027-v6-diag-gine",
        "generated_utc": utc(),
        "device": str(DEVICE),
        "gine_sum_mlp_mech_and_surgery": {},
        "gine_add_bn_instability": {},
        "gine_duplication": {},
    }
    dup_pairs = []

    for task, split in tasks:
        tk = f"{task}@{split}"
        is_qm40 = split == "qm40qp"
        fam = split_family_key(task, split)
        if fam not in cache_mem:
            cache_mem[fam] = torch.load(CACHE_DIR / f"{fam}.pt", weights_only=False)
        cache = cache_mem[fam]

        df = pd.read_csv(ROOT / "data" / "splits" / f"{tk}.csv", low_memory=False)
        if is_qm40:
            df = fill_x5_truth(df, task.removeprefix("qm9_"), qm9_truth, qm40_truth)

        y_tr = df[df["split"] == "train"]["y"].to_numpy(dtype=np.float64)
        y_val = df[df["split"] == "val"]["y"].to_numpy(dtype=np.float64)
        y_id = df[df["split"] == "id"]["y"].to_numpy(dtype=np.float64)
        y_ood = df[df["split"] == "ood"]["y"].to_numpy(dtype=np.float64)

        loaders = {}
        n_heavy = {}
        for part in ("train", "val", "id", "ood"):
            pd_part = cache["parts"][part]
            ds = CachedGraphDataset(pd_part, None)
            loaders[part] = DataLoader(ds, batch_size=512, shuffle=False, num_workers=0)
            ptr = pd_part["node_ptr"].numpy()
            n_heavy[part] = (ptr[1:] - ptr[:-1]).astype(int)

        print(f"\n=== GINE Task {tk} ===", flush=True)
        out["gine_duplication"][tk] = {}

        # 1. sum_mlp mechanism + skeleton + zero-retrain surgery
        sum_seeds = []
        for s in range(max_seeds):
            ckpt = GINE_RUN_ROOT / tk / "sum_mlp" / f"seed{s}" / "best.pt"
            if not ckpt.is_file():
                continue
            model, ym, ys = load_gine_ckpt(ckpt)
            feats = extract_gine_features(model, ym, ys, loaders)
            params = extract_gine_mlp_params(model, ym, ys)
            sum_seeds.append(
                analyze_gine_sum_mlp(
                    feats, y_tr, n_heavy["train"], y_val,
                    y_id, n_heavy["id"], y_ood, n_heavy["ood"], params, is_qm40,
                )
            )
        if sum_seeds:
            agg = aggregate_seed_dicts(sum_seeds)
            out["gine_sum_mlp_mech_and_surgery"][tk] = agg
            su = agg["surgery"]
            print(
                f"  [GINE Z4/Z5 {tk}] orig ID/OOD={su['orig']['id_rmse']['mean']:.4g}/{su['orig']['ood_rmse']['mean']:.4g} | "
                f"tan_ood={su['ungated']['tan_centroid']['ood_rmse']['mean']:.4g} | "
                f"ridge_ood={su['ungated']['frozen_ridge_affine']['ood_rmse']['mean']:.4g} | "
                f"rad_ridge ID/OOD={su['rad_gated']['frozen_ridge_affine']['id_rmse']['mean']:.4g}/{su['rad_gated']['frozen_ridge_affine']['ood_rmse']['mean']:.4g} | "
                f"off/on={agg['mechanism']['frac_turned_off_ood']['mean']*100:.1f}%/{agg['mechanism']['frac_turned_on_ood']['mean']*100:.1f}%",
                flush=True,
            )

        # 2. add_bn instability autopsy (per-seed detail!)
        add_per_seed = []
        for s in range(max_seeds):
            ckpt = GINE_RUN_ROOT / tk / "add_bn" / f"seed{s}" / "best.pt"
            if not ckpt.is_file():
                continue
            model, ym, ys = load_gine_ckpt(ckpt)
            feats = extract_gine_features(model, ym, ys, loaders, track_atom_norms=True)
            aff = extract_gine_affine_params(model, ym, ys)
            hv_tr_max = float(np.max(feats["train"]["hv_norm"]))
            phi_tr_max = float(np.max(feats["train"]["phi_norm"]))
            hv_ratio = feats["ood"]["hv_norm"] / max(hv_tr_max, 1e-12)
            phi_ratio = feats["ood"]["phi_norm"] / max(phi_tr_max, 1e-12)
            add_per_seed.append({
                "seed": s,
                "id_rmse": rmse(y_id, feats["id"]["y_pred"]),
                "ood_rmse": rmse(y_ood, feats["ood"]["y_pred"]),
                "ood_slope": ols_slope(y_ood, feats["ood"]["y_pred"]),
                "b_eff": float(aff["b_eff"]),
                "beta_l2": float(np.linalg.norm(aff["beta"])),
                "hv_norm_ood_over_trmax_p99": float(np.percentile(hv_ratio, 99)),
                "hv_norm_ood_over_trmax_max": float(np.max(hv_ratio)),
                "phi_norm_ood_over_trmax_p95": float(np.percentile(phi_ratio, 95)),
                "phi_norm_ood_over_trmax_p99": float(np.percentile(phi_ratio, 99)),
                "phi_norm_ood_over_trmax_max": float(np.max(phi_ratio)),
                "phi_frac_gt_trmax": float(np.mean(phi_ratio > 1.0)),
            })
        if add_per_seed:
            out["gine_add_bn_instability"][tk] = add_per_seed
            if is_qm40:
                for rec in add_per_seed:
                    print(
                        f"  [GINE add_bn {tk} s{rec['seed']}] ood={rec['ood_rmse']:.4g} (sl={rec['ood_slope']:.2f}) | "
                        f"phi_max/trmax={rec['phi_norm_ood_over_trmax_max']:.2f}x (p99={rec['phi_norm_ood_over_trmax_p99']:.2f}x, >1:{rec['phi_frac_gt_trmax']*100:.2f}%) | "
                        f"|beta|={rec['beta_l2']:.3g}, b_eff={rec['b_eff']:+.3g}",
                        flush=True,
                    )

        # 3. Duplication test across all 5 GINE readouts
        for rd in READOUTS:
            d_seeds, sls, rms = [], [], []
            for s in range(max_seeds):
                ckpt = GINE_RUN_ROOT / tk / rd / f"seed{s}" / "best.pt"
                if not ckpt.is_file():
                    continue
                model, ym, ys = load_gine_ckpt(ckpt)
                feats = extract_gine_features(model, ym, ys, {"val": loaders["val"], "ood": loaders["ood"]})
                d_seeds.append(eval_gine_duplication(model, ym, ys, feats["val"]["z_raw"]))
                sls.append(ols_slope(y_ood, feats["ood"]["y_pred"]))
                rms.append(rmse(y_ood, feats["ood"]["y_pred"]))
            if d_seeds:
                agg_d = aggregate_seed_dicts(d_seeds)
                out["gine_duplication"][tk][rd] = agg_d
                if is_qm40:
                    dup_pairs.append({
                        "task": tk,
                        "readout": rd,
                        "k3_abs_dev_med": agg_d["k3"]["abs_dev_median"]["mean"],
                        "k3_ratio_med": agg_d["k3"]["ratio_median"]["mean"],
                        "qm40_slope": float(np.mean(sls)),
                        "qm40_abs_slope_err": float(abs(1.0 - np.mean(sls))),
                        "qm40_ood_rmse": float(np.mean(rms)),
                    })

    if len(dup_pairs) >= 4:
        xs = np.asarray([p["k3_abs_dev_med"] for p in dup_pairs], dtype=np.float64)
        ys = np.asarray([p["qm40_abs_slope_err"] for p in dup_pairs], dtype=np.float64)
        sp_r = stats.spearmanr(xs, ys)
        out["z3_gine_qm40_summary"] = {
            "n_pairs": len(dup_pairs),
            "spearman_k3_dev_vs_slope_err": float(sp_r.statistic),
            "spearman_p_value": float(sp_r.pvalue),
            "pairs": dup_pairs,
        }
        print(
            f"\n[GINE Z3 QM40 Summary] Spearman(|f(3A)/(3f(A))-1|, |1-slope|) = "
            f"{sp_r.statistic:.4f} (p={sp_r.pvalue:.3e}, n={len(dup_pairs)})",
            flush=True,
        )

    out_p = ROOT / "results_table_inputs" / ("icml_v6_diag_gine_smoke.json" if args.smoke else "icml_v6_diag_gine.json")
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nDone in {time.time() - t0:.1f}s. Wrote {out_p} ({out_p.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
