#!/usr/bin/env python3
"""EXP-V6-W2-OLS: Direct Closed-Form Free-Intercept OLS/Ridge Verification of Proposition 3.3(iii).

Runs from the repository root on 1 GPU.
Contract: EXP-V6-W2-OLS (Claim C1, reviewer_requested / claim_critical, inScope=true) — ZERO encoder retraining!

Purpose (directly addresses Reviewer W2 / Proposition 3.3(iii)):
  1. On frozen encoder features Z_tr of saved 5-seed collapsing `sum_linear` checkpoints
     (runs_icml/ExpC2_norm/<tk>/sum_linear/seed<s>/chemprop/model_0/best.pt) across all 7 core tasks:
       (a) orig_gd        : saved Adam-trained free-bias linear checkpoint (b_eff/y_tr = 35%-90%).
       (b) ols_free_int   : exact closed-form unregularized OLS with FREE intercept
                            min_{beta, b} ||Z_tr beta + b 1 - y_tr||_2^2 via centered SVD lstsq
                            (rcond=1e-10), yielding exact physical b_eff = y_tr_mean - beta^T z_tr_mean.
       (c) ridge_free_int : closed-form centered affine ridge with UNPENALIZED free intercept
                            (alpha chosen strictly on val RMSE from {1e-6..1e3}), yielding exact
                            physical b_eff = y_tr_mean - beta^T z_tr_mean.
       (d) ridge_zero_int : closed-form strictly homogeneous ridge (b_eff === 0, val-selected alpha).
  2. On frozen encoder features Z_tr of saved 5-seed `cp_sumlinbn` checkpoints across all 7 core tasks:
       Compares trained eval-mode BN intercept b_eff^BN directly against closed-form ols_free_int
       and ridge_free_int on the SAME frozen encoder features, quantifying the batch-vs-running-
       statistics gap discussed in Proposition 3.3(iii).

Usage:
  Local math self-test (no checkpoints/GPU needed):
    python scripts/run_w2_ols_verify.py --self-test
  Smoke check (qm9_alpha@sizeood seed0 only):
    CUDA_VISIBLE_DEVICES=0 python scripts/run_w2_ols_verify.py --smoke
  Full run (all 7 tasks x 5 seeds, ~5-10 min on 1x RTX 4090):
    CUDA_VISIBLE_DEVICES=0 python scripts/run_w2_ols_verify.py

Outputs:
  results_table_inputs/w2_ols_verify_v6.json  (or w2_ols_verify_v6_smoke.json for --smoke)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def rmse_np(y: np.ndarray, yp: np.ndarray) -> float:
    return float(np.sqrt(np.mean((yp - y) ** 2)))


def ols_slope_np(y: np.ndarray, yp: np.ndarray) -> float:
    yc = y - y.mean()
    d = float(np.dot(yc, yc))
    return float(np.dot(yc, yp - yp.mean()) / d) if d > 0 else float("nan")


def aggregate_seed_dicts_local(dicts: list[dict]) -> dict:
    """Recursively aggregate a list of per-seed metric dicts into mean/std/min/max/values."""
    out = {}
    keys = dicts[0].keys()
    for k in keys:
        vals = [d[k] for d in dicts]
        if isinstance(vals[0], dict):
            out[k] = aggregate_seed_dicts_local(vals)
        elif isinstance(vals[0], (int, float, np.floating, np.integer)):
            arr = np.asarray(vals, dtype=np.float64)
            out[k] = {
                "mean": float(np.mean(arr)),
                "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
                "min": float(np.min(arr)),
                "max": float(np.max(arr)),
                "values": [float(x) for x in arr],
            }
        else:
            out[k] = vals[0]
    return out


def eval_linear_head(
    beta: np.ndarray,
    b_eff: float,
    z_tr: np.ndarray,
    y_tr: np.ndarray,
    n_tr: np.ndarray,
    z_id: np.ndarray,
    y_id: np.ndarray,
    z_ood: np.ndarray,
    y_ood: np.ndarray,
    n_ood: np.ndarray,
    orig_ood_rmse: float,
) -> dict:
    """Evaluate any affine predictor f(z) = beta^T z + b_eff in original physical units."""
    lin_tr = z_tr @ beta
    lin_id = z_id @ beta
    lin_ood = z_ood @ beta
    yp_tr = lin_tr + b_eff
    yp_id = lin_id + b_eff
    yp_ood = lin_ood + b_eff

    y_tr_mean = float(np.mean(y_tr))
    n_tr64 = np.maximum(n_tr.astype(np.float64), 1.0)
    n_ood64 = np.maximum(n_ood.astype(np.float64), 1.0)
    ood_r = rmse_np(y_ood, yp_ood)

    return {
        "b_eff": float(b_eff),
        "b_eff_over_ytr_mean": float(b_eff / max(abs(y_tr_mean), 1e-12)),
        "abs_b_eff_over_ytr_mean": float(abs(b_eff) / max(abs(y_tr_mean), 1e-12)),
        "intercept_share_train": float(np.mean(abs(b_eff) / np.maximum(np.abs(lin_tr) + abs(b_eff), 1e-12))),
        "beta_l2": float(np.linalg.norm(beta)),
        "slope_ratio_tr": float(np.mean(lin_tr / n_tr64) / max(abs(float(np.mean(y_tr / n_tr64))), 1e-12)),
        "slope_ratio_ood": float(np.mean(lin_ood / n_ood64) / max(abs(float(np.mean(y_ood / n_ood64))), 1e-12)),
        "train_rmse": rmse_np(y_tr, yp_tr),
        "id_rmse": rmse_np(y_id, yp_id),
        "ood_rmse": ood_r,
        "ood_slope": ols_slope_np(y_ood, yp_ood),
        "ood_reduction_vs_orig": float(1.0 - ood_r / max(orig_ood_rmse, 1e-12)),
    }


def fit_affine_ols_exact(z_tr: np.ndarray, y_tr: np.ndarray, rcond: float = 1e-10) -> tuple[np.ndarray, float, dict]:
    """Exact unregularized closed-form OLS with free intercept via centered float64 SVD.

    Solving min_{beta, b} ||Z beta + b 1 - y||_2^2 is equivalent to:
      beta = argmin_beta ||(Z - z_bar) beta - (y - y_bar)||_2^2  (min-norm pseudoinverse)
      b_eff = y_bar - beta^T z_bar.
    Also reports residual difference vs joint augmented lstsq([Z, 1], y) to verify exact equivalence.
    """
    z64 = z_tr.astype(np.float64)
    y64 = y_tr.astype(np.float64)
    z_bar = z64.mean(axis=0)
    y_bar = float(y64.mean())
    zc = z64 - z_bar[None, :]
    yc = y64 - y_bar

    beta, _, rank, s = np.linalg.lstsq(zc, yc, rcond=rcond)
    b_eff = float(y_bar - np.dot(beta, z_bar))

    # Cross-check against uncentered augmented design [Z, 1] on same rcond
    A = np.concatenate([z64, np.ones((len(z64), 1), dtype=np.float64)], axis=1)
    theta_aug, _, _, _ = np.linalg.lstsq(A, y64, rcond=rcond)
    pred_centered = z64 @ beta + b_eff
    pred_aug = A @ theta_aug
    max_pred_diff = float(np.max(np.abs(pred_centered - pred_aug)))

    diag = {
        "rcond": float(rcond),
        "num_rank": float(rank),
        "smax": float(s[0]) if len(s) else 0.0,
        "max_centered_vs_aug_pred_diff": max_pred_diff,
    }
    return beta.astype(np.float64), b_eff, diag


def fit_affine_ridge_physical(
    z_tr: np.ndarray,
    y_tr: np.ndarray,
    z_val: np.ndarray,
    y_val: np.ndarray,
    alphas: tuple[float, ...] = (1e-8, 1e-6, 1e-4, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0),
) -> tuple[np.ndarray, float, dict]:
    """Closed-form standardized affine ridge with UNPENALIZED free intercept; alpha selected on val.

    Folded back to exact physical coordinates:
      y = w^T ((z - mu) / sd) + b0  ==>  beta = w / sd,  b_eff = b0 - beta^T mu.
    Note: because x_tr is mean-centered, b0 == mean(y_tr) identically for every alpha,
    so b_eff == mean(y_tr) - beta^T mu exactly (the normal-equation intercept!).
    """
    from sklearn.linear_model import Ridge

    z_tr64 = z_tr.astype(np.float64)
    z_val64 = z_val.astype(np.float64)
    y_tr64 = y_tr.astype(np.float64)
    y_val64 = y_val.astype(np.float64)

    mu = z_tr64.mean(axis=0)
    sd = z_tr64.std(axis=0)
    sd_safe = np.where(sd > 1e-8, sd, 1.0)
    x_tr = (z_tr64 - mu[None, :]) / sd_safe[None, :]
    x_val = (z_val64 - mu[None, :]) / sd_safe[None, :]

    best_alpha, best_val, best_beta, best_beff = None, float("inf"), None, None
    for alpha in alphas:
        reg = Ridge(alpha=alpha, fit_intercept=True, solver="cholesky")
        reg.fit(x_tr, y_tr64)
        w = reg.coef_.astype(np.float64).reshape(-1)
        b0 = float(reg.intercept_)
        beta = w / sd_safe
        b_eff = float(b0 - np.dot(beta, mu))
        vr = rmse_np(y_val64, z_val64 @ beta + b_eff)
        if vr < best_val:
            best_val = vr
            best_alpha = float(alpha)
            best_beta = beta
            best_beff = b_eff

    return best_beta, best_beff, {"best_alpha": best_alpha, "val_rmse": best_val}


def fit_zero_intercept_ridge_physical(
    z_tr: np.ndarray,
    y_tr: np.ndarray,
    z_val: np.ndarray,
    y_val: np.ndarray,
    alphas: tuple[float, ...] = (1e-8, 1e-6, 1e-4, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0),
) -> tuple[np.ndarray, float, dict]:
    """Closed-form strictly homogeneous ridge y = beta^T z (b_eff === 0); alpha selected on val."""
    from sklearn.linear_model import Ridge

    z_tr64 = z_tr.astype(np.float64)
    z_val64 = z_val.astype(np.float64)
    y_tr64 = y_tr.astype(np.float64)
    y_val64 = y_val.astype(np.float64)

    s0 = float(np.sqrt(np.mean(z_tr64 ** 2)))
    s0 = s0 if s0 > 1e-12 else 1.0
    x_tr = z_tr64 / s0
    x_val = z_val64 / s0

    best_alpha, best_val, best_beta = None, float("inf"), None
    for alpha in alphas:
        reg = Ridge(alpha=alpha, fit_intercept=False, solver="cholesky")
        reg.fit(x_tr, y_tr64)
        beta = reg.coef_.astype(np.float64).reshape(-1) / s0
        vr = rmse_np(y_val64, z_val64 @ beta)
        if vr < best_val:
            best_val = vr
            best_alpha = float(alpha)
            best_beta = beta

    return best_beta, 0.0, {"best_alpha": best_alpha, "val_rmse": best_val}


def run_self_test() -> None:
    """Verify exact closed-form folding and collinearity math on synthetic narrow-size data."""
    rng = np.random.default_rng(2027)
    d = 20
    # Narrow-size training (83% n=9, 17% n=8) with collinear constant vector
    n_tr = rng.choice([8, 9], size=400, p=[0.17, 0.83]).astype(np.float64)
    n_val = rng.choice([8, 9], size=100, p=[0.17, 0.83]).astype(np.float64)
    n_ood = rng.integers(12, 37, size=300).astype(np.float64)

    base_h = np.abs(rng.normal(1.0, 0.15, size=(1, d)))
    h_tr = base_h + rng.normal(0.0, 0.10, size=(len(n_tr), d))
    h_val = base_h + rng.normal(0.0, 0.10, size=(len(n_val), d))
    h_ood = base_h + rng.normal(0.0, 0.10, size=(len(n_ood), d))

    z_tr = n_tr[:, None] * h_tr
    z_val = n_val[:, None] * h_val
    z_ood = n_ood[:, None] * h_ood

    w_true = rng.uniform(0.2, 0.8, size=d)
    y_tr = z_tr @ w_true + rng.normal(0.0, 0.05, size=len(n_tr))
    y_val = z_val @ w_true + rng.normal(0.0, 0.05, size=len(n_val))
    y_ood = z_ood @ w_true + rng.normal(0.0, 0.05, size=len(n_ood))

    # Simulate a stalled GD sum_linear solution with 80% inherited intercept
    beta_gd = 0.2 * w_true
    b_gd = float(np.mean(y_tr - z_tr @ beta_gd))
    orig_ood = rmse_np(y_ood, z_ood @ beta_gd + b_gd)

    beta_ols, b_ols, diag_ols = fit_affine_ols_exact(z_tr, y_tr)
    m_ols = eval_linear_head(beta_ols, b_ols, z_tr, y_tr, n_tr, z_val, y_val, z_ood, y_ood, n_ood, orig_ood)
    assert diag_ols["max_centered_vs_aug_pred_diff"] < 1e-8, diag_ols
    assert m_ols["abs_b_eff_over_ytr_mean"] < 0.02, m_ols
    assert m_ols["ood_reduction_vs_orig"] > 0.99, m_ols

    try:
        beta_rg, b_rg, diag_rg = fit_affine_ridge_physical(z_tr, y_tr, z_val, y_val)
        m_rg = eval_linear_head(beta_rg, b_rg, z_tr, y_tr, n_tr, z_val, y_val, z_ood, y_ood, n_ood, orig_ood)
        assert m_rg["abs_b_eff_over_ytr_mean"] < 0.02, m_rg
        assert m_rg["ood_reduction_vs_orig"] > 0.99, m_rg
        beta_z0, b_z0, _ = fit_zero_intercept_ridge_physical(z_tr, y_tr, z_val, y_val)
        assert b_z0 == 0.0
        m_z0 = eval_linear_head(beta_z0, b_z0, z_tr, y_tr, n_tr, z_val, y_val, z_ood, y_ood, n_ood, orig_ood)
        assert m_z0["ood_reduction_vs_orig"] > 0.99, m_z0
        print(
            f"SELF-TEST PASS: orig_ood={orig_ood:.3f}, "
            f"ols_ood={m_ols['ood_rmse']:.4f} (|b|/ytr={m_ols['abs_b_eff_over_ytr_mean']*100:.2f}%), "
            f"ridge_ood={m_rg['ood_rmse']:.4f} (|b|/ytr={m_rg['abs_b_eff_over_ytr_mean']*100:.2f}%), "
            f"zero_int_ood={m_z0['ood_rmse']:.4f}"
        )
    except ImportError:
        print(
            f"SELF-TEST PASS (OLS only; sklearn not installed in local env): "
            f"orig_ood={orig_ood:.3f}, ols_ood={m_ols['ood_rmse']:.4f} "
            f"(|b|/ytr={m_ols['abs_b_eff_over_ytr_mean']*100:.2f}%)"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true", help="Run synthetic unit check locally (no GPU/checkpoints)")
    ap.add_argument("--smoke", action="store_true", help="Run 1 task (qm9_alpha@sizeood) x 1 seed smoke check")
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    ROOT = args.root
    sys.path.insert(0, str(ROOT / "scripts"))
    import pandas as pd
    import torch
    import chemprop_plug  # noqa: F401
    import expc2_plug  # noqa: F401
    from expc2_plug import SumLayerNormAggregation  # noqa: F401

    if hasattr(torch.serialization, "add_safe_globals"):
        torch.serialization.add_safe_globals([SumLayerNormAggregation])

    from chemprop.models import MPNN
    from run_icml_v6_diagnostics import CORE_TASKS, extract_affine_params_any, extract_features_general
    from run_theory_bridge_exp3 import DEVICE, build_dataloaders_for_split, fill_x5_truth, load_raw_truth_maps

    t0 = time.time()
    print(f"EXP-V6-W2-OLS starting on {DEVICE} (smoke={args.smoke})", flush=True)
    qm9_truth, qm40_truth = load_raw_truth_maps()

    tasks = CORE_TASKS[:1] if args.smoke else CORE_TASKS
    max_seeds = 1 if args.smoke else 5
    loader_cache: dict[str, tuple[dict, dict]] = {}

    out = {
        "schema": "icml2027-v6-w2-ols-verify",
        "contract_id": "EXP-V6-W2-OLS",
        "generated_utc": utc(),
        "device": str(DEVICE),
        "smoke": bool(args.smoke),
        "tasks": {},
    }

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
        n_ood = meta["ood"]["n_heavy"]

        print(f"\n=== Task {tk} (block={block}) ===", flush=True)
        out["tasks"][tk] = {}

        variants = [
            ("sum_linear", lambda s: ROOT / "runs_icml" / "ExpC2_norm" / tk / "sum_linear" / f"seed{s}" / "chemprop" / "model_0" / "best.pt"),
            ("cp_sumlinbn", lambda s: ROOT / "runs_icml" / block / tk / "cp_sumlinbn" / f"seed{s}" / "chemprop" / "model_0" / "best.pt"),
        ]

        for vname, ckpt_fn in variants:
            seed_rows = []
            for s in range(max_seeds):
                ckpt = ckpt_fn(s)
                if not ckpt.is_file():
                    raise FileNotFoundError(f"Missing checkpoint: {ckpt}")
                model = MPNN.load_from_file(ckpt)
                feats = extract_features_general(model, loaders)
                aff = extract_affine_params_any(model)

                z_tr = feats["train"]["z_raw"].astype(np.float64)
                z_val = feats["val"]["z_raw"].astype(np.float64)
                z_id = feats["id"]["z_raw"].astype(np.float64)
                z_ood = feats["ood"]["z_raw"].astype(np.float64)

                # Analytic forward match check
                yp_ood_chk = z_ood @ aff["beta"] + aff["b_eff"]
                max_err = float(np.max(np.abs(yp_ood_chk - feats["ood"]["y_pred"])))
                assert max_err < 1e-3, f"Affine mismatch for {tk} {vname} seed{s}: {max_err}"

                orig_ood_r = rmse_np(y_ood, yp_ood_chk)
                m_orig = eval_linear_head(
                    aff["beta"], aff["b_eff"], z_tr, y_tr, n_tr, z_id, y_id, z_ood, y_ood, n_ood, orig_ood_r
                )
                m_orig["max_analytic_err"] = max_err

                beta_ols, b_ols, diag_ols = fit_affine_ols_exact(z_tr, y_tr, rcond=1e-10)
                m_ols = eval_linear_head(
                    beta_ols, b_ols, z_tr, y_tr, n_tr, z_id, y_id, z_ood, y_ood, n_ood, orig_ood_r
                )
                m_ols.update(diag_ols)

                beta_rg, b_rg, diag_rg = fit_affine_ridge_physical(z_tr, y_tr, z_val, y_val)
                m_rg = eval_linear_head(
                    beta_rg, b_rg, z_tr, y_tr, n_tr, z_id, y_id, z_ood, y_ood, n_ood, orig_ood_r
                )
                m_rg.update(diag_rg)

                beta_z0, b_z0, diag_z0 = fit_zero_intercept_ridge_physical(z_tr, y_tr, z_val, y_val)
                m_z0 = eval_linear_head(
                    beta_z0, b_z0, z_tr, y_tr, n_tr, z_id, y_id, z_ood, y_ood, n_ood, orig_ood_r
                )
                m_z0.update(diag_z0)

                seed_rows.append({
                    "orig_gd": m_orig,
                    "ols_free_int": m_ols,
                    "ridge_free_int": m_rg,
                    "ridge_zero_int": m_z0,
                    "delta_beff_orig_minus_ridge_over_ytr": float(
                        abs(aff["b_eff"] - b_rg) / max(abs(float(np.mean(y_tr))), 1e-12)
                    ),
                })

            agg = aggregate_seed_dicts_local(seed_rows)
            out["tasks"][tk][vname] = agg
            og = agg["orig_gd"]
            ol = agg["ols_free_int"]
            rg = agg["ridge_free_int"]
            z0 = agg["ridge_zero_int"]
            print(
                f"  [{vname:11s}] orig: |b|/ytr={og['abs_b_eff_over_ytr_mean']['mean']*100:5.2f}% OOD={og['ood_rmse']['mean']:.4g} | "
                f"OLS(free b): |b|/ytr={ol['abs_b_eff_over_ytr_mean']['mean']*100:5.2f}% OOD={ol['ood_rmse']['mean']:.4g} | "
                f"Ridge(free b): |b|/ytr={rg['abs_b_eff_over_ytr_mean']['mean']*100:5.2f}% OOD={rg['ood_rmse']['mean']:.4g} "
                f"({rg['ood_reduction_vs_orig']['mean']*100:+.1f}%) | "
                f"Ridge(b=0): OOD={z0['ood_rmse']['mean']:.4g}",
                flush=True,
            )

    out_name = "w2_ols_verify_v6_smoke.json" if args.smoke else "w2_ols_verify_v6.json"
    out_p = ROOT / "results_table_inputs" / out_name
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nDone in {time.time() - t0:.1f}s. Wrote {out_p} ({out_p.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
