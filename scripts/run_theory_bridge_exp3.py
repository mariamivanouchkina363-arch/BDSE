#!/usr/bin/env python3
"""Exp 3: Existing-checkpoint Theory-Experiment Bridge (zero encoder retraining).

Runs from the repository root on GPU.
Performs three tests strictly on saved checkpoints:
  3a. Bidirectional frozen-encoder head swap:
      - Freeze sum-MLP (cp_sum) encoder -> fit closed-form affine (ridge) head on train (alpha chosen on val).
      - Freeze sum-BN-linear (cp_sumlinbn) encoder -> train 1-hidden-layer 300-unit ReLU MLP head
        (matching Chemprop RegressionFFN) on frozen z_G (and on frozen BN(z_G)), val-loss early stopping.
  3b. Cross-seed OOD slope variance on QM40 (cp_sum vs cp_sumlinbn vs cp_addbn across 5 seeds).
  3c. Affine span coverage & residual amplification on QM40 / sizeood:
      - Numerical rank of augmented training pooled matrix [Z_train, 1].
      - Off-span relative residual ||(I - P_U) z_tilde|| / ||z_tilde|| on OOD molecules.
      - Spearman correlation between min-l2 affine amplification norm ||lambda_min||_2
        (and pooled norm ratio ||z||_2 / max_tr ||z||_2) and per-molecule |y_hat - y|,
        both raw and partial controlling for heavy-atom count n.

Outputs: results_table_inputs/theory_bridge_exp3_v4.json
"""
from __future__ import annotations

import csv
import json
import math
import re
import sys
import tarfile
import time
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy import stats
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import chemprop_plug  # noqa: F401,E402  (registers AtomwiseSumAggregation)
import qm40_targets  # noqa: E402
from chemprop import data as cp_data  # noqa: E402
from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer  # noqa: E402
from chemprop.models import MPNN  # noqa: E402
from rdkit import Chem, RDLogger  # noqa: E402

RDLogger.DisableLog("rdApp.*")

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
GDB_COL = {"alpha": 6, "homo": 7, "gap": 9, "zpve": 11, "cv": 16}


def load_raw_truth_maps():
    qm9_truth = {}
    with tarfile.open(ROOT / "data" / "raw" / "boom_qm9" / "qm9" / "dsgdb9nsd.xyz.tar.bz2", "r|bz2") as tar:
        for member in tar:
            m = re.fullmatch(r"(?:\./)?dsgdb9nsd_([0-9]{6})\.xyz", member.name)
            if not (member.isfile() and m):
                continue
            gid = int(m.group(1))
            with tar.extractfile(member) as f:
                _ = f.readline()
                cols = f.readline().split()
                qm9_truth[gid] = {t: float(Decimal(cols[GDB_COL[t]].decode("ascii"))) for t in GDB_COL}
    qm40_truth = {}
    with (ROOT / "data" / "qm40" / "raw" / "QM40_main.csv").open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f, strict=True)
        header = next(reader)
        id_col = header.index("Zinc_id")
        idx = {k: header.index(k) for k in qm40_targets.NATIVE_TARGETS}
        for row in reader:
            zid = row[id_col].strip()
            vals = qm40_targets.normalized_targets({k: row[i] for k, i in idx.items()})
            qm40_truth[zid] = {k.removeprefix("qm9_"): float(v) for k, v in vals.items()}
    return qm9_truth, qm40_truth


def fill_x5_truth(df: pd.DataFrame, prop: str, qm9_truth: dict, qm40_truth: dict) -> pd.DataFrame:
    df = df.copy()
    ys = df["y"].to_numpy(dtype=np.float64, copy=True)
    if not np.isfinite(ys).all():
        for i in range(len(df)):
            if not math.isfinite(ys[i]):
                ds = str(df["source_dataset"].iat[i])
                sid = str(df["source_id"].iat[i]).strip()
                ys[i] = qm9_truth[int(float(sid))][prop] if ds == "qm9" else qm40_truth[sid][prop]
    assert np.isfinite(ys).all(), f"Non-finite truth remaining for {prop}"
    df["y"] = ys
    return df


def rmse(y: np.ndarray, yp: np.ndarray) -> float:
    return float(np.sqrt(np.mean((yp - y) ** 2)))


def ols_slope(y: np.ndarray, yp: np.ndarray) -> float:
    yc = y - y.mean()
    d = float(np.dot(yc, yc))
    return float(np.dot(yc, yp - yp.mean()) / d) if d > 0 else float("nan")


def partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """Rank-based partial Spearman correlation between x and y controlling for z."""
    rx = stats.rankdata(x)
    ry = stats.rankdata(y)
    rz = stats.rankdata(z)
    # Regress out rz linearly from rx and ry
    rz_c = rz - rz.mean()
    denom = float(np.dot(rz_c, rz_c))
    if denom <= 0:
        return float(stats.spearmanr(x, y).statistic)
    ex = rx - (np.dot(rx - rx.mean(), rz_c) / denom) * rz_c
    ey = ry - (np.dot(ry - ry.mean(), rz_c) / denom) * rz_c
    return float(stats.pearsonr(ex, ey).statistic)


def mean_std_dict(vals: list[float]) -> dict:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "min": float(arr.min()),
        "max": float(arr.max()),
        "values": [float(v) for v in arr],
    }


def build_dataloaders_for_split(split_csv: Path, batch_size: int = 1024):
    """Featurize SMILES once per split family and return per-part loaders + metadata."""
    t0 = time.time()
    df = pd.read_csv(split_csv, low_memory=False)
    df["source_row"] = np.arange(len(df), dtype=int)
    featurizer = SimpleMoleculeMolGraphFeaturizer()
    loaders = {}
    meta = {}
    for sp in ("train", "val", "id", "ood"):
        sub = df[df["split"] == sp].reset_index(drop=True)
        smiles = sub["smiles"].tolist()
        dps = [cp_data.MoleculeDatapoint.from_smi(s) for s in smiles]
        ds = cp_data.MoleculeDataset(dps, featurizer=featurizer)
        # Pre-cache molgraphs in memory so subsequent checkpoints are blazing fast
        ds.cache = True
        loader = cp_data.build_dataloader(ds, batch_size=batch_size, num_workers=0, shuffle=False)
        n_heavy = (
            sub["n_heavy"].to_numpy(dtype=int)
            if "n_heavy" in sub.columns
            else np.asarray([Chem.MolFromSmiles(s).GetNumHeavyAtoms() for s in smiles], dtype=int)
        )
        loaders[sp] = loader
        meta[sp] = {
            "source_row": sub["source_row"].to_numpy(dtype=int),
            "n_heavy": n_heavy,
            "n": len(sub),
        }
    print(f"  Featurized {split_csv.name} ({len(df)} mols) in {time.time() - t0:.1f}s", flush=True)
    return loaders, meta


@torch.no_grad()
def extract_features_and_preds(model: MPNN, loaders: dict):
    """Extract pre-BN pooled z_G, post-BN BN(z_G), and exact model predictions."""
    model.eval().to(DEVICE)
    out = {}
    for sp, loader in loaders.items():
        zs_raw, zs_bn, preds = [], [], []
        for batch in loader:
            bmg = batch.bmg
            bmg.to(DEVICE)
            hv = model.message_passing(bmg)
            z_raw = model.agg(hv, bmg.batch)
            z_bn = model.bn(z_raw)
            yhat = model.predictor(z_bn).squeeze(-1)
            zs_raw.append(z_raw.cpu().numpy().astype(np.float32))
            zs_bn.append(z_bn.cpu().numpy().astype(np.float32))
            preds.append(yhat.cpu().numpy().astype(np.float64))
        out[sp] = {
            "z_raw": np.concatenate(zs_raw, axis=0),
            "z_bn": np.concatenate(zs_bn, axis=0),
            "y_pred": np.concatenate(preds, axis=0),
        }
    return out


def fit_closed_form_affine(z_tr, y_tr, z_val, y_val, z_id, y_id, z_ood, y_ood):
    """Fit frozen-BN standardized closed-form ridge linear head (alpha chosen strictly on val)."""
    mu = z_tr.mean(axis=0, keepdims=True)
    sd = z_tr.std(axis=0, keepdims=True)
    sd = np.where(sd > 1e-8, sd, 1.0)
    x_tr = (z_tr - mu) / sd
    x_val = (z_val - mu) / sd
    x_id = (z_id - mu) / sd
    x_ood = (z_ood - mu) / sd

    best_alpha, best_val, best_model = None, float("inf"), None
    for alpha in (1e-6, 1e-4, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0):
        reg = Ridge(alpha=alpha, fit_intercept=True, solver="cholesky")
        reg.fit(x_tr, y_tr)
        vr = rmse(y_val, reg.predict(x_val))
        if vr < best_val:
            best_val = vr
            best_alpha = alpha
            best_model = reg

    yp_id = best_model.predict(x_id)
    yp_ood = best_model.predict(x_ood)
    return {
        "best_alpha": float(best_alpha),
        "val_rmse": float(best_val),
        "id_rmse": rmse(y_id, yp_id),
        "ood_rmse": rmse(y_ood, yp_ood),
        "ood_slope": ols_slope(y_ood, yp_ood),
    }


def fit_frozen_mlp_head(z_tr, y_tr, z_val, y_val, z_id, y_id, z_ood, y_ood, seed: int = 0):
    """Train a 1-hidden-layer 300-unit ReLU MLP head (matching Chemprop RegressionFFN) on frozen z."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    y_mu = float(y_tr.mean())
    y_sd = float(y_tr.std()) if float(y_tr.std()) > 1e-12 else 1.0

    X_tr_t = torch.from_numpy(z_tr.astype(np.float32)).to(DEVICE)
    Y_tr_t = torch.from_numpy(((y_tr - y_mu) / y_sd).astype(np.float32)).to(DEVICE)
    X_val_t = torch.from_numpy(z_val.astype(np.float32)).to(DEVICE)
    Y_val_t = torch.from_numpy(((y_val - y_mu) / y_sd).astype(np.float32)).to(DEVICE)

    d = z_tr.shape[1]
    mlp = nn.Sequential(nn.Linear(d, 300), nn.ReLU(), nn.Linear(300, 1)).to(DEVICE)
    opt = torch.optim.Adam(mlp.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    n = len(z_tr)
    bs = 256
    best_val = float("inf")
    best_state = None
    max_epochs = 80
    patience = 15
    bad = 0

    for _ in range(max_epochs):
        mlp.train()
        perm = torch.randperm(n, device=DEVICE)
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            opt.zero_grad(set_to_none=True)
            pred = mlp(X_tr_t[idx]).squeeze(-1)
            loss = loss_fn(pred, Y_tr_t[idx])
            loss.backward()
            opt.step()
        mlp.eval()
        with torch.no_grad():
            vpred = mlp(X_val_t).squeeze(-1)
            vloss = float(loss_fn(vpred, Y_val_t).item())
        if vloss < best_val - 1e-7:
            best_val = vloss
            best_state = {k: v.detach().cpu().clone() for k, v in mlp.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    mlp.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    mlp.eval()
    with torch.no_grad():
        yp_id = (mlp(torch.from_numpy(z_id.astype(np.float32)).to(DEVICE)).squeeze(-1).cpu().numpy() * y_sd) + y_mu
        # Batch OOD inference for large QM40
        ood_chunks = []
        for i in range(0, len(z_ood), 8192):
            c = torch.from_numpy(z_ood[i : i + 8192].astype(np.float32)).to(DEVICE)
            ood_chunks.append(mlp(c).squeeze(-1).cpu().numpy())
        yp_ood = (np.concatenate(ood_chunks, axis=0) * y_sd) + y_mu

    return {
        "val_rmse": float(np.sqrt(best_val) * y_sd),
        "id_rmse": rmse(y_id, yp_id),
        "ood_rmse": rmse(y_ood, yp_ood),
        "ood_slope": ols_slope(y_ood, yp_ood),
    }


def compute_span_and_amplification(z_tr: np.ndarray, z_ood: np.ndarray, abs_err: np.ndarray, n_heavy_ood: np.ndarray):
    """Proposition 3.4 empirical check: numerical rank, off-span residual, and amplification correlation."""
    # Augmented pooled matrices [z, 1] in float64
    Ztr = np.hstack([z_tr.astype(np.float64), np.ones((len(z_tr), 1), dtype=np.float64)])
    Zood = np.hstack([z_ood.astype(np.float64), np.ones((len(z_ood), 1), dtype=np.float64)])

    # Economy Gram/SVD via Ztr^T Ztr (301 x 301) is exact & instant even for N=113,802!
    # Wait: use thin SVD directly on Ztr (113802 x 301 takes ~0.4s in LAPACK!) for numerical stability
    _, S, Vt = np.linalg.svd(Ztr, full_matrices=False)
    smax = float(S[0])
    out = {
        "dim": int(Ztr.shape[1]),
        "n_train": int(len(Ztr)),
        "n_ood": int(len(Zood)),
        "sigma_max": smax,
        "sigma_min": float(S[-1]),
    }

    zood_norm = np.linalg.norm(Zood, axis=1)
    for tag, rel_tol in [("tol1e-6", 1e-6), ("tol1e-4", 1e-4), ("tol1e-3", 1e-3)]:
        r = int(np.sum(S > rel_tol * smax))
        Vr = Vt[:r]  # (r, 301)
        Sr = S[:r]
        proj_coeffs = Zood @ Vr.T  # (N_ood, r)
        proj_norm_sq = np.sum(proj_coeffs ** 2, axis=1)
        orth_sq = np.maximum(0.0, zood_norm ** 2 - proj_norm_sq)
        rel_orth = np.sqrt(orth_sq) / np.maximum(zood_norm, 1e-12)

        # Minimum-l2 affine coefficient norm ||lambda_min||_2 = ||S_r^{-1} V_r^T z_ood||_2
        lam_l2 = np.linalg.norm(proj_coeffs / Sr[None, :], axis=1)
        rho_raw = float(stats.spearmanr(lam_l2, abs_err).statistic)
        rho_partial_n = partial_spearman(lam_l2, abs_err, n_heavy_ood)
        out[tag] = {
            "num_rank": r,
            "frac_in_span_1e-4": float(np.mean(rel_orth < 1e-4)),
            "frac_in_span_1e-2": float(np.mean(rel_orth < 1e-2)),
            "frac_in_span_5e-2": float(np.mean(rel_orth < 5e-2)),
            "rel_orth_median": float(np.median(rel_orth)),
            "rel_orth_p95": float(np.percentile(rel_orth, 95)),
            "rel_orth_max": float(np.max(rel_orth)),
            "lam_l2_median": float(np.median(lam_l2)),
            "lam_l2_p95": float(np.percentile(lam_l2, 95)),
            "spearman_lam_l2_vs_abserr": rho_raw,
            "partial_spearman_lam_l2_vs_abserr_given_n": rho_partial_n,
        }

    # Also simple radial extrapolation scale ||z_ood||_2 / max_train ||z_tr||_2
    tr_max_norm = float(np.linalg.norm(z_tr.astype(np.float64), axis=1).max())
    ood_ratio = np.linalg.norm(z_ood.astype(np.float64), axis=1) / max(tr_max_norm, 1e-12)
    out["radial_scale"] = {
        "frac_outside_train_ball": float(np.mean(ood_ratio > 1.0)),
        "median_ratio": float(np.median(ood_ratio)),
        "p95_ratio": float(np.percentile(ood_ratio, 95)),
        "spearman_radial_vs_abserr": float(stats.spearmanr(ood_ratio, abs_err).statistic),
        "partial_spearman_radial_vs_abserr_given_n": partial_spearman(ood_ratio, abs_err, n_heavy_ood),
    }
    return out


def run_suite(suite_name: str, block: str, suffix: str, props: list[str], qm9_truth: dict, qm40_truth: dict, n_seeds: int = 5):
    print(f"\n=== Running Exp 3 suite: {suite_name} ({block}, {suffix}) ===", flush=True)
    # Check if SMILES ordering is identical across props for this split
    ref_csv = ROOT / "data" / "splits" / f"qm9_{props[0]}@{suffix}.csv"
    loaders, meta = build_dataloaders_for_split(ref_csv, batch_size=1024)
    ref_smiles = pd.read_csv(ref_csv, low_memory=False)["smiles"].tolist()

    suite_res = {}
    for prop in props:
        tk = f"qm9_{prop}@{suffix}"
        split_csv = ROOT / "data" / "splits" / f"{tk}.csv"
        df = pd.read_csv(split_csv, low_memory=False)
        if suffix in ("qm40qp", "qm40ap"):
            df = fill_x5_truth(df, prop, qm9_truth, qm40_truth)
        if df["smiles"].tolist() != ref_smiles:
            print(f"  SMILES differ for {tk}; re-featurizing...", flush=True)
            loaders, meta = build_dataloaders_for_split(split_csv, batch_size=1024)
            ref_smiles = df["smiles"].tolist()

        y_map = {sp: df[df["split"] == sp]["y"].to_numpy(dtype=np.float64) for sp in ("train", "val", "id", "ood")}

        orig_sum_ood, orig_sum_slope = [], []
        swap_sum_to_lin_ood, swap_sum_to_lin_id, swap_sum_to_lin_slope = [], [], []

        orig_lin_ood, orig_lin_slope = [], []
        swap_lin_to_mlp_raw_ood, swap_lin_to_mlp_raw_slope = [], []
        swap_lin_to_mlp_bn_ood, swap_lin_to_mlp_bn_slope = [], []

        span_seeds = []
        max_verify_delta = 0.0

        for s in range(n_seeds):
            # 1) Frozen cp_sum encoder -> closed-form affine head
            dir_sum = ROOT / "runs_icml" / block / tk / "cp_sum" / f"seed{s}"
            m_sum = MPNN.load_from_file(dir_sum / "chemprop" / "model_0" / "best.pt")
            f_sum = extract_features_and_preds(m_sum, loaders)

            # Verify checkpoint matches saved blind prediction CSV
            saved_ood = pd.read_csv(dir_sum / "ood_preds.csv")["y"].to_numpy(dtype=np.float64)
            delta = abs(rmse(y_map["ood"], f_sum["ood"]["y_pred"]) - rmse(y_map["ood"], saved_ood))
            max_verify_delta = max(max_verify_delta, delta)

            o_rmse = rmse(y_map["ood"], f_sum["ood"]["y_pred"])
            o_slope = ols_slope(y_map["ood"], f_sum["ood"]["y_pred"])
            orig_sum_ood.append(o_rmse)
            orig_sum_slope.append(o_slope)

            sw_lin = fit_closed_form_affine(
                f_sum["train"]["z_raw"], y_map["train"],
                f_sum["val"]["z_raw"], y_map["val"],
                f_sum["id"]["z_raw"], y_map["id"],
                f_sum["ood"]["z_raw"], y_map["ood"],
            )
            swap_sum_to_lin_ood.append(sw_lin["ood_rmse"])
            swap_sum_to_lin_id.append(sw_lin["id_rmse"])
            swap_sum_to_lin_slope.append(sw_lin["ood_slope"])

            # 2) Frozen cp_sumlinbn encoder -> ReLU MLP head + Proposition 3.4 span analysis
            dir_lin = ROOT / "runs_icml" / block / tk / "cp_sumlinbn" / f"seed{s}"
            m_lin = MPNN.load_from_file(dir_lin / "chemprop" / "model_0" / "best.pt")
            f_lin = extract_features_and_preds(m_lin, loaders)

            saved_lin = pd.read_csv(dir_lin / "ood_preds.csv")["y"].to_numpy(dtype=np.float64)
            delta2 = abs(rmse(y_map["ood"], f_lin["ood"]["y_pred"]) - rmse(y_map["ood"], saved_lin))
            max_verify_delta = max(max_verify_delta, delta2)

            orig_lin_ood.append(rmse(y_map["ood"], f_lin["ood"]["y_pred"]))
            orig_lin_slope.append(ols_slope(y_map["ood"], f_lin["ood"]["y_pred"]))

            sw_mlp_raw = fit_frozen_mlp_head(
                f_lin["train"]["z_raw"], y_map["train"],
                f_lin["val"]["z_raw"], y_map["val"],
                f_lin["id"]["z_raw"], y_map["id"],
                f_lin["ood"]["z_raw"], y_map["ood"],
                seed=100 + s,
            )
            swap_lin_to_mlp_raw_ood.append(sw_mlp_raw["ood_rmse"])
            swap_lin_to_mlp_raw_slope.append(sw_mlp_raw["ood_slope"])

            sw_mlp_bn = fit_frozen_mlp_head(
                f_lin["train"]["z_bn"], y_map["train"],
                f_lin["val"]["z_bn"], y_map["val"],
                f_lin["id"]["z_bn"], y_map["id"],
                f_lin["ood"]["z_bn"], y_map["ood"],
                seed=200 + s,
            )
            swap_lin_to_mlp_bn_ood.append(sw_mlp_bn["ood_rmse"])
            swap_lin_to_mlp_bn_slope.append(sw_mlp_bn["ood_slope"])

            abs_err = np.abs(f_lin["ood"]["y_pred"] - y_map["ood"])
            sp_res = compute_span_and_amplification(
                f_lin["train"]["z_raw"], f_lin["ood"]["z_raw"], abs_err, meta["ood"]["n_heavy"]
            )
            span_seeds.append(sp_res)

            print(
                f"  [{tk} s{s}] sum-MLP={o_rmse:.4g}(sl={o_slope:.3f}) -> frozen+lin={sw_lin['ood_rmse']:.4g}(sl={sw_lin['ood_slope']:.3f}) | "
                f"lin={orig_lin_ood[-1]:.4g}(sl={orig_lin_slope[-1]:.3f}) -> frozen+MLP(raw)={sw_mlp_raw['ood_rmse']:.4g}(sl={sw_mlp_raw['ood_slope']:.3f}), "
                f"frozen+MLP(bn)={sw_mlp_bn['ood_rmse']:.4g}(sl={sw_mlp_bn['ood_slope']:.3f}) | "
                f"rank(1e-4)={sp_res['tol1e-4']['num_rank']}, in_span(<1e-2)={sp_res['tol1e-4']['frac_in_span_1e-2']:.3f}, "
                f"rho(lam,|e|)={sp_res['tol1e-4']['spearman_lam_l2_vs_abserr']:.3f}",
                flush=True,
            )

        # Summarize span metrics across seeds
        span_summary = {}
        for tag in ("tol1e-6", "tol1e-4", "tol1e-3"):
            span_summary[tag] = {
                k: mean_std_dict([sp[tag][k] for sp in span_seeds])
                for k in (
                    "num_rank", "frac_in_span_1e-4", "frac_in_span_1e-2", "frac_in_span_5e-2",
                    "rel_orth_median", "rel_orth_p95", "spearman_lam_l2_vs_abserr",
                    "partial_spearman_lam_l2_vs_abserr_given_n",
                )
            }
        span_summary["radial_scale"] = {
            k: mean_std_dict([sp["radial_scale"][k] for sp in span_seeds])
            for k in ("frac_outside_train_ball", "median_ratio", "p95_ratio", "spearman_radial_vs_abserr", "partial_spearman_radial_vs_abserr_given_n")
        }

        suite_res[prop] = {
            "max_ckpt_pred_verify_delta": float(max_verify_delta),
            "orig_sum_mlp": {"ood_rmse": mean_std_dict(orig_sum_ood), "ood_slope": mean_std_dict(orig_sum_slope)},
            "frozen_sum_encoder_plus_closed_form_affine": {
                "ood_rmse": mean_std_dict(swap_sum_to_lin_ood),
                "id_rmse": mean_std_dict(swap_sum_to_lin_id),
                "ood_slope": mean_std_dict(swap_sum_to_lin_slope),
                "ood_reduction_vs_orig_sum_mlp": float(1.0 - np.mean(swap_sum_to_lin_ood) / np.mean(orig_sum_ood)),
            },
            "orig_sum_bn_linear": {"ood_rmse": mean_std_dict(orig_lin_ood), "ood_slope": mean_std_dict(orig_lin_slope)},
            "frozen_lin_encoder_plus_relu_mlp_raw": {
                "ood_rmse": mean_std_dict(swap_lin_to_mlp_raw_ood),
                "ood_slope": mean_std_dict(swap_lin_to_mlp_raw_slope),
                "ratio_vs_orig_lin": float(np.mean(swap_lin_to_mlp_raw_ood) / np.mean(orig_lin_ood)),
            },
            "frozen_lin_encoder_plus_relu_mlp_bn": {
                "ood_rmse": mean_std_dict(swap_lin_to_mlp_bn_ood),
                "ood_slope": mean_std_dict(swap_lin_to_mlp_bn_slope),
                "ratio_vs_orig_lin": float(np.mean(swap_lin_to_mlp_bn_ood) / np.mean(orig_lin_ood)),
            },
            "prop34_span_and_amplification": span_summary,
        }
    return suite_res


def main() -> None:
    print(f"Using device: {DEVICE}", flush=True)
    qm9_truth, qm40_truth = load_raw_truth_maps()
    print(f"Loaded raw QM9 ({len(qm9_truth)}) and QM40 ({len(qm40_truth)}) truth labels.", flush=True)
    res = {
        "schema": "icml2027-theory-bridge-exp3-v4",
        "device": str(DEVICE),
        "X4_sizeood": run_suite("QM9_sizeood", "X4-a", "sizeood", ["alpha", "cv", "zpve"], qm9_truth, qm40_truth, n_seeds=5),
        "X5_Qp_QM9_to_QM40": run_suite("QM9_to_QM40", "X5-Qp", "qm40qp", ["alpha", "cv", "zpve"], qm9_truth, qm40_truth, n_seeds=5),
    }
    out_p = ROOT / "results_table_inputs" / "theory_bridge_exp3_v4.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nWrote {out_p} ({out_p.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
