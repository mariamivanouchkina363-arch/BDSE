#!/usr/bin/env python3
"""Zero-retrain comprehensive statistical & diagnostic audit for ICML 2027 revision.

Runs from the repository root.
Reads ONLY locked prediction CSVs, split CSVs, and locked JSON/CSV result tables.
Outputs: results_table_inputs/revision_stats_v4.json
"""
from __future__ import annotations

import csv
import io
import json
import math
import re
import tarfile
from collections import Counter
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from scipy import stats

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from addood.fragments import fragment_counts  # noqa: E402
import qm40_targets  # noqa: E402

GDB_COL = {"alpha": 6, "homo": 7, "gap": 9, "zpve": 11, "cv": 16}


def load_raw_truth_maps() -> tuple[dict[int, dict[str, float]], dict[str, dict[str, float]]]:
    """Load exact unblinded QM9 and QM40 truth tables matching collect_icml_x8b.py."""
    qm9_truth: dict[int, dict[str, float]] = {}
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
    qm40_truth: dict[str, dict[str, float]] = {}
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
    missing = np.where(~np.isfinite(ys))[0]
    if len(missing) > 0:
        ds_col = df["source_dataset"].to_numpy()
        sid_col = df["source_id"].to_numpy()
        for i in missing:
            ds = str(ds_col[i])
            sid = str(sid_col[i]).strip()
            if ds == "qm9":
                ys[i] = qm9_truth[int(float(sid))][prop]
            elif ds == "qm40":
                ys[i] = qm40_truth[sid][prop]
            else:
                raise ValueError(f"Unknown source_dataset {ds!r}")
    assert np.isfinite(ys).all(), f"Non-finite truth remaining for {prop}"
    df["y"] = ys
    return df


def load_split_truth(split_path: Path) -> dict[str, pd.DataFrame]:
    df = pd.read_csv(split_path)
    df["source_row"] = np.arange(len(df), dtype=int)
    out = {}
    for sp in ("train", "val", "id", "ood"):
        out[sp] = df[df["split"] == sp].copy().reset_index(drop=True)
    return out


def align_preds(truth_df: pd.DataFrame, pred_path: Path) -> tuple[np.ndarray, np.ndarray]:
    pdf = pd.read_csv(pred_path)
    merged = truth_df[["source_row", "y"]].merge(
        pdf[["source_row", "y"]].rename(columns={"y": "y_pred"}),
        on="source_row",
        how="inner",
        validate="one_to_one",
    )
    assert len(merged) == len(truth_df), f"Row mismatch {pred_path}: {len(merged)} vs {len(truth_df)}"
    return merged["y"].to_numpy(dtype=np.float64), merged["y_pred"].to_numpy(dtype=np.float64)


def rmse(y: np.ndarray, yp: np.ndarray) -> float:
    return float(np.sqrt(np.mean((yp - y) ** 2)))


def ols_slope(y: np.ndarray, yp: np.ndarray) -> float:
    yc = y - y.mean()
    denom = float(np.dot(yc, yc))
    if denom <= 0:
        return float("nan")
    return float(np.dot(yc, yp - yp.mean()) / denom)


def bootstrap_seed_mean_rmse_ci(
    y: np.ndarray,
    preds_list: list[np.ndarray],
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    """95% percentile bootstrap CI of the across-seed mean OOD RMSE over test molecules (exact BLAS weights)."""
    rng = np.random.default_rng(seed)
    n = len(y)
    # sq_errs_T: (N, S) float64
    sq_errs_T = np.stack([(p - y) ** 2 for p in preds_list], axis=1).astype(np.float64)
    boot_vals = np.empty(n_boot, dtype=np.float64)
    batch = 200
    for start in range(0, n_boot, batch):
        b = min(batch, n_boot - start)
        # Exact multinomial bootstrap weights W of shape (b, N), each row sums to n
        # Drawing b exact resample histograms via bincount is exact and ~50x faster than fancy indexing
        W = np.empty((b, n), dtype=np.float64)
        for j in range(b):
            W[j] = np.bincount(rng.integers(0, n, size=n), minlength=n)
        mses = (W @ sq_errs_T) / float(n)  # (b, S) via BLAS dgemm
        boot_vals[start : start + b] = np.sqrt(mses).mean(axis=1)
    lo, hi = np.percentile(boot_vals, [2.5, 97.5])
    return float(lo), float(hi)


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [float(x) for x in adj]


def mean_std(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"mean": None, "std": None, "min": None, "max": None, "n": 0, "values": []}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "min": float(arr.min()),
        "max": float(arr.max()),
        "n": int(len(arr)),
        "values": [float(v) for v in arr],
    }


def compute_run_counts() -> dict:
    icml_counts = {}
    for sub in sorted((ROOT / "runs_icml").iterdir()):
        if sub.is_dir() and not sub.name.startswith("smoke"):
            icml_counts[sub.name] = len(list(sub.rglob("metrics.json")))
    x4_total = icml_counts.get("X4-a", 0) + icml_counts.get("X4-b", 0) + icml_counts.get("X4-c", 0)
    x8a_total = icml_counts.get("X3", 0) + x4_total + icml_counts.get("X7", 0)
    x8b_total = icml_counts.get("X5-Qp", 0) + icml_counts.get("X5-Ap", 0)
    x6_total = icml_counts.get("X6", 0)
    abc_runs = pd.read_csv(ROOT / "results_abc" / "abc_runs.csv")
    g3_runs = pd.read_csv(ROOT / "results_gate" / "gate3_runs.csv")
    g4_runs = pd.read_csv(ROOT / "results_gate" / "gate4_runs.csv")
    return {
        "runs_icml_by_dir": icml_counts,
        "x4_total": x4_total,
        "x8a_total": x8a_total,
        "x8b_total": x8b_total,
        "x6_total": x6_total,
        "icml_campaign_total_excluding_legacy_d": x8a_total + x8b_total + x6_total,
        "abc_runs_rows": int(len(abc_runs)),
        "gate3_runs_rows": int(len(g3_runs)),
        "gate4_runs_rows": int(len(g4_runs)),
    }


def compute_table1_ec() -> dict:
    df = pd.read_csv(ROOT / "results_abc" / "abc_runs.csv")
    df_ec = df[df["experiment"] == "ec"]
    ec_tasks = [
        "qm9_alpha", "qm9_alpha@sizematch", "qm9_alpha@sizeood",
        "qm9_cv", "qm9_cv@sizematch", "qm9_cv@sizeood",
        "qm9_zpve", "qm9_zpve@sizematch", "qm9_zpve@sizeood",
    ]
    # Inspect actual readout names dynamically
    avail_rds = sorted(df_ec["readout"].dropna().unique().tolist())
    out = {"available_ec_readouts": avail_rds, "tasks": {}}
    # Map short names to whatever abc_runs uses (dmpnn_mean or mean)
    def pick(cands):
        for c in cands:
            if c in avail_rds:
                return c
        return cands[0]
    model_map = {
        "mean": pick(["dmpnn_mean", "mean"]),
        "mean_n": pick(["dmpnn_mean_n", "mean_n", "mean+n"]),
        "mean_nh": pick(["dmpnn_mean_nh", "mean_nh", "mean+(n,n_H)"]),
        "mean_ce": pick(["dmpnn_mean_ce", "mean_ce", "mean+c_elem"]),
        "mean_c": pick(["dmpnn_mean_c", "mean_c", "mean+c"]),
        "sum": pick(["dmpnn_sum", "sum"]),
    }
    for tk in ec_tasks:
        sub = df_ec[df_ec["task"] == tk]
        entry = {}
        for k, m in model_map.items():
            vals = sub[sub["readout"] == m]["ood_rmse"].dropna().tolist()
            entry[k] = mean_std(vals) if vals else {"mean": float("nan"), "std": float("nan"), "n": 0, "values": []}
        m_mean = entry["mean"]["mean"]
        m_sum = entry["sum"]["mean"]
        denom = m_mean - m_sum
        # S1: Recovery ratio R is only well-defined when sum improves over mean (denom > 0)
        entry["sum_beats_mean"] = bool(math.isfinite(denom) and denom > 0)
        for rkey, mkey in [("R_n", "mean_n"), ("R_nh", "mean_nh"), ("R_ce", "mean_ce"), ("R_c", "mean_c")]:
            entry[rkey] = float((m_mean - entry[mkey]["mean"]) / denom) if (math.isfinite(denom) and denom > 0) else None
        out["tasks"][tk] = entry
    return out


def compute_table2_x4() -> dict:
    x4_specs = [
        ("X4-a", "qm9_alpha", "orig", 5),
        ("X4-a", "qm9_alpha", "sizematch", 5),
        ("X4-a", "qm9_alpha", "sizeood", 5),
        ("X4-a", "qm9_cv", "orig", 5),
        ("X4-a", "qm9_cv", "sizematch", 5),
        ("X4-a", "qm9_cv", "sizeood", 5),
        ("X4-a", "qm9_zpve", "orig", 5),
        ("X4-a", "qm9_zpve", "sizematch", 5),
        ("X4-a", "qm9_zpve", "sizeood", 5),
        ("X4-b", "10k_mr", "orig", 5),
        ("X4-b", "10k_mr", "sizeood", 5),
        ("X4-b", "10k_hof", "orig", 5),
        ("X4-b", "10k_hof", "sizeood", 5),
        ("X4-c", "10k_density", "orig", 3),
        ("X4-c", "10k_density", "sizeood", 3),
    ]
    out = {}
    p_vs_b_keys, p_vs_b_raw = [], []
    p_vs_sum_keys, p_vs_sum_raw = [], []
    p_size_keys, p_size_raw = [], []

    for block, task, sp, n_seeds in x4_specs:
        key = task if sp == "orig" else f"{task}@{sp}"
        split_file = ROOT / "data" / "splits" / f"{key}.csv"
        truth = load_split_truth(split_file)
        y_id_true = truth["id"]["y"].to_numpy(dtype=np.float64)
        y_ood_true = truth["ood"]["y"].to_numpy(dtype=np.float64)

        readouts = (
            ["cp_mean", "cp_sumbn", "cp_sumlinbn", "cp_nmlp"]
            if block == "X4-c"
            else ["cp_sum", "cp_sumbn", "cp_sumlinbn", "cp_addbn", "cp_nmlp"]
        )
        rd_stats = {}
        for rd in readouts:
            id_vals, ood_vals, ood_preds_list = [], [], []
            for s in range(n_seeds):
                rdir = ROOT / "runs_icml" / block / f"{task}@{sp}" / rd / f"seed{s}"
                yi, ypi = align_preds(truth["id"], rdir / "id_preds.csv")
                yo, ypo = align_preds(truth["ood"], rdir / "ood_preds.csv")
                id_vals.append(rmse(yi, ypi))
                ood_vals.append(rmse(yo, ypo))
                ood_preds_list.append(ypo)
            ci_lo, ci_hi = bootstrap_seed_mean_rmse_ci(y_ood_true, ood_preds_list, n_boot=1000, seed=42)
            rd_stats[rd] = {
                "id_rmse": mean_std(id_vals),
                "ood_rmse": mean_std(ood_vals),
                "ood_boot95_ci": [ci_lo, ci_hi],
            }

        entry = {"block": block, "n_ood": int(len(y_ood_true)), "n_id": int(len(y_id_true)), "readouts": rd_stats}
        if block != "X4-c":
            b_name = "cp_sum" if rd_stats["cp_sum"]["ood_rmse"]["mean"] <= rd_stats["cp_sumbn"]["ood_rmse"]["mean"] else "cp_sumbn"
            b_mean = rd_stats[b_name]["ood_rmse"]["mean"]
            sum_mean = rd_stats["cp_sum"]["ood_rmse"]["mean"]
            lin_mean = rd_stats["cp_sumlinbn"]["ood_rmse"]["mean"]
            add_mean = rd_stats["cp_addbn"]["ood_rmse"]["mean"]

            t_b, p_b = stats.ttest_rel(rd_stats["cp_sumlinbn"]["ood_rmse"]["values"], rd_stats[b_name]["ood_rmse"]["values"])
            t_s, p_s = stats.ttest_rel(rd_stats["cp_sumlinbn"]["ood_rmse"]["values"], rd_stats["cp_sum"]["ood_rmse"]["values"])
            t_ab, p_ab = stats.ttest_rel(rd_stats["cp_addbn"]["ood_rmse"]["values"], rd_stats[b_name]["ood_rmse"]["values"])

            entry["best_baseline"] = b_name
            entry["gain_lin_vs_b"] = float(1.0 - lin_mean / b_mean)
            entry["gain_lin_vs_sum"] = float(1.0 - lin_mean / sum_mean)
            entry["gain_add_vs_b"] = float(1.0 - add_mean / b_mean)
            entry["gain_add_vs_sum"] = float(1.0 - add_mean / sum_mean)
            entry["paired_t_lin_vs_b"] = {"t": float(t_b), "df": n_seeds - 1, "p_raw": float(p_b)}
            entry["paired_t_lin_vs_sum"] = {"t": float(t_s), "df": n_seeds - 1, "p_raw": float(p_s)}
            entry["paired_t_add_vs_b"] = {"t": float(t_ab), "df": n_seeds - 1, "p_raw": float(p_ab)}

            p_vs_b_keys.append(key)
            p_vs_b_raw.append(float(p_b))
            p_vs_sum_keys.append(key)
            p_vs_sum_raw.append(float(p_s))
            if sp == "sizeood" and task != "10k_hof":
                p_size_keys.append(key)
                p_size_raw.append(float(p_b))
        out[key] = entry

    adj_b = holm_bonferroni(p_vs_b_raw)
    adj_s = holm_bonferroni(p_vs_sum_raw)
    adj_size = holm_bonferroni(p_size_raw)
    for k, pa in zip(p_vs_b_keys, adj_b):
        out[k]["paired_t_lin_vs_b"]["p_holm_13"] = pa
    for k, pa in zip(p_vs_sum_keys, adj_s):
        out[k]["paired_t_lin_vs_sum"]["p_holm_13"] = pa
    for k, pa in zip(p_size_keys, adj_size):
        out[k]["paired_t_lin_vs_b"]["p_holm_4size"] = pa
    return out


def compute_table3_gate2() -> dict:
    """Extract Gate 2 per-seed stats if archived in gate_gpu3.tar.xz or results_gate."""
    g2 = json.loads((ROOT / "results_gate" / "gate2.json").read_text(encoding="utf-8"))
    out = {"criteria": g2["criteria"], "selection": g2["selection"], "per_seed_found": False, "tasks": {}}
    tar_p = ROOT / "gate_gpu3.tar.xz"
    if tar_p.is_file():
        # Look for gate2 per-seed metrics inside tar archive
        sel = g2["selection"]
        # Key: (task, readout) -> selected cfg
        want_cfg = {}
        for k, v in sel.items():
            tk, rd = k.split("|")
            want_cfg[(tk, rd)] = int(v["cfg"])
        collected: dict[tuple[str, str], dict[int, float]] = {}
        with tarfile.open(tar_p, "r:xz") as tf:
            for m in tf.getmembers():
                if not m.isfile() or not m.name.endswith("metrics.json"):
                    continue
                parts = m.name.split("/")
                # Inspect gate2 paths if present
                if "gate2" in m.name.lower() or "cfg" in m.name.lower():
                    f = tf.extractfile(m)
                    if f is None:
                        continue
                    try:
                        d = json.loads(f.read().decode("utf-8"))
                    except Exception:
                        continue
                    # Capture schema sample if first match
                    if "sample_tar_member" not in out:
                        out["sample_tar_member"] = {"name": m.name, "keys": list(d.keys())[:15]}
                    tk = d.get("task")
                    rd = d.get("readout") or d.get("head")
                    cfg = d.get("cfg")
                    seed = d.get("seed")
                    ood = d.get("ood", {}).get("rmse") if isinstance(d.get("ood"), dict) else d.get("ood_rmse")
                    if tk and rd and cfg is not None and seed is not None and ood is not None:
                        if want_cfg.get((tk, rd)) == int(cfg):
                            collected.setdefault((tk, rd), {})[int(seed)] = float(ood)
        if collected:
            out["per_seed_found"] = True
            for (tk, rd), smap in sorted(collected.items()):
                vals = [smap[s] for s in sorted(smap)]
                out["tasks"].setdefault(tk, {})[rd] = mean_std(vals)
    # Also check archive/ or compute/ or reruns/ for gate2 runs if not found in tar
    if not out["per_seed_found"]:
        candidates = list(ROOT.glob("**/gate2*"))[:20]
        out["gate2_files_found"] = [str(p.relative_to(ROOT)) for p in candidates]
    return out


def compute_table4_x3(x4_stats: dict) -> dict:
    """M17: Exact selected r & alpha, PLUS uniform fixed-radius r=1 and r=2 unseen env % across all 13 splits."""
    tasks = [
        "qm9_alpha", "qm9_alpha@sizematch", "qm9_alpha@sizeood",
        "qm9_cv", "qm9_cv@sizematch", "qm9_cv@sizeood",
        "qm9_zpve", "qm9_zpve@sizematch", "qm9_zpve@sizeood",
        "10k_mr", "10k_mr@sizeood",
        "10k_hof", "10k_hof@sizeood",
    ]
    out = {}
    for tk in tasks:
        base, sep, sp = tk.partition("@")
        sp_dir = sp if sep else "orig"
        mdir = ROOT / "runs_icml" / "X3" / f"{base}@{sp_dir}" / "ridge_env" / "seed0"
        meta = json.loads((mdir / "metrics.json").read_text(encoding="utf-8"))
        hp = meta["hyperparameters"]
        r_sel = int(hp["radius"])
        alpha_sel = float(hp["alpha"])

        truth = load_split_truth(ROOT / "data" / "splits" / f"{tk}.csv")
        yi, ypi = align_preds(truth["id"], mdir / "id_preds.csv")
        yo, ypo = align_preds(truth["ood"], mdir / "ood_preds.csv")
        ridge_id = rmse(yi, ypi)
        ridge_ood = rmse(yo, ypo)
        r_ci_lo, r_ci_hi = bootstrap_seed_mean_rmse_ci(yo, [ypo], n_boot=1000, seed=42)

        # Compute fixed-radius unseen OOD molecule fraction for r=0, r=1, r=2
        train_smiles = truth["train"]["smiles"].tolist()
        ood_smiles = truth["ood"]["smiles"].tolist()
        unseen_by_r = {}
        for r in (0, 1, 2):
            tr_counts = fragment_counts(train_smiles, f"env{r}")
            seen = set()
            for d in tr_counts:
                seen.update(d.keys())
            ood_counts = fragment_counts(ood_smiles, f"env{r}")
            n_unseen = sum(1 for d in ood_counts if any(k not in seen for k in d.keys()))
            unseen_by_r[f"r{r}"] = float(n_unseen / len(ood_counts))

        lin_ood = x4_stats[tk]["readouts"]["cp_sumlinbn"]["ood_rmse"]["mean"]
        lin_id = x4_stats[tk]["readouts"]["cp_sumlinbn"]["id_rmse"]["mean"]
        out[tk] = {
            "selected_radius": r_sel,
            "selected_alpha": alpha_sel,
            "ridge_id_rmse": ridge_id,
            "ridge_ood_rmse": ridge_ood,
            "ridge_ood_boot95_ci": [r_ci_lo, r_ci_hi],
            "linear_id_rmse": lin_id,
            "linear_ood_rmse": lin_ood,
            "ratio_ridge_over_linear": float(ridge_ood / lin_ood),
            "unseen_selected_r": unseen_by_r[f"r{r_sel}"],
            "unseen_fixed_r0": unseen_by_r["r0"],
            "unseen_fixed_r1": unseen_by_r["r1"],
            "unseen_fixed_r2": unseen_by_r["r2"],
        }
    return out


def compute_table5_x5_and_fig1(qm9_truth: dict, qm40_truth: dict) -> tuple[dict, dict, dict]:
    """Exp 4 + Exp 3b + S5 + S12 for X5-Qp and X5-Ap."""
    x5_out = {}
    table_f1_std = {}
    fig1_export = {}

    for route, suffix, low_bin, high_bins in [
        ("X5-Qp", "qm40qp", 12, {36, 37}),
        ("X5-Ap", "qm40ap", 22, {36, 37}),
    ]:
        route_out = {}
        p_keys, p_raw_b, p_raw_sum = [], [], []
        for prop, n_seeds, is_bound in [
            ("alpha", 5, False), ("cv", 5, False), ("zpve", 5, False),
            ("gap", 3, True), ("homo", 3, True),
        ]:
            tk = f"qm9_{prop}@{suffix}"
            split_df = pd.read_csv(ROOT / "data" / "splits" / f"{tk}.csv", low_memory=False)
            split_df = fill_x5_truth(split_df, prop, qm9_truth, qm40_truth)
            split_df["source_row"] = np.arange(len(split_df), dtype=int)
            id_df = split_df[split_df["split"] == "id"].copy().reset_index(drop=True)
            ood_df = split_df[split_df["split"] == "ood"].copy().reset_index(drop=True)
            y_ood = ood_df["y"].to_numpy(dtype=np.float64)
            n_heavy = ood_df["n_heavy"].to_numpy(dtype=int)

            low_mask = n_heavy == low_bin
            high_mask = np.isin(n_heavy, list(high_bins))

            rds_to_check = ["cp_mean", "cp_sum", "cp_sumbn", "cp_sumlinbn", "cp_addbn"]
            rd_out = {}
            preds_cache = {}
            for rd in rds_to_check:
                id_vals, ood_vals, slope_vals, g_vals, ood_preds_list = [], [], [], [], []
                bin_seed_rmses: dict[str, list[float]] = {}
                for s in range(n_seeds):
                    rdir = ROOT / "runs_icml" / route / tk / rd / f"seed{s}"
                    yi, ypi = align_preds(id_df, rdir / "id_preds.csv")
                    yo, ypo = align_preds(ood_df, rdir / "ood_preds.csv")
                    id_vals.append(rmse(yi, ypi))
                    ood_vals.append(rmse(yo, ypo))
                    slope_vals.append(ols_slope(yo, ypo))
                    g_vals.append(rmse(yo[high_mask], ypo[high_mask]) / rmse(yo[low_mask], ypo[low_mask]))
                    ood_preds_list.append(ypo)
                    if route == "X5-Qp" and not is_bound and rd in {"cp_sum", "cp_sumlinbn", "cp_addbn", "cp_mean"}:
                        for blbl, bset in [
                            ("10*", {10}), ("11*", {11}), ("12", {12}), ("15", {15}),
                            ("19+22", {19, 22}), ("25", {25}), ("30", {30}), ("35", {35}), ("36+37", {36, 37}),
                        ]:
                            m = np.isin(n_heavy, list(bset))
                            bin_seed_rmses.setdefault(blbl, []).append(rmse(yo[m], ypo[m]))

                ci_lo, ci_hi = bootstrap_seed_mean_rmse_ci(y_ood, ood_preds_list, n_boot=1000, seed=42)
                rd_out[rd] = {
                    "id_rmse": mean_std(id_vals),
                    "ood_rmse": mean_std(ood_vals),
                    "ood_boot95_ci": [ci_lo, ci_hi],
                    "ood_slope": mean_std(slope_vals),
                    "growth_g": mean_std(g_vals),
                }
                if route == "X5-Qp" and prop == "alpha" and rd in {"cp_sum", "cp_sumlinbn", "cp_addbn", "cp_mean"}:
                    preds_cache[rd] = np.stack(ood_preds_list, axis=0)
                if bin_seed_rmses:
                    table_f1_std.setdefault(prop, {})[rd] = {blbl: mean_std(vs) for blbl, vs in bin_seed_rmses.items()}

            # Ridge descriptive
            rdir_rg = ROOT / "runs_icml" / route / tk / "ridge_env" / "seed0"
            rg_meta = json.loads((rdir_rg / "metrics.json").read_text(encoding="utf-8"))
            _, ypo_rg = align_preds(ood_df, rdir_rg / "ood_preds.csv")
            rg_ci_lo, rg_ci_hi = bootstrap_seed_mean_rmse_ci(y_ood, [ypo_rg], n_boot=1000, seed=42)
            rd_out["ridge_env"] = {
                "ood_rmse": rmse(y_ood, ypo_rg),
                "ood_boot95_ci": [rg_ci_lo, rg_ci_hi],
                "selected_radius": int(rg_meta["hyperparameters"]["radius"]),
                "selected_alpha": float(rg_meta["hyperparameters"]["alpha"]),
            }

            conv_cands = ["cp_mean", "cp_sum", "cp_sumbn"]
            b_name = min(conv_cands, key=lambda c: rd_out[c]["ood_rmse"]["mean"])
            b_mean = rd_out[b_name]["ood_rmse"]["mean"]
            sum_mean = rd_out["cp_sum"]["ood_rmse"]["mean"]
            lin_mean = rd_out["cp_sumlinbn"]["ood_rmse"]["mean"]
            add_mean = rd_out["cp_addbn"]["ood_rmse"]["mean"]

            t_b, p_b = stats.ttest_rel(rd_out["cp_sumlinbn"]["ood_rmse"]["values"], rd_out[b_name]["ood_rmse"]["values"])
            t_s, p_s = stats.ttest_rel(rd_out["cp_sumlinbn"]["ood_rmse"]["values"], rd_out["cp_sum"]["ood_rmse"]["values"])
            t_ab, p_ab = stats.ttest_rel(rd_out["cp_addbn"]["ood_rmse"]["values"], rd_out[b_name]["ood_rmse"]["values"])

            route_out[prop] = {
                "n_ood": int(len(y_ood)),
                "is_boundary": is_bound,
                "best_baseline": b_name,
                "gain_lin_vs_b": float(1.0 - lin_mean / b_mean),
                "gain_lin_vs_sum": float(1.0 - lin_mean / sum_mean),
                "gain_add_vs_b": float(1.0 - add_mean / b_mean),
                "gain_add_vs_sum": float(1.0 - add_mean / sum_mean),
                "paired_t_lin_vs_b": {"t": float(t_b), "df": n_seeds - 1, "p_raw": float(p_b)},
                "paired_t_lin_vs_sum": {"t": float(t_s), "df": n_seeds - 1, "p_raw": float(p_s)},
                "paired_t_add_vs_b": {"t": float(t_ab), "df": n_seeds - 1, "p_raw": float(p_ab)},
                "readouts": rd_out,
            }
            if not is_bound:
                p_keys.append(prop)
                p_raw_b.append(float(p_b))
                p_raw_sum.append(float(p_s))

            # Export Figure 1 real QM9->QM40 polarizability scatter & binned curves (S5)
            if route == "X5-Qp" and prop == "alpha":
                rng = np.random.default_rng(42)
                mean_sum = preds_cache["cp_sum"].mean(axis=0)
                mean_lin = preds_cache["cp_sumlinbn"].mean(axis=0)
                mean_add = preds_cache["cp_addbn"].mean(axis=0)
                # Stratified sample up to 150 molecules per heavy-atom bin for clean scatter
                s_idx = []
                bins_summary = []
                for nh in sorted(np.unique(n_heavy)):
                    m = np.where(n_heavy == nh)[0]
                    take = m if len(m) <= 120 else rng.choice(m, size=120, replace=False)
                    s_idx.extend(take.tolist())
                    bins_summary.append({
                        "n_heavy": int(nh),
                        "count": int(len(m)),
                        "y_true_med": float(np.median(y_ood[m])),
                        "y_true_mean": float(np.mean(y_ood[m])),
                        "sum_med": float(np.median(mean_sum[m])),
                        "sum_p10": float(np.percentile(mean_sum[m], 10)),
                        "sum_p90": float(np.percentile(mean_sum[m], 90)),
                        "lin_med": float(np.median(mean_lin[m])),
                        "lin_p10": float(np.percentile(mean_lin[m], 10)),
                        "lin_p90": float(np.percentile(mean_lin[m], 90)),
                        "add_med": float(np.median(mean_add[m])),
                        "add_p10": float(np.percentile(mean_add[m], 10)),
                        "add_p90": float(np.percentile(mean_add[m], 90)),
                    })
                s_idx = np.asarray(s_idx, dtype=int)
                # Also grab QM9 training y range for visual reference
                tr_y = split_df[split_df["split"] == "train"]["y"].to_numpy(dtype=np.float64)
                fig1_export = {
                    "n_total_ood": int(len(y_ood)),
                    "qm9_train_y_min": float(tr_y.min()),
                    "qm9_train_y_max": float(tr_y.max()),
                    "qm9_train_y_p99": float(np.percentile(tr_y, 99)),
                    "slopes": {
                        "sum": rd_out["cp_sum"]["ood_slope"],
                        "sumlinbn": rd_out["cp_sumlinbn"]["ood_slope"],
                        "addbn": rd_out["cp_addbn"]["ood_slope"],
                    },
                    "rmses": {
                        "sum": rd_out["cp_sum"]["ood_rmse"],
                        "sumlinbn": rd_out["cp_sumlinbn"]["ood_rmse"],
                        "addbn": rd_out["cp_addbn"]["ood_rmse"],
                    },
                    "bins": bins_summary,
                    "scatter": {
                        "n_heavy": n_heavy[s_idx].tolist(),
                        "y_true": np.round(y_ood[s_idx], 3).tolist(),
                        "y_sum": np.round(mean_sum[s_idx], 3).tolist(),
                        "y_lin": np.round(mean_lin[s_idx], 3).tolist(),
                        "y_add": np.round(mean_add[s_idx], 3).tolist(),
                    },
                }

        for k, pa in zip(p_keys, holm_bonferroni(p_raw_b)):
            route_out[k]["paired_t_lin_vs_b"]["p_holm_3ext"] = pa
        for k, pa in zip(p_keys, holm_bonferroni(p_raw_sum)):
            route_out[k]["paired_t_lin_vs_sum"]["p_holm_3ext"] = pa
        x5_out[route] = route_out

    return x5_out, table_f1_std, fig1_export


def compute_secondary_tables_std() -> dict:
    """Per-seed mean ± std for Gate 4, E-A, Gate 3, X6, and E-B."""
    g4 = pd.read_csv(ROOT / "results_gate" / "gate4_runs.csv")
    g3 = pd.read_csv(ROOT / "results_gate" / "gate3_runs.csv")
    abc = pd.read_csv(ROOT / "results_abc" / "abc_runs.csv")
    x6 = pd.read_csv(ROOT / "results_icml" / "x6" / "x6_runs.csv")

    t6 = {}
    for mkey in ["g3d", "mbert"]:
        for tk in ["qm9_alpha@boom", "qm9_cv@boom", "qm9_zpve@boom"]:
            sub = g4[(g4["model"] == mkey) & (g4["task"] == tk)]
            t6.setdefault(mkey, {})[tk] = {
                rd: mean_std(sub[sub["readout"] == rd]["ood"].tolist())
                for rd in ["mean", "sum", "sumbnlin"]
            }

    ea = {}
    df_ea = abc[abc["experiment"] == "ea"]
    for tk in ["qm9_alpha@boom", "qm9_cv@boom", "qm9_zpve@boom"]:
        sub = df_ea[df_ea["task"] == tk]
        ea[tk] = {
            m: mean_std(sub[sub["readout"] == m]["ood_rmse"].dropna().tolist())
            for m in sorted(sub["readout"].dropna().unique())
        }

    eb = {}
    df_eb = abc[abc["experiment"] == "eb"]
    for (tk, rd), grp in df_eb.groupby(["task", "readout"]):
        eb.setdefault(tk, {})[rd] = mean_std(grp["ood_rmse"].dropna().tolist())

    t_g3 = {}
    for tk in ["10k_hof", "10k_mr", "10k_logp", "qm9_alpha", "qm9_cv", "qm9_zpve"]:
        sub = g3[g3["task"] == tk]
        t_g3[tk] = {
            rd: mean_std(sub[sub["readout"] == rd]["ood"].tolist())
            for rd in ["mean", "sum", "sumbn", "sumlinbn", "addbn"]
            if len(sub[sub["readout"] == rd]) > 0
        }

    t_x6 = {}
    for (tk, sp, rd), grp in x6.groupby(["task", "split", "readout"]):
        k = tk if sp == "orig" else f"{tk}@{sp}"
        t_x6.setdefault(k, {})[rd] = {
            "id_rmse": mean_std(grp["id_rmse"].tolist()) if "id_rmse" in grp else {},
            "ood_rmse": mean_std(grp["ood_rmse"].tolist()) if "ood_rmse" in grp else {},
        }

    return {"gate4": t6, "ea": ea, "eb": eb, "gate3": t_g3, "x6": t_x6, "x6_cols": list(x6.columns)}


def compute_qm40_m19(qm9_truth: dict, qm40_truth: dict) -> dict:
    """M19: Exact QM40 size-range audit (heavy vs total atoms, zero n_heavy<=9) + R/E for alpha, cv, zpve."""
    ELEMENTS = ("C", "N", "O", "F", "H")
    mem = pd.read_csv(ROOT / "data" / "qm40" / "derived" / "final" / "qm40_memberships.csv")
    raw_df = pd.read_csv(ROOT / "data" / "qm40" / "raw" / "QM40_main.csv", usecols=["Zinc_id", "smile"])

    # Compute exact heavy-atom and total-atom (incl. H) ranges on cleaned QM40 & raw QM40
    min_heavy = int(mem["n_heavy"].min())
    max_heavy = int(mem["n_heavy"].max())
    n_le_9 = int((mem["n_heavy"] <= 9).sum())

    sm_col = "smiles" if "smiles" in mem.columns else ("smile" if "smile" in mem.columns else None)
    if sm_col is None:
        raw_map = dict(zip(raw_df["Zinc_id"], raw_df["smile"]))
        smiles_all = [raw_map[z] for z in mem["zinc_id"]]
    else:
        smiles_all = mem[sm_col].tolist()

    tot_min, tot_max = 10**9, 0
    for s in smiles_all:
        m = Chem.MolFromSmiles(s)
        nh = m.GetNumHeavyAtoms()
        th = nh + sum(a.GetTotalNumHs() for a in m.GetAtoms())
        if th < tot_min:
            tot_min = th
        if th > tot_max:
            tot_max = th

    label_checks = json.loads((ROOT / "results_icml" / "x8b_precheck" / "label_checks.json").read_text())

    def comp_vec(s: str) -> tuple[int, ...]:
        m = Chem.AddHs(Chem.MolFromSmiles(s))
        c = Counter(a.GetSymbol() for a in m.GetAtoms())
        return tuple(c[e] for e in ELEMENTS)

    base_df = pd.read_csv(ROOT / "data" / "splits" / "qm9_zpve@qm40qp.csv", low_memory=False)
    qm9_mask = base_df["source_dataset"] == "qm9"
    tr_mask = qm9_mask & (base_df["split"] == "train")
    g9_mask = qm9_mask & (base_df["n_heavy"] == 9)
    g12_mask = (base_df["source_dataset"] == "qm40") & (base_df["n_heavy"] == 12)

    X_tr = np.asarray([comp_vec(s) for s in base_df.loc[tr_mask, "smiles"]], dtype=np.float64)
    X_tr_aug = np.column_stack([np.ones(len(X_tr)), X_tr])
    X_9 = np.asarray([comp_vec(s) for s in base_df.loc[g9_mask, "smiles"]], dtype=np.float64)
    X_12 = np.asarray([comp_vec(s) for s in base_df.loc[g12_mask, "smiles"]], dtype=np.float64)

    comp_checks = {}
    for prop in ("alpha", "cv", "zpve"):
        dfp = pd.read_csv(ROOT / "data" / "splits" / f"qm9_{prop}@qm40qp.csv", low_memory=False)
        dfp = fill_x5_truth(dfp, prop, qm9_truth, qm40_truth)
        y_tr = dfp.loc[tr_mask, "y"].to_numpy(dtype=np.float64)
        beta, _, _, _ = np.linalg.lstsq(X_tr_aug, y_tr, rcond=None)
        yhat_tr = X_tr_aug @ beta
        r2 = float(1.0 - np.sum((y_tr - yhat_tr) ** 2) / np.sum((y_tr - y_tr.mean()) ** 2))

        med_pred_9 = float(np.median((beta[0] + X_9 @ beta[1:]) / 9.0))
        med_pred_12 = float(np.median((beta[0] + X_12 @ beta[1:]) / 12.0))
        E = med_pred_12 / med_pred_9

        y_obs_9 = dfp.loc[g9_mask, "y"].to_numpy(dtype=np.float64) / 9.0
        y_obs_12 = dfp.loc[g12_mask, "y"].to_numpy(dtype=np.float64) / 12.0
        R = float(np.median(y_obs_12) / np.median(y_obs_9))
        comp_checks[prop] = {
            "qm9_train_r2": r2,
            "qm9_n9_count": int(len(X_9)),
            "qm40_n12_count": int(len(X_12)),
            "qm9_n9_median_H_per_heavy": float(np.median(X_9[:, -1] / 9.0)),
            "qm40_n12_median_H_per_heavy": float(np.median(X_12[:, -1] / 12.0)),
            "observed_ratio_R": R,
            "expected_ratio_E": float(E),
            "R_over_E": float(R / E),
            "label_check_ratio": float(label_checks["unit_gate"][prop]["ratio"]),
        }

    return {
        "cleaned_total": int(len(mem)),
        "heavy_atom_range": [min_heavy, max_heavy],
        "n_heavy_le_9_count": n_le_9,
        "total_atom_incl_H_range": [int(tot_min), int(tot_max)],
        "composition_checks": comp_checks,
    }


def main() -> None:
    print("0/6 Loading exact raw QM9 & QM40 ground-truth tables...")
    qm9_truth, qm40_truth = load_raw_truth_maps()
    print(f"    Loaded QM9 ({len(qm9_truth)}) and QM40 ({len(qm40_truth)}) truth labels.")
    print("1/6 Reconciling run counts...")
    rc = compute_run_counts()
    print("2/6 Computing Table 1 (E-C)...")
    t1 = compute_table1_ec()
    print("3/6 Computing Table 2 (X4) + bootstrap CIs + Holm-corrected paired t-tests...")
    t2 = compute_table2_x4()
    print("4/6 Inspecting Table 3 (Gate 2)...")
    t3 = compute_table3_gate2()
    print("5/6 Computing Table 4 (X3 fixed-radius r=1/r=2 unseen %) & Table 5 (X5) & Fig 1 data...")
    t4 = compute_table4_x3(t2)
    t5, tf1, fig1 = compute_table5_x5_and_fig1(qm9_truth, qm40_truth)
    sec = compute_secondary_tables_std()
    print("6/6 Computing QM40 M19 comparability (alpha, cv, zpve R/E + atom ranges)...")
    m19 = compute_qm40_m19(qm9_truth, qm40_truth)

    payload = {
        "schema": "icml2027-revision-stats-v4",
        "run_counts": rc,
        "table1_ec": t1,
        "table2_x4": t2,
        "table3_gate2": t3,
        "table4_x3": t4,
        "table5_x5": t5,
        "table_f1_std": tf1,
        "secondary_std": sec,
        "qm40_m19": m19,
        "fig1_real_qm40_alpha": fig1,
    }
    out_p = ROOT / "results_table_inputs" / "revision_stats_v4.json"
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {out_p} ({out_p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
