#!/usr/bin/env python3
"""Exp A1: Element-Count (Explicit-H) Delta-Learning Residual Baseline on 4x RTX 4090.

Matches official ICML X4/X5-Qp Chemprop v2.2.4 hyperparameters identically:
  - 7 core size-extrapolation benchmarks:
      4 within-dataset size splits (@sizeood): qm9_alpha, qm9_cv, qm9_zpve, 10k_mr
      3 cross-source QM9->QM40 zero-shot transfers (@qm40qp): qm9_alpha, qm9_cv, qm9_zpve
  - Base linear model (fitted strictly on train; ridge alpha chosen strictly on val):
      Stoichiometry counts c(G) = [heavy element counts in train vocab, explicit total H count]
      Ridge(alpha in {1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100}, fit_intercept=True, solver='cholesky').
  - 4 neural residual readouts trained on residual target r = y - y_lin (5 seeds 0..4 each = 140 runs):
      delta_mean     : --aggregation mean
      delta_sum      : --aggregation sum
      delta_sumlinbn : --aggregation sum --ffn-num-layers 0 --batch-norm
      delta_addbn    : --aggregation addsum --ffn-num-layers 0 --batch-norm
  - Final prediction: y_hat = y_lin + r_hat (in original target units).
  - Resumable multi-GPU worker pool (2 concurrent jobs per GPU across 4 GPUs = 8 workers).

Usage:
  Smoke test (1 epoch, 1 run on GPU 0):
    python scripts/run_delta_learning_expa1.py --smoke
  Full 140-run multi-GPU launch:
    python scripts/run_delta_learning_expa1.py --gpus 0,1,2,3 --jobs-per-gpu 2
  Aggregate/summarize completed runs only:
    python scripts/run_delta_learning_expa1.py --summarize-only
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from scipy import stats
from sklearn.linear_model import Ridge

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
PYTHON_BIN = os.environ.get("BDSE_PYTHON", sys.executable)
RUN_ROOT = ROOT / "runs_icml" / "ExpA1_delta"
BASE_CACHE_DIR = RUN_ROOT / "_base_linear"

TASKS = [
    ("qm9_alpha", "sizeood"),
    ("qm9_cv", "sizeood"),
    ("qm9_zpve", "sizeood"),
    ("10k_mr", "sizeood"),
    ("qm9_alpha", "qm40qp"),
    ("qm9_cv", "qm40qp"),
    ("qm9_zpve", "qm40qp"),
]

READOUT_FLAGS = {
    "delta_mean": ["--aggregation", "mean"],
    "delta_sum": ["--aggregation", "sum"],
    "delta_sumlinbn": ["--aggregation", "sum", "--ffn-num-layers", "0", "--batch-norm"],
    "delta_addbn": ["--aggregation", "addsum", "--ffn-num-layers", "0", "--batch-norm"],
}

ALPHAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
GDB_COL = {"alpha": 6, "homo": 7, "gap": 9, "zpve": 11, "cv": 16}


def utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def rmse(y: np.ndarray, yp: np.ndarray) -> float:
    return float(np.sqrt(np.mean((yp - y) ** 2)))


def ols_slope(y: np.ndarray, yp: np.ndarray) -> float:
    yc = y - y.mean()
    d = float(np.dot(yc, yc))
    return float(np.dot(yc, yp - yp.mean()) / d) if d > 0 else float("nan")


def load_raw_truth_maps():
    sys.path.insert(0, str(ROOT / "scripts"))
    import qm40_targets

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


def stoichiometry_matrix(smiles_list: list[str], vocab: list[str]) -> np.ndarray:
    """Compute c(G) = [heavy_elem_counts in vocab..., total_explicit_H_count]."""
    idx_map = {el: i for i, el in enumerate(vocab)}
    X = np.zeros((len(smiles_list), len(vocab) + 1), dtype=np.float64)
    for row_i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        assert mol is not None, f"Invalid SMILES: {smi}"
        h_total = 0
        for atom in mol.GetAtoms():
            sym = atom.GetSymbol()
            if sym in idx_map:
                X[row_i, idx_map[sym]] += 1.0
            h_total += int(atom.GetTotalNumHs())
        X[row_i, -1] = float(h_total)
    return X


def prepare_base_linear_models() -> dict:
    """Fit explicit-H stoichiometry Ridge base model once per task (strictly train/val only)."""
    BASE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = BASE_CACHE_DIR / "base_linear_summary.json"
    # Reuse if all 7 cached task directories are complete
    all_ready = summary_path.is_file() and all(
        (BASE_CACHE_DIR / f"{t}@{s}" / "fit_train_val_resid.csv").is_file()
        and (BASE_CACHE_DIR / f"{t}@{s}" / "base_preds.npz").is_file()
        for t, s in TASKS
    )
    if all_ready:
        return json.loads(summary_path.read_text(encoding="utf-8"))

    print("Preparing explicit-H stoichiometry base Ridge models for all 7 tasks...", flush=True)
    qm9_truth, qm40_truth = load_raw_truth_maps()
    # Cache stoichiometry matrices by split family (QM9 @sizeood shares SMILES; QM9 @qm40qp shares SMILES)
    stoich_cache: dict[str, tuple[list[str], dict[str, np.ndarray]]] = {}
    summary = {}

    for task, split in TASKS:
        tk = f"{task}@{split}"
        tdir = BASE_CACHE_DIR / tk
        tdir.mkdir(parents=True, exist_ok=True)
        split_csv = ROOT / "data" / "splits" / f"{tk}.csv"
        df = pd.read_csv(split_csv, low_memory=False)
        df["source_row"] = np.arange(len(df), dtype=int)

        # Build stoichiometry once per unique split SMILES list
        cache_key = f"{'qm9' if task.startswith('qm9_') else task}@{split}"
        if cache_key not in stoich_cache:
            tr_smiles = df[df["split"] == "train"]["smiles"].tolist()
            vocab = sorted({a.GetSymbol() for s in tr_smiles for a in Chem.MolFromSmiles(s).GetAtoms() if a.GetSymbol() != "H"})
            mats = {}
            for part in ("train", "val", "id", "ood"):
                mats[part] = stoichiometry_matrix(df[df["split"] == part]["smiles"].tolist(), vocab)
            stoich_cache[cache_key] = (vocab, mats)
        vocab, mats = stoich_cache[cache_key]

        # Fit strictly on train, choose alpha strictly on val (no id/ood labels touched!)
        tr_sub = df[df["split"] == "train"].reset_index(drop=True)
        val_sub = df[df["split"] == "val"].reset_index(drop=True)
        id_sub = df[df["split"] == "id"].reset_index(drop=True)
        ood_sub = df[df["split"] == "ood"].reset_index(drop=True)

        y_tr = tr_sub["y"].to_numpy(dtype=np.float64)
        y_val = val_sub["y"].to_numpy(dtype=np.float64)
        assert np.isfinite(y_tr).all() and np.isfinite(y_val).all()

        best_alpha, best_val, best_model = None, float("inf"), None
        grid = []
        for alpha in ALPHAS:
            reg = Ridge(alpha=alpha, fit_intercept=True, solver="cholesky").fit(mats["train"], y_tr)
            vr = rmse(y_val, reg.predict(mats["val"]))
            grid.append({"alpha": float(alpha), "val_rmse": vr})
            if vr < best_val:
                best_val = vr
                best_alpha = float(alpha)
                best_model = reg

        base_tr = best_model.predict(mats["train"])
        base_val = best_model.predict(mats["val"])
        base_id = best_model.predict(mats["id"])
        base_ood = best_model.predict(mats["ood"])

        # Write residual training fixture fit_train_val_resid.csv (exact Chemprop format)
        resid_tr = y_tr - base_tr
        resid_val = y_val - base_val
        fit_df = pd.DataFrame({
            "smiles": tr_sub["smiles"].tolist() + val_sub["smiles"].tolist(),
            "y": np.concatenate([resid_tr, resid_val]),
            "split": ["train"] * len(tr_sub) + ["val"] * len(val_sub),
        })
        fit_df.to_csv(tdir / "fit_train_val_resid.csv", index=False)

        # Write strictly label-free prediction CSVs
        id_sub[["source_row", "smiles"]].to_csv(tdir / "id_smiles_only.csv", index=False)
        ood_sub[["source_row", "smiles"]].to_csv(tdir / "ood_smiles_only.csv", index=False)

        np.savez(
            tdir / "base_preds.npz",
            base_tr=base_tr,
            base_val=base_val,
            base_id=base_id,
            base_ood=base_ood,
            id_source_row=id_sub["source_row"].to_numpy(dtype=int),
            ood_source_row=ood_sub["source_row"].to_numpy(dtype=int),
        )

        # Evaluate standalone base linear model on true id/ood labels for reference
        df_true = fill_x5_truth(df, task.removeprefix("qm9_"), qm9_truth, qm40_truth) if split == "qm40qp" else df
        y_id_true = df_true[df_true["split"] == "id"]["y"].to_numpy(dtype=np.float64)
        y_ood_true = df_true[df_true["split"] == "ood"]["y"].to_numpy(dtype=np.float64)

        info = {
            "task": task,
            "split": split,
            "vocab": vocab + ["H"],
            "best_alpha": best_alpha,
            "val_rmse": best_val,
            "resid_tr_std": float(np.std(resid_tr)),
            "y_tr_std": float(np.std(y_tr)),
            "base_id_rmse": rmse(y_id_true, base_id),
            "base_ood_rmse": rmse(y_ood_true, base_ood),
            "base_ood_slope": ols_slope(y_ood_true, base_ood),
            "coef": [float(c) for c in best_model.coef_],
            "intercept": float(best_model.intercept_),
            "grid": grid,
        }
        summary[tk] = info
        print(
            f"  [BASE {tk}] alpha={best_alpha:g} | base_ID={info['base_id_rmse']:.4g} | "
            f"base_OOD={info['base_ood_rmse']:.4g} (slope={info['base_ood_slope']:.3f}) | "
            f"resid_std/y_std={info['resid_tr_std']/info['y_tr_std']:.3f}",
            flush=True,
        )

    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_single_job(task: str, split: str, readout: str, seed: int, gpu_id: int, epochs: int = 100, warmup: int = 2) -> dict:
    """Train one Chemprop v2.2.4 residual model and reconstruct y_hat = y_lin + r_hat."""
    tk = f"{task}@{split}"
    out_dir = RUN_ROOT / tk / readout / f"seed{seed}"
    metrics_path = out_dir / "metrics.json"
    if metrics_path.is_file():
        try:
            prev = json.loads(metrics_path.read_text(encoding="utf-8"))
            if prev.get("status") == "complete" and prev.get("epochs") == epochs:
                return prev
        except Exception:
            pass

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    caches = {}
    for var, child in (
        ("TMPDIR", "tmp"),
        ("XDG_CACHE_HOME", "cache"),
        ("MPLCONFIGDIR", "mpl"),
        ("TORCH_HOME", "torch"),
        ("CUDA_CACHE_PATH", "cuda-cache"),
        ("TRITON_CACHE_DIR", "triton"),
    ):
        p = out_dir / child
        p.mkdir(exist_ok=True)
        caches[var] = str(p)

    env = dict(
        os.environ,
        **caches,
        CUDA_VISIBLE_DEVICES=str(gpu_id),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="2",
    )

    tdir = BASE_CACHE_DIR / tk
    fit_csv = tdir / "fit_train_val_resid.csv"
    id_smi = tdir / "id_smiles_only.csv"
    ood_smi = tdir / "ood_smiles_only.csv"
    cp_dir = out_dir / "chemprop"
    log_path = out_dir / "train.log"

    t0 = time.time()
    started = utc()
    train_cmd = [
        PYTHON_BIN,
        str(ROOT / "scripts" / "chemprop_plug.py"),
        "train",
        "--data-path", str(fit_csv),
        "-s", "smiles",
        "--target-columns", "y",
        "--task-type", "regression",
        "--splits-column", "split",
        "--epochs", str(epochs),
        "--warmup-epochs", str(warmup),
        "--pytorch-seed", str(seed),
        "--data-seed", "0",
        "--batch-size", "64",
        "--num-workers", "0",
        "--accelerator", "gpu",
        "--devices", "1",
        "--save-dir", str(cp_dir),
        *READOUT_FLAGS[readout],
    ]

    with log_path.open("w", encoding="utf-8") as lf:
        lf.write(f"# CMD: {' '.join(train_cmd)}\n# GPU: {gpu_id} START: {started}\n\n")
        lf.flush()
        p_tr = subprocess.run(train_cmd, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT)
        if p_tr.returncode != 0:
            raise RuntimeError(f"Train failed ({p_tr.returncode}) for {tk}/{readout}/seed{seed}; see {log_path}")

        best_ckpt = cp_dir / "model_0" / "best.pt"
        if not best_ckpt.is_file():
            raise RuntimeError(f"Missing best.pt for {tk}/{readout}/seed{seed}")

        for part, smi_csv in (("id", id_smi), ("ood", ood_smi)):
            raw_pred = out_dir / f"{part}_resid_preds.csv"
            pred_cmd = [
                PYTHON_BIN,
                str(ROOT / "scripts" / "chemprop_plug.py"),
                "predict",
                "--test-path", str(smi_csv),
                "--model-paths", str(best_ckpt),
                "--preds-path", str(raw_pred),
                "-s", "smiles",
                "--num-workers", "0",
                "--accelerator", "gpu",
                "--devices", "1",
            ]
            lf.write(f"\n# PREDICT {part}: {' '.join(pred_cmd)}\n")
            lf.flush()
            p_pr = subprocess.run(pred_cmd, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT)
            if p_pr.returncode != 0 or not raw_pred.is_file():
                raise RuntimeError(f"Predict {part} failed ({p_pr.returncode}) for {tk}/{readout}/seed{seed}")

    # Reconstruct full prediction y_hat = base_lin + resid_hat
    npz = np.load(tdir / "base_preds.npz")
    for part in ("id", "ood"):
        r_df = pd.read_csv(out_dir / f"{part}_resid_preds.csv")
        base_arr = npz[f"base_{part}"]
        assert len(r_df) == len(base_arr), f"Row mismatch on {part}: {len(r_df)} vs {len(base_arr)}"
        y_hat = base_arr + r_df["y"].to_numpy(dtype=np.float64)
        assert np.isfinite(y_hat).all(), f"Non-finite reconstructed prediction on {part}"
        out_df = pd.DataFrame({
            "source_row": r_df["source_row"].to_numpy(dtype=int),
            "smiles": r_df["smiles"].tolist(),
            "y": y_hat,
            "y_base": base_arr,
            "y_resid": r_df["y"].to_numpy(dtype=np.float64),
        })
        out_df.to_csv(out_dir / f"{part}_preds.csv", index=False)

    elapsed = time.time() - t0
    meta = {
        "schema": "icml2027-expa1-delta-v5",
        "task": task,
        "split": split,
        "readout": readout,
        "seed": seed,
        "gpu": gpu_id,
        "epochs": epochs,
        "warmup_epochs": warmup,
        "started_utc": started,
        "finished_utc": utc(),
        "elapsed_sec": round(elapsed, 1),
        "status": "complete",
    }
    metrics_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def summarize_results(seeds: list[int] = [0, 1, 2, 3, 4]) -> dict:
    """Aggregate completed Exp A1 runs vs original non-delta runs and write locked JSON."""
    base_summary = json.loads((BASE_CACHE_DIR / "base_linear_summary.json").read_text(encoding="utf-8"))
    qm9_truth, qm40_truth = load_raw_truth_maps()
    out = {"schema": "icml2027-expa1-delta-summary-v5", "generated_utc": utc(), "tasks": {}}

    print("\n=== Exp A1 Delta-Learning Summary ===", flush=True)
    for task, split in TASKS:
        tk = f"{task}@{split}"
        df = pd.read_csv(ROOT / "data" / "splits" / f"{tk}.csv", low_memory=False)
        if split == "qm40qp":
            df = fill_x5_truth(df, task.removeprefix("qm9_"), qm9_truth, qm40_truth)
        y_id = df[df["split"] == "id"]["y"].to_numpy(dtype=np.float64)
        y_ood = df[df["split"] == "ood"]["y"].to_numpy(dtype=np.float64)

        t_res = {"base_elem_H_ridge": base_summary[tk], "readouts": {}}
        for rd in READOUT_FLAGS:
            id_rmses, ood_rmses, ood_slopes = [], [], []
            for s in seeds:
                pdir = RUN_ROOT / tk / rd / f"seed{s}"
                if not (pdir / "metrics.json").is_file():
                    continue
                m = json.loads((pdir / "metrics.json").read_text(encoding="utf-8"))
                if m.get("status") != "complete" or m.get("epochs", 100) < 100:
                    continue
                yp_id = pd.read_csv(pdir / "id_preds.csv")["y"].to_numpy(dtype=np.float64)
                yp_ood = pd.read_csv(pdir / "ood_preds.csv")["y"].to_numpy(dtype=np.float64)
                id_rmses.append(rmse(y_id, yp_id))
                ood_rmses.append(rmse(y_ood, yp_ood))
                ood_slopes.append(ols_slope(y_ood, yp_ood))
            if ood_rmses:
                arr_id = np.asarray(id_rmses)
                arr_ood = np.asarray(ood_rmses)
                arr_sl = np.asarray(ood_slopes)
                t_res["readouts"][rd] = {
                    "n_seeds": len(ood_rmses),
                    "id_rmse_mean": float(arr_id.mean()),
                    "id_rmse_std": float(arr_id.std(ddof=1)) if len(arr_id) > 1 else 0.0,
                    "ood_rmse_mean": float(arr_ood.mean()),
                    "ood_rmse_std": float(arr_ood.std(ddof=1)) if len(arr_ood) > 1 else 0.0,
                    "ood_slope_mean": float(arr_sl.mean()),
                    "ood_slope_std": float(arr_sl.std(ddof=1)) if len(arr_sl) > 1 else 0.0,
                    "id_values": [float(v) for v in arr_id],
                    "ood_values": [float(v) for v in arr_ood],
                    "slope_values": [float(v) for v in arr_sl],
                }
        out["tasks"][tk] = t_res
        parts = [f"base={base_summary[tk]['base_ood_rmse']:.4g}"]
        for rd in READOUT_FLAGS:
            if rd in t_res["readouts"]:
                r = t_res["readouts"][rd]
                parts.append(f"{rd}={r['ood_rmse_mean']:.4g}±{r['ood_rmse_std']:.2g}(n={r['n_seeds']},sl={r['ood_slope_mean']:.2f})")
        print(f"  {tk:18s} | " + " | ".join(parts), flush=True)

    out_p = ROOT / "results_table_inputs" / "delta_learning_expa1_v5.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {out_p}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0,1,2,3", help="Comma-separated GPU IDs")
    ap.add_argument("--jobs-per-gpu", type=int, default=2)
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--smoke", action="store_true", help="Run 1-epoch smoke test on 10k_mr@sizeood delta_mean seed0")
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()

    prepare_base_linear_models()
    if args.summarize_only:
        summarize_results([int(x) for x in args.seeds.split(",")])
        return

    if args.smoke:
        print("Running 2-epoch smoke test on GPU 1 (10k_mr@sizeood, delta_mean, seed0)...", flush=True)
        meta = run_single_job("10k_mr", "sizeood", "delta_mean", 0, gpu_id=1, epochs=2, warmup=1)
        print("SMOKE OK:", json.dumps(meta), flush=True)
        # Clean smoke directory so formal 100-epoch run starts cleanly
        shutil.rmtree(RUN_ROOT / "10k_mr@sizeood" / "delta_mean" / "seed0")
        return

    gpus = [int(x) for x in args.gpus.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")]

    # Schedule fast @sizeood tasks first so we get early signal within ~1 hour, then @qm40qp
    jobs = []
    for task, split in TASKS:
        for rd in ("delta_mean", "delta_sum", "delta_sumlinbn", "delta_addbn"):
            for s in seeds:
                jobs.append((task, split, rd, s))

    q: queue.Queue = queue.Queue()
    for j in jobs:
        q.put(j)

    lock = threading.Lock()
    stats_ct = {"done": 0, "skipped": 0, "failed": 0, "total": len(jobs)}
    t_start = time.time()

    def worker(gpu_id: int, slot: int):
        while True:
            try:
                task, split, rd, s = q.get_nowait()
            except queue.Empty:
                return
            tk = f"{task}@{split}"
            mpath = RUN_ROOT / tk / rd / f"seed{s}" / "metrics.json"
            already = mpath.is_file() and json.loads(mpath.read_text()).get("status") == "complete"
            try:
                meta = run_single_job(task, split, rd, s, gpu_id=gpu_id, epochs=100, warmup=2)
                with lock:
                    if already:
                        stats_ct["skipped"] += 1
                    else:
                        stats_ct["done"] += 1
                    finished = stats_ct["done"] + stats_ct["skipped"]
                    print(
                        f"[{utc()}] GPU{gpu_id}.{slot} OK ({finished}/{stats_ct['total']}, fail={stats_ct['failed']}) "
                        f"{tk} {rd} s{s} ({meta['elapsed_sec']}s)",
                        flush=True,
                    )
            except Exception as e:
                with lock:
                    stats_ct["failed"] += 1
                    print(f"[{utc()}] GPU{gpu_id}.{slot} FAIL {tk} {rd} s{s}: {e}", flush=True)
            finally:
                q.task_done()

    print(f"Launching {len(jobs)} Exp A1 jobs across GPUs {gpus} ({args.jobs_per_gpu} jobs/GPU = {len(gpus)*args.jobs_per_gpu} workers)...", flush=True)
    threads = []
    for g in gpus:
        for slot in range(args.jobs_per_gpu):
            th = threading.Thread(target=worker, args=(g, slot), daemon=True)
            th.start()
            threads.append(th)

    for th in threads:
        th.join()

    print(f"\nAll workers finished in {(time.time() - t_start)/60:.1f} min: {stats_ct}", flush=True)
    summarize_results(seeds)


if __name__ == "__main__":
    main()
