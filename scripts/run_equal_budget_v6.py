#!/usr/bin/env python3
"""EXP-V6-T3: Equal-Budget 8-Config Validation Tuning for Homogeneous Readouts (Fair vs Exp A2).

Uses the EXACT Gate 2 8-configuration grid and two-stage protocol from run_per_atom_expa2.py:
  - Stage 1: seed 0 across all 8 configs x 7 core tasks; winning config selected strictly on val RMSE.
  - Stage 2: seeds 1..4 for winning config per task (5 seeds total, seed 0 reused).

Supported variants:
  - sum_bn_linear     : --aggregation sum --ffn-num-layers 0 --batch-norm
  - sum_linear_nobias : --aggregation sum --ffn-num-layers 0  (+ EXPC2_ZERO_INTERCEPT=1)
  - bias_free_sum_mlp : --aggregation sum --ffn-num-layers 1  (+ EXPV6_BIAS_FREE_MLP=1)

Usage:
  Smoke:
    python scripts/run_equal_budget_v6.py --smoke
  Full launch (start with sum_bn_linear,sum_linear_nobias; add bias_free_sum_mlp if T1 passes):
    python scripts/run_equal_budget_v6.py --variants sum_bn_linear,sum_linear_nobias --gpus 0,1,2,3 --jobs-per-gpu 2
  Summarize only:
    python scripts/run_equal_budget_v6.py --variants sum_bn_linear,sum_linear_nobias --summarize-only

Outputs: results_table_inputs/equal_budget_v6.json
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_delta_learning_expa1 import (  # noqa: E402
    PYTHON_BIN,
    TASKS,
    fill_x5_truth,
    load_raw_truth_maps,
    ols_slope,
    rmse,
    utc,
)
from run_per_atom_expa2 import GATE2_CFGS  # noqa: E402

RUN_ROOT = ROOT / "runs_icml" / "ExpV6_equal_budget"
FIXTURE_DIR = RUN_ROOT / "_fixtures"

VARIANT_SPEC = {
    "sum_bn_linear": (["--aggregation", "sum", "--ffn-num-layers", "0", "--batch-norm"], {}),
    "sum_linear_nobias": (["--aggregation", "sum", "--ffn-num-layers", "0"], {"EXPC2_ZERO_INTERCEPT": "1"}),
    "bias_free_sum_mlp": (["--aggregation", "sum", "--ffn-num-layers", "1"], {"EXPV6_BIAS_FREE_MLP": "1"}),
}


def prepare_fixtures() -> None:
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    for task, split in TASKS:
        tk = f"{task}@{split}"
        tdir = FIXTURE_DIR / tk
        if (tdir / "fit_train_val.csv").is_file() and (tdir / "val_smiles_only.csv").is_file():
            continue
        tdir.mkdir(parents=True, exist_ok=True)
        df = pd.read_csv(ROOT / "data" / "splits" / f"{tk}.csv", low_memory=False)
        df["source_row"] = np.arange(len(df), dtype=int)
        tr = df[df["split"] == "train"].reset_index(drop=True)
        val = df[df["split"] == "val"].reset_index(drop=True)
        fit_df = pd.DataFrame({
            "smiles": tr["smiles"].tolist() + val["smiles"].tolist(),
            "y": np.concatenate([tr["y"].to_numpy(dtype=np.float64), val["y"].to_numpy(dtype=np.float64)]),
            "split": ["train"] * len(tr) + ["val"] * len(val),
        })
        assert np.isfinite(fit_df["y"].to_numpy()).all()
        fit_df.to_csv(tdir / "fit_train_val.csv", index=False)
        val[["source_row", "smiles"]].to_csv(tdir / "val_smiles_only.csv", index=False)
        df[df["split"] == "id"][["source_row", "smiles"]].to_csv(tdir / "id_smiles_only.csv", index=False)
        df[df["split"] == "ood"][["source_row", "smiles"]].to_csv(tdir / "ood_smiles_only.csv", index=False)
        np.save(tdir / "y_val.npy", val["y"].to_numpy(dtype=np.float64))


def run_single_job(task: str, split: str, variant: str, cfg_id: int, seed: int, gpu_id: int, epochs: int = 100, warmup: int = 2) -> dict:
    tk = f"{task}@{split}"
    out_dir = RUN_ROOT / tk / variant / f"cfg{cfg_id}" / f"seed{seed}"
    mpath = out_dir / "metrics.json"
    if mpath.is_file():
        try:
            prev = json.loads(mpath.read_text(encoding="utf-8"))
            if prev.get("status") == "complete" and prev.get("epochs") == epochs:
                return prev
        except Exception:
            pass

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    caches = {}
    for var, child in (
        ("TMPDIR", "tmp"), ("XDG_CACHE_HOME", "cache"), ("MPLCONFIGDIR", "mpl"),
        ("TORCH_HOME", "torch"), ("CUDA_CACHE_PATH", "cuda-cache"), ("TRITON_CACHE_DIR", "triton"),
    ):
        p = out_dir / child
        p.mkdir(exist_ok=True)
        caches[var] = str(p)

    flags, extra_env = VARIANT_SPEC[variant]
    lr, hid, dep, drop, bs = GATE2_CFGS[cfg_id]
    lr10 = lr / 10.0

    env = dict(
        os.environ,
        **caches,
        **extra_env,
        CUDA_VISIBLE_DEVICES=str(gpu_id),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="2",
    )

    tdir = FIXTURE_DIR / tk
    cp_dir = out_dir / "chemprop"
    log_path = out_dir / "train.log"

    t0 = time.time()
    started = utc()
    train_cmd = [
        PYTHON_BIN,
        str(ROOT / "scripts" / "exp_v6_biasfree_plug.py"),
        "train",
        "--data-path", str(tdir / "fit_train_val.csv"),
        "-s", "smiles",
        "--target-columns", "y",
        "--task-type", "regression",
        "--splits-column", "split",
        "--max-lr", f"{lr:g}",
        "--init-lr", f"{lr10:g}",
        "--final-lr", f"{lr10:g}",
        "--message-hidden-dim", str(hid),
        "--ffn-hidden-dim", str(hid),
        "--depth", str(dep),
        "--dropout", str(drop),
        "--batch-size", str(bs),
        "--epochs", str(epochs),
        "--warmup-epochs", str(warmup),
        "--pytorch-seed", str(seed),
        "--data-seed", "0",
        "--num-workers", "0",
        "--accelerator", "gpu",
        "--devices", "1",
        "--save-dir", str(cp_dir),
        *flags,
    ]

    with log_path.open("w", encoding="utf-8") as lf:
        lf.write(f"# CMD: {' '.join(train_cmd)}\n# GPU: {gpu_id} START: {started}\n\n")
        lf.flush()
        p_tr = subprocess.run(train_cmd, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT)
        if p_tr.returncode != 0:
            raise RuntimeError(f"Train failed ({p_tr.returncode}) for {tk}/{variant}/cfg{cfg_id}/seed{seed}")

        best_ckpt = cp_dir / "model_0" / "best.pt"
        if not best_ckpt.is_file():
            raise RuntimeError(f"Missing best.pt for {tk}/{variant}/cfg{cfg_id}/seed{seed}")

        for part in ("val", "id", "ood"):
            pred_csv = out_dir / f"{part}_preds.csv"
            pred_cmd = [
                PYTHON_BIN,
                str(ROOT / "scripts" / "exp_v6_biasfree_plug.py"),
                "predict",
                "--test-path", str(tdir / f"{part}_smiles_only.csv"),
                "--model-paths", str(best_ckpt),
                "--preds-path", str(pred_csv),
                "-s", "smiles",
                "--num-workers", "0",
                "--accelerator", "gpu",
                "--devices", "1",
            ]
            lf.write(f"\n# PREDICT {part}: {' '.join(pred_cmd)}\n")
            lf.flush()
            p_pr = subprocess.run(pred_cmd, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT)
            if p_pr.returncode != 0 or not pred_csv.is_file():
                raise RuntimeError(f"Predict {part} failed for {tk}/{variant}/cfg{cfg_id}/seed{seed}")

    y_val = np.load(tdir / "y_val.npy")
    yp_val = pd.read_csv(out_dir / "val_preds.csv")["y"].to_numpy(dtype=np.float64)
    val_rmse = rmse(y_val, yp_val)

    meta = {
        "schema": "icml2027-expv6-t3-equal-budget",
        "task": task,
        "split": split,
        "variant": variant,
        "cfg_id": cfg_id,
        "cfg": {"lr": lr, "hidden_dim": hid, "depth": dep, "dropout": drop, "batch_size": bs},
        "seed": seed,
        "gpu": gpu_id,
        "epochs": epochs,
        "val_rmse": val_rmse,
        "started_utc": started,
        "finished_utc": utc(),
        "elapsed_sec": round(time.time() - t0, 1),
        "status": "complete",
    }
    mpath.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def run_job_pool(jobs: list[tuple[str, str, str, int, int]], gpus: list[int], jobs_per_gpu: int, tag: str) -> None:
    q: queue.Queue = queue.Queue()
    for j in jobs:
        q.put(j)
    lock = threading.Lock()
    ct = {"done": 0, "skipped": 0, "failed": 0, "total": len(jobs)}
    t0 = time.time()

    def worker(gpu_id: int, slot: int):
        while True:
            try:
                t, sp, var, cfg_id, s = q.get_nowait()
            except queue.Empty:
                return
            tk = f"{t}@{sp}"
            mp = RUN_ROOT / tk / var / f"cfg{cfg_id}" / f"seed{s}" / "metrics.json"
            already = mp.is_file() and json.loads(mp.read_text()).get("status") == "complete"
            try:
                meta = run_single_job(t, sp, var, cfg_id, s, gpu_id=gpu_id, epochs=100, warmup=2)
                with lock:
                    ct["skipped" if already else "done"] += 1
                    fin = ct["done"] + ct["skipped"]
                    print(
                        f"[{utc()}] {tag} GPU{gpu_id}.{slot} OK ({fin}/{ct['total']}, fail={ct['failed']}) "
                        f"{tk} {var} cfg{cfg_id} s{s} val={meta['val_rmse']:.4g} ({meta['elapsed_sec']}s)",
                        flush=True,
                    )
            except Exception as e:
                with lock:
                    ct["failed"] += 1
                    print(f"[{utc()}] {tag} GPU{gpu_id}.{slot} FAIL {tk} {var} cfg{cfg_id} s{s}: {e}", flush=True)
            finally:
                q.task_done()

    threads = [threading.Thread(target=worker, args=(g, sl), daemon=True) for g in gpus for sl in range(jobs_per_gpu)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    print(f"\n{tag} finished in {(time.time() - t0)/60:.1f} min: {ct}", flush=True)


def select_best_cfgs(variants: list[str]) -> dict[tuple[str, str], dict]:
    selected = {}
    for task, split in TASKS:
        tk = f"{task}@{split}"
        for var in variants:
            grid = []
            for cid in range(len(GATE2_CFGS)):
                mp = RUN_ROOT / tk / var / f"cfg{cid}" / "seed0" / "metrics.json"
                if mp.is_file():
                    m = json.loads(mp.read_text(encoding="utf-8"))
                    if m.get("status") == "complete" and m.get("epochs", 100) >= 100:
                        grid.append({"cfg_id": cid, "val_rmse": float(m["val_rmse"])})
            if grid:
                best = min(grid, key=lambda x: x["val_rmse"])
                selected[(tk, var)] = {"best_cfg": best["cfg_id"], "best_val_rmse": best["val_rmse"], "grid": grid}
    return selected


def summarize_results(variants: list[str]) -> dict:
    qm9_truth, qm40_truth = load_raw_truth_maps()
    selected = select_best_cfgs(variants)
    out = {"schema": "icml2027-expv6-t3-equal-budget-summary", "generated_utc": utc(), "tasks": {}}
    print("\n=== EXP-V6-T3 Equal-Budget 8-Config Tuned Summary ===", flush=True)
    for task, split in TASKS:
        tk = f"{task}@{split}"
        df = pd.read_csv(ROOT / "data" / "splits" / f"{tk}.csv", low_memory=False)
        if split == "qm40qp":
            df = fill_x5_truth(df, task.removeprefix("qm9_"), qm9_truth, qm40_truth)
        y_id = df[df["split"] == "id"]["y"].to_numpy(dtype=np.float64)
        y_ood = df[df["split"] == "ood"]["y"].to_numpy(dtype=np.float64)

        out["tasks"][tk] = {}
        parts = []
        for var in variants:
            if (tk, var) not in selected:
                continue
            sel = selected[(tk, var)]
            cid = sel["best_cfg"]
            id_v, ood_v, sl_v = [], [], []
            for s in range(5):
                pdir = RUN_ROOT / tk / var / f"cfg{cid}" / f"seed{s}"
                if not (pdir / "metrics.json").is_file():
                    continue
                m = json.loads((pdir / "metrics.json").read_text(encoding="utf-8"))
                if m.get("status") != "complete" or m.get("epochs", 100) < 100:
                    continue
                yp_id = pd.read_csv(pdir / "id_preds.csv")["y"].to_numpy(dtype=np.float64)
                yp_ood = pd.read_csv(pdir / "ood_preds.csv")["y"].to_numpy(dtype=np.float64)
                id_v.append(rmse(y_id, yp_id))
                ood_v.append(rmse(y_ood, yp_ood))
                sl_v.append(ols_slope(y_ood, yp_ood))
            if ood_v:
                rec = {
                    "selection": sel,
                    "n_seeds": len(ood_v),
                    "id_rmse_mean": float(np.mean(id_v)),
                    "id_rmse_std": float(np.std(id_v, ddof=1)) if len(id_v) > 1 else 0.0,
                    "ood_rmse_mean": float(np.mean(ood_v)),
                    "ood_rmse_std": float(np.std(ood_v, ddof=1)) if len(ood_v) > 1 else 0.0,
                    "ood_slope_mean": float(np.mean(sl_v)),
                    "ood_slope_std": float(np.std(sl_v, ddof=1)) if len(sl_v) > 1 else 0.0,
                    "id_values": id_v,
                    "ood_values": ood_v,
                    "slope_values": sl_v,
                }
                out["tasks"][tk][var] = rec
                parts.append(f"{var}(c{cid})={rec['ood_rmse_mean']:.4g}±{rec['ood_rmse_std']:.2g}(ID={rec['id_rmse_mean']:.3g},n={rec['n_seeds']})")
        print(f"  {tk:18s} | " + " | ".join(parts), flush=True)

    out_p = ROOT / "results_table_inputs" / "equal_budget_v6.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {out_p}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0,1,2,3")
    ap.add_argument("--jobs-per-gpu", type=int, default=2)
    ap.add_argument("--variants", default="sum_bn_linear,sum_linear_nobias")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    for v in variants:
        assert v in VARIANT_SPEC, f"Unknown variant {v}"

    prepare_fixtures()
    if args.summarize_only:
        summarize_results(variants)
        return

    if args.smoke:
        for v in variants[:1]:
            print(f"EXP-V6-T3 smoke: 10k_mr@sizeood {v} cfg0 seed0 (2 epochs)...", flush=True)
            meta = run_single_job("10k_mr", "sizeood", v, 0, 0, gpu_id=0, epochs=2, warmup=1)
            print("  SMOKE OK:", json.dumps(meta), flush=True)
            shutil.rmtree(RUN_ROOT / "10k_mr@sizeood" / v / "cfg0" / "seed0")
        return

    gpus = [int(x) for x in args.gpus.split(",")]

    # Stage 1: seed 0 across all 8 configs x 7 tasks x variants
    s1_jobs = [(t, sp, var, cid, 0) for t, sp in TASKS for var in variants for cid in range(len(GATE2_CFGS))]
    print(f"Stage 1: {len(s1_jobs)} grid-selection jobs across GPUs {gpus}...", flush=True)
    run_job_pool(s1_jobs, gpus, args.jobs_per_gpu, "T3-S1")

    # Stage 2: seeds 1..4 for winning config per (task, variant)
    selected = select_best_cfgs(variants)
    s2_jobs = []
    for t, sp in TASKS:
        tk = f"{t}@{sp}"
        for var in variants:
            if (tk, var) in selected:
                cid = selected[(tk, var)]["best_cfg"]
                for s in (1, 2, 3, 4):
                    s2_jobs.append((t, sp, var, cid, s))
    print(f"Stage 2: {len(s2_jobs)} 5-seed replication jobs across GPUs {gpus}...", flush=True)
    run_job_pool(s2_jobs, gpus, args.jobs_per_gpu, "T3-S2")

    summarize_results(variants)


if __name__ == "__main__":
    main()
