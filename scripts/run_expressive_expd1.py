#!/usr/bin/env python3
"""Exp D1: Equal-Budget Tuned Expressive Pooling (max, 4-head PMA, multi-agg) with 5 Seeds.

Closes the seed-count and tuning-budget gap in Appendix Table D.2 (previously 3 seeds, default
hyperparameters) on all 4 additive within-dataset size splits (@sizeood):
  qm9_alpha@sizeood, qm9_cv@sizeood, qm9_zpve@sizeood, 10k_mr@sizeood
using the exact Gate 2 8-config hyperparameter grid:
  - Stage 1 (96 runs): seed 0 x 8 Gate 2 configs x 3 readouts (cp_max, cp_pma, cp_multiagg) x 4 tasks.
    Best config per (task, readout) selected strictly by validation RMSE.
  - Stage 2 (48 runs): seeds 1..4 for each winning config (reusing seed 0 -> full 5 seeds).

Total: 144 fast @sizeood runs (~2-2.5 hours on 4x RTX 4090).
Outputs: results_table_inputs/expressive_tuned_expd1_v5.json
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
from run_delta_learning_expa1 import PYTHON_BIN, ols_slope, rmse, utc  # noqa: E402
from run_per_atom_expa2 import GATE2_CFGS  # noqa: E402

RUN_ROOT = ROOT / "runs_icml" / "ExpD1_expressive"
FIXTURE_DIR = RUN_ROOT / "_fixtures"

SIZE_TASKS = [
    ("qm9_alpha", "sizeood"),
    ("qm9_cv", "sizeood"),
    ("qm9_zpve", "sizeood"),
    ("10k_mr", "sizeood"),
]
READOUTS = ("cp_max", "cp_pma", "cp_multiagg")


def prepare_fixtures() -> None:
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    for task, split in SIZE_TASKS:
        tk = f"{task}@{split}"
        tdir = FIXTURE_DIR / tk
        if (tdir / "fit_train_val.csv").is_file() and (tdir / "val_smiles_only.csv").is_file():
            continue
        tdir.mkdir(parents=True, exist_ok=True)
        df = pd.read_csv(ROOT / "data" / "splits" / f"{tk}.csv", low_memory=False)
        df["source_row"] = np.arange(len(df), dtype=int)
        tr = df[df["split"] == "train"]
        val = df[df["split"] == "val"]
        pd.DataFrame({
            "smiles": tr["smiles"].tolist() + val["smiles"].tolist(),
            "y": np.concatenate([tr["y"].to_numpy(dtype=np.float64), val["y"].to_numpy(dtype=np.float64)]),
            "split": ["train"] * len(tr) + ["val"] * len(val),
        }).to_csv(tdir / "fit_train_val.csv", index=False)
        for sp in ("val", "id", "ood"):
            df[df["split"] == sp][["source_row", "smiles"]].to_csv(tdir / f"{sp}_smiles_only.csv", index=False)
        np.save(tdir / "y_val.npy", val["y"].to_numpy(dtype=np.float64))


def run_single_job(task: str, split: str, readout: str, cfg_id: int, seed: int, gpu_id: int, epochs: int = 100, warmup: int = 2) -> dict:
    tk = f"{task}@{split}"
    out_dir = RUN_ROOT / tk / readout / f"cfg{cfg_id}" / f"seed{seed}"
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

    lr, hid, dep, drop, bs = GATE2_CFGS[cfg_id]
    lr10 = lr / 10.0

    env = dict(
        os.environ,
        **caches,
        EXPD1_KIND=readout,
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
        str(ROOT / "scripts" / "expd1_plug.py"),
        "train",
        "--data-path", str(tdir / "fit_train_val.csv"),
        "-s", "smiles",
        "--target-columns", "y",
        "--task-type", "regression",
        "--splits-column", "split",
        "--aggregation", "sum",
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
    ]

    with log_path.open("w", encoding="utf-8") as lf:
        lf.write(f"# CMD: {' '.join(train_cmd)}\n# GPU: {gpu_id} START: {started}\n\n")
        lf.flush()
        p_tr = subprocess.run(train_cmd, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT)
        if p_tr.returncode != 0:
            raise RuntimeError(f"Train failed ({p_tr.returncode}) for {tk}/{readout}/cfg{cfg_id}/seed{seed}; see {log_path}")

        best_ckpt = cp_dir / "model_0" / "best.pt"
        if not best_ckpt.is_file():
            raise RuntimeError(f"Missing best.pt for {tk}/{readout}/cfg{cfg_id}/seed{seed}")

        for sp in ("val", "id", "ood"):
            pred_csv = out_dir / f"{sp}_preds.csv"
            pred_cmd = [
                PYTHON_BIN,
                str(ROOT / "scripts" / "expd1_plug.py"),
                "predict",
                "--test-path", str(tdir / f"{sp}_smiles_only.csv"),
                "--model-paths", str(best_ckpt),
                "--preds-path", str(pred_csv),
                "-s", "smiles",
                "--num-workers", "0",
                "--accelerator", "gpu",
                "--devices", "1",
            ]
            lf.write(f"\n# PREDICT {sp}: {' '.join(pred_cmd)}\n")
            lf.flush()
            p_pr = subprocess.run(pred_cmd, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT)
            if p_pr.returncode != 0 or not pred_csv.is_file():
                raise RuntimeError(f"Predict {sp} failed for {tk}/{readout}/cfg{cfg_id}/seed{seed}")

    y_val = np.load(tdir / "y_val.npy")
    yp_val = pd.read_csv(out_dir / "val_preds.csv")["y"].to_numpy(dtype=np.float64)
    val_r = rmse(y_val, yp_val)

    meta = {
        "schema": "icml2027-expd1-expressive-v5",
        "task": task,
        "split": split,
        "readout": readout,
        "cfg_id": cfg_id,
        "cfg_params": {"lr": lr, "hidden": hid, "depth": dep, "dropout": drop, "batch_size": bs},
        "seed": seed,
        "gpu": gpu_id,
        "epochs": epochs,
        "warmup_epochs": warmup,
        "val_rmse": val_r,
        "started_utc": started,
        "finished_utc": utc(),
        "elapsed_sec": round(time.time() - t0, 1),
        "status": "complete",
    }
    mpath.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def run_pool(jobs: list[tuple], gpus: list[int], jobs_per_gpu: int, tag: str) -> dict:
    q: queue.Queue = queue.Queue()
    for j in jobs:
        q.put(j)
    lock = threading.Lock()
    ct = {"done": 0, "skipped": 0, "failed": 0, "total": len(jobs)}
    t0 = time.time()

    def worker(gpu_id: int, slot: int):
        while True:
            try:
                t, sp, rd, cid, s = q.get_nowait()
            except queue.Empty:
                return
            tk = f"{t}@{sp}"
            mp = RUN_ROOT / tk / rd / f"cfg{cid}" / f"seed{s}" / "metrics.json"
            already = mp.is_file() and json.loads(mp.read_text()).get("status") == "complete"
            try:
                meta = run_single_job(t, sp, rd, cid, s, gpu_id=gpu_id, epochs=100, warmup=2)
                with lock:
                    ct["skipped" if already else "done"] += 1
                    fin = ct["done"] + ct["skipped"]
                    print(
                        f"[{utc()}] D1-{tag} GPU{gpu_id}.{slot} OK ({fin}/{ct['total']}, fail={ct['failed']}) "
                        f"{tk} {rd} cfg{cid} s{s} val={meta['val_rmse']:.4g} ({meta['elapsed_sec']}s)",
                        flush=True,
                    )
            except Exception as e:
                with lock:
                    ct["failed"] += 1
                    print(f"[{utc()}] D1-{tag} GPU{gpu_id}.{slot} FAIL {tk} {rd} cfg{cid} s{s}: {e}", flush=True)
            finally:
                q.task_done()

    print(f"Launching {len(jobs)} Exp D1 ({tag}) jobs across GPUs {gpus} ({jobs_per_gpu}/GPU)...", flush=True)
    threads = [threading.Thread(target=worker, args=(g, sl), daemon=True) for g in gpus for sl in range(jobs_per_gpu)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    print(f"Exp D1 ({tag}) finished in {(time.time() - t0)/60:.1f} min: {ct}", flush=True)
    return ct


def select_best() -> dict:
    sel = {}
    for t, sp in SIZE_TASKS:
        tk = f"{t}@{sp}"
        sel[tk] = {}
        for rd in READOUTS:
            grid = []
            for cid in range(len(GATE2_CFGS)):
                mp = RUN_ROOT / tk / rd / f"cfg{cid}" / "seed0" / "metrics.json"
                if mp.is_file():
                    m = json.loads(mp.read_text(encoding="utf-8"))
                    if m.get("status") == "complete" and m.get("epochs", 100) >= 100:
                        grid.append({"cfg_id": cid, "val_rmse": m["val_rmse"], "cfg_params": m["cfg_params"]})
            if grid:
                w = min(grid, key=lambda r: (r["val_rmse"], r["cfg_id"]))
                sel[tk][rd] = {"best_cfg": w["cfg_id"], "best_val_rmse": w["val_rmse"], "grid": grid}
    (RUN_ROOT / "selection.json").write_text(json.dumps(sel, indent=2), encoding="utf-8")
    return sel


def summarize_results(seeds: list[int] = [0, 1, 2, 3, 4]) -> dict:
    sel = select_best()
    out = {"schema": "icml2027-expd1-expressive-summary-v5", "generated_utc": utc(), "tasks": {}}
    print("\n=== Exp D1 Equal-Budget Tuned Expressive Pooling (5 seeds) ===", flush=True)
    for t, sp in SIZE_TASKS:
        tk = f"{t}@{sp}"
        df = pd.read_csv(ROOT / "data" / "splits" / f"{tk}.csv", low_memory=False)
        y_id = df[df["split"] == "id"]["y"].to_numpy(dtype=np.float64)
        y_ood = df[df["split"] == "ood"]["y"].to_numpy(dtype=np.float64)

        t_res = {}
        parts = []
        for rd in READOUTS:
            if rd not in sel.get(tk, {}):
                continue
            cid = sel[tk][rd]["best_cfg"]
            id_v, ood_v, sl_v = [], [], []
            for s in seeds:
                pdir = RUN_ROOT / tk / rd / f"cfg{cid}" / f"seed{s}"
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
                t_res[rd] = {
                    "best_cfg": cid,
                    "selection": sel[tk][rd],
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
                parts.append(f"{rd}(cfg{cid})={t_res[rd]['ood_rmse_mean']:.4g}±{t_res[rd]['ood_rmse_std']:.2g}(n={len(ood_v)})")
        out["tasks"][tk] = t_res
        print(f"  {tk:18s} | " + " | ".join(parts), flush=True)

    out_p = ROOT / "results_table_inputs" / "expressive_tuned_expd1_v5.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {out_p}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0,1,2,3")
    ap.add_argument("--jobs-per-gpu", type=int, default=2)
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()

    prepare_fixtures()
    seeds = [int(x) for x in args.seeds.split(",")]
    if args.summarize_only:
        summarize_results(seeds)
        return

    if args.smoke:
        # Test cfg1 (hid=200) and cfg3 (hid=500) across PMA and multiagg to verify dynamic hidden_dim!
        for rd, cid in (("cp_max", 1), ("cp_pma", 1), ("cp_multiagg", 3)):
            print(f"Exp D1 smoke: 10k_mr@sizeood {rd} cfg{cid} seed0 (2 epochs)...", flush=True)
            meta = run_single_job("10k_mr", "sizeood", rd, cid, 0, gpu_id=1, epochs=2, warmup=1)
            print(f"  SMOKE OK ({rd} cfg{cid}): val={meta['val_rmse']:.4g}, {meta['elapsed_sec']}s", flush=True)
            shutil.rmtree(RUN_ROOT / "10k_mr@sizeood" / rd / f"cfg{cid}" / "seed0")
        return

    gpus = [int(x) for x in args.gpus.split(",")]
    search_jobs = [(t, sp, rd, cid, 0) for t, sp in SIZE_TASKS for rd in READOUTS for cid in range(len(GATE2_CFGS))]
    run_pool(search_jobs, gpus, args.jobs_per_gpu, tag="grid")

    sel = select_best()
    confirm_jobs = []
    for t, sp in SIZE_TASKS:
        tk = f"{t}@{sp}"
        for rd in READOUTS:
            if rd in sel.get(tk, {}):
                cid = sel[tk][rd]["best_cfg"]
                for s in seeds:
                    if s != 0:
                        confirm_jobs.append((t, sp, rd, cid, s))
    run_pool(confirm_jobs, gpus, args.jobs_per_gpu, tag="confirm")
    summarize_results(seeds)


if __name__ == "__main__":
    main()
