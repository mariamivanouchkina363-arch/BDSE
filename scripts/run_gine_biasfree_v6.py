#!/usr/bin/env python3
"""EXP-V6-T1 (PyG GINE): Bias-Free 1-Positively-Homogeneous sum-MLP (& optional zero-intercept linear).

Runs from the repository root on 4x RTX 4090.
Uses identical 4-layer 256-dim residual GINEConv encoder, optimizer, schedule, and cached graphs
from Exp B (runs_icml/ExpB_gine/_graph_cache).

Readout variants (strictly 1-positively-homogeneous: f(0)=0 and f(cz)=c*f(z) for c>=0):
  1. bias_free_sum_mlp : global_add_pool -> Linear(256, 256, bias=False) -> ReLU -> Linear(256, 1, bias=False)
  2. sum_linear_nobias : global_add_pool -> Linear(256, 1, bias=False)  [optional control]

Target scaling uses scale-only normalization y_tr / y_sd (y_mu = 0.0) so unscaled predictions
are strictly 1-positively-homogeneous in z_G.

Usage:
  Smoke:
    python scripts/run_gine_biasfree_v6.py --smoke
  Full launch (bias_free_sum_mlp + sum_linear_nobias = 70 runs, ~6-8h on 4x4090):
    python scripts/run_gine_biasfree_v6.py --readouts bias_free_sum_mlp,sum_linear_nobias
  Or bias_free_sum_mlp only (35 runs, ~3-4h):
    python scripts/run_gine_biasfree_v6.py --readouts bias_free_sum_mlp

Outputs: results_table_inputs/biasfree_gine_v6.json
"""
from __future__ import annotations

import argparse
import json
import math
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
import torch
from torch import nn
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINEConv, global_add_pool

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_gine_expb import (  # noqa: E402
    ATOM_DIM,
    CACHE_DIR,
    EDGE_DIM,
    GATE_PYTHON,
    TASKS,
    CachedGraphDataset,
    build_or_load_graph_cache,
    fill_x5_truth,
    load_raw_truth_maps,
    ols_slope,
    rmse,
    split_family_key,
    utc,
)

RUN_ROOT = ROOT / "runs_icml" / "ExpV6_biasfree_gine"
VALID_READOUTS = ("bias_free_sum_mlp", "sum_linear_nobias")


class GINEHomogeneousModel(nn.Module):
    """Exact same 4-layer 256-dim GINEConv encoder as Exp B + strictly 1-homogeneous post-sum head."""

    def __init__(self, atom_dim: int, edge_dim: int, hidden_dim: int = 256, num_layers: int = 4, readout: str = "bias_free_sum_mlp"):
        super().__init__()
        self.readout = readout
        self.hidden_dim = hidden_dim
        self.atom_enc = nn.Linear(atom_dim, hidden_dim)
        self.edge_encs = nn.ModuleList([nn.Linear(edge_dim, hidden_dim) for _ in range(num_layers)])
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        for _ in range(num_layers):
            mlp = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.convs.append(GINEConv(mlp, train_eps=True))
            self.bns.append(nn.BatchNorm1d(hidden_dim))

        if readout == "bias_free_sum_mlp":
            self.head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim, bias=False),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1, bias=False),
            )
        elif readout == "sum_linear_nobias":
            self.head = nn.Linear(hidden_dim, 1, bias=False)
        else:
            raise ValueError(f"Unknown readout: {readout}")

    def encode_atoms(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        h = self.atom_enc(x)
        for conv, bn, e_enc in zip(self.convs, self.bns, self.edge_encs):
            e = e_enc(edge_attr)
            h_new = conv(h, edge_index, e)
            h = torch.relu(bn(h_new) + h)
        return h

    def forward(self, batch: Batch) -> torch.Tensor:
        hv = self.encode_atoms(batch.x, batch.edge_index, batch.edge_attr)
        z = global_add_pool(hv, batch.batch)
        return self.head(z).squeeze(-1)


def verify_gine_homogeneity(model: GINEHomogeneousModel, y_sd: float) -> dict:
    model = model.eval()
    dev = next(model.parameters()).device
    with torch.no_grad():
        f0 = float((model.head(torch.zeros(1, model.hidden_dim, device=dev)) * y_sd).item())
        g = torch.Generator().manual_seed(2027)
        z = torch.randn(32, model.hidden_dim, generator=g).to(dev)
        f1 = model.head(z).squeeze(-1) * y_sd
        f2 = model.head(2.0 * z).squeeze(-1) * y_sd
        rel_err = float(torch.max(torch.abs(f2 - 2.0 * f1) / torch.clamp(torch.abs(f1), min=1.0)).item())
    return {"f_zero": f0, "homogeneity_rel_err_2x": rel_err}


def train_and_eval_worker(task: str, split: str, readout: str, seed: int, epochs: int = 100, batch_size: int = 128) -> dict:
    tk = f"{task}@{split}"
    out_dir = RUN_ROOT / tk / readout / f"seed{seed}"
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

    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    t0 = time.time()
    started = utc()

    cache_path = CACHE_DIR / f"{split_family_key(task, split)}.pt"
    cache = torch.load(cache_path, weights_only=False)
    df = pd.read_csv(ROOT / "data" / "splits" / f"{tk}.csv", low_memory=False)
    y_tr = df[df["split"] == "train"]["y"].to_numpy(dtype=np.float64)
    y_val = df[df["split"] == "val"]["y"].to_numpy(dtype=np.float64)
    assert np.isfinite(y_tr).all() and np.isfinite(y_val).all()
    assert df[df["split"] == "train"]["smiles"].tolist()[:5] == cache["parts"]["train"]["smiles"][:5]

    # Scale-only normalization (y_mu = 0.0) preserves strict f(0)=0 and f(cz)=c*f(z)
    y_mu = 0.0
    y_sd = float(y_tr.std()) if float(y_tr.std()) > 1e-12 else 1.0
    y_tr_norm = y_tr / y_sd

    ds_tr = CachedGraphDataset(cache["parts"]["train"], y_tr_norm)
    ds_val = CachedGraphDataset(cache["parts"]["val"], None)
    ds_id = CachedGraphDataset(cache["parts"]["id"], None)
    ds_ood = CachedGraphDataset(cache["parts"]["ood"], None)

    g_gen = torch.Generator().manual_seed(seed)
    tr_loader = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, num_workers=0, generator=g_gen)
    val_loader = DataLoader(ds_val, batch_size=512, shuffle=False, num_workers=0)
    id_loader = DataLoader(ds_id, batch_size=512, shuffle=False, num_workers=0)
    ood_loader = DataLoader(ds_ood, batch_size=512, shuffle=False, num_workers=0)

    model = GINEHomogeneousModel(ATOM_DIM, EDGE_DIM, hidden_dim=256, num_layers=4, readout=readout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    warmup_epochs = min(2, max(1, epochs - 1))

    def lr_lambda(ep: int) -> float:
        if ep < warmup_epochs:
            return 0.1 + 0.9 * (ep + 1) / warmup_epochs
        progress = (ep - warmup_epochs) / max(1, epochs - warmup_epochs)
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * progress))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    loss_fn = nn.MSELoss()

    best_val = float("inf")
    best_epoch = -1
    best_state = None
    history = []

    @torch.no_grad()
    def predict_loader(loader: DataLoader) -> np.ndarray:
        model.eval()
        preds = []
        for batch in loader:
            batch = batch.to(device)
            p = model(batch).cpu().numpy().astype(np.float64) * y_sd + y_mu
            preds.append(p)
        return np.concatenate(preds, axis=0)

    for ep in range(epochs):
        model.train()
        tot_loss, tot_n = 0.0, 0
        for batch in tr_loader:
            batch = batch.to(device)
            opt.zero_grad(set_to_none=True)
            out = model(batch)
            loss = loss_fn(out, batch.y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            bs_n = int(batch.num_graphs)
            tot_loss += float(loss.item()) * bs_n
            tot_n += bs_n
        sched.step()

        vp = predict_loader(val_loader)
        v_rmse = rmse(y_val, vp)
        tr_rmse = math.sqrt(tot_loss / max(tot_n, 1)) * y_sd
        history.append({"epoch": ep + 1, "train_rmse": tr_rmse, "val_rmse": v_rmse})
        if v_rmse < best_val:
            best_val = v_rmse
            best_epoch = ep + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    ckpt_payload = {
        "model_state_dict": best_state,
        "y_mu": y_mu,
        "y_sd": y_sd,
        "atom_dim": ATOM_DIM,
        "edge_dim": EDGE_DIM,
        "hidden_dim": 256,
        "num_layers": 4,
        "readout": readout,
        "best_epoch": best_epoch,
        "best_val_rmse": best_val,
    }
    torch.save(ckpt_payload, out_dir / "best.pt")

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    hchk = verify_gine_homogeneity(model, y_sd)
    assert abs(hchk["f_zero"]) < 1e-6 and hchk["homogeneity_rel_err_2x"] < 1e-4, f"Homogeneity check failed: {hchk}"

    for part, loader in (("id", id_loader), ("ood", ood_loader)):
        yp = predict_loader(loader)
        assert np.isfinite(yp).all()
        pd.DataFrame({
            "source_row": cache["parts"][part]["source_row"],
            "smiles": cache["parts"][part]["smiles"],
            "y": yp,
        }).to_csv(out_dir / f"{part}_preds.csv", index=False)

    (out_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    meta = {
        "schema": "icml2027-expv6-t1-biasfree-gine",
        "backbone": "PyG-GINE-4L-256",
        "task": task,
        "split": split,
        "readout": readout,
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "best_epoch": best_epoch,
        "best_val_rmse": best_val,
        "homogeneity_check": hchk,
        "started_utc": started,
        "finished_utc": utc(),
        "elapsed_sec": round(time.time() - t0, 1),
        "status": "complete",
    }
    mpath.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def summarize_results(readouts: list[str], seeds: list[int] = [0, 1, 2, 3, 4]) -> dict:
    qm9_truth, qm40_truth = load_raw_truth_maps()
    out = {"schema": "icml2027-expv6-t1-biasfree-gine-summary", "generated_utc": utc(), "tasks": {}}
    print("\n=== EXP-V6-T1 PyG GINE Bias-Free Homogeneous Summary ===", flush=True)
    for task, split in TASKS:
        tk = f"{task}@{split}"
        df = pd.read_csv(ROOT / "data" / "splits" / f"{tk}.csv", low_memory=False)
        if split == "qm40qp":
            df = fill_x5_truth(df, task.removeprefix("qm9_"), qm9_truth, qm40_truth)
        y_id = df[df["split"] == "id"]["y"].to_numpy(dtype=np.float64)
        y_ood = df[df["split"] == "ood"]["y"].to_numpy(dtype=np.float64)

        t_res = {}
        for rd in readouts:
            id_v, ood_v, sl_v = [], [], []
            for s in seeds:
                pdir = RUN_ROOT / tk / rd / f"seed{s}"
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
        out["tasks"][tk] = t_res
        parts = [
            f"{rd}: ID={t_res[rd]['id_rmse_mean']:.4g} OOD={t_res[rd]['ood_rmse_mean']:.4g}±{t_res[rd]['ood_rmse_std']:.2g}(sl={t_res[rd]['ood_slope_mean']:.3f},n={t_res[rd]['n_seeds']})"
            for rd in readouts if rd in t_res
        ]
        print(f"  {tk:18s} | " + " | ".join(parts), flush=True)

    out_p = ROOT / "results_table_inputs" / "biasfree_gine_v6.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {out_p}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0,1,2,3")
    ap.add_argument("--jobs-per-gpu", type=int, default=2)
    ap.add_argument("--readouts", default="bias_free_sum_mlp,sum_linear_nobias")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--summarize-only", action="store_true")
    ap.add_argument("--single", nargs=4, metavar=("TASK", "SPLIT", "READOUT", "SEED"))
    args = ap.parse_args()

    if args.single:
        t, sp, rd, s = args.single
        meta = train_and_eval_worker(t, sp, rd, int(s), epochs=args.epochs)
        print(json.dumps(meta), flush=True)
        return

    readouts = [r.strip() for r in args.readouts.split(",") if r.strip()]
    for r in readouts:
        assert r in VALID_READOUTS, f"Invalid readout {r}; expected in {VALID_READOUTS}"

    for t, sp in TASKS:
        build_or_load_graph_cache(t, sp)

    seeds = [int(x) for x in args.seeds.split(",")]
    if args.summarize_only:
        summarize_results(readouts, seeds)
        return

    if args.smoke:
        for rd in readouts:
            print(f"EXP-V6-T1 GINE smoke: 10k_mr@sizeood {rd} seed0 (2 epochs)...", flush=True)
            meta = train_and_eval_worker("10k_mr", "sizeood", rd, 0, epochs=2)
            print(f"  SMOKE OK ({rd}): val={meta['best_val_rmse']:.4g}, hom={meta['homogeneity_check']}", flush=True)
            shutil.rmtree(RUN_ROOT / "10k_mr@sizeood" / rd / "seed0")
        return

    gpus = [int(x) for x in args.gpus.split(",")]
    jobs = [(t, sp, rd, s) for t, sp in TASKS for rd in readouts for s in seeds]
    q: queue.Queue = queue.Queue()
    for j in jobs:
        q.put(j)

    lock = threading.Lock()
    ct = {"done": 0, "skipped": 0, "failed": 0, "total": len(jobs)}
    t0 = time.time()

    def worker(gpu_id: int, slot: int):
        while True:
            try:
                t, sp, rd, s = q.get_nowait()
            except queue.Empty:
                return
            tk = f"{t}@{sp}"
            mp = RUN_ROOT / tk / rd / f"seed{s}" / "metrics.json"
            if mp.is_file() and json.loads(mp.read_text()).get("status") == "complete":
                with lock:
                    ct["skipped"] += 1
                q.task_done()
                continue
            env = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES=str(gpu_id),
                PYTHONDONTWRITEBYTECODE="1",
                PYTHONUNBUFFERED="1",
                OMP_NUM_THREADS="2",
                MKL_NUM_THREADS="2",
                OPENBLAS_NUM_THREADS="2",
            )
            cmd = [
                GATE_PYTHON,
                str(ROOT / "scripts" / "run_gine_biasfree_v6.py"),
                "--epochs", str(args.epochs),
                "--single", t, sp, rd, str(s),
            ]
            p = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
            with lock:
                if p.returncode == 0:
                    ct["done"] += 1
                    meta = json.loads(p.stdout.strip().splitlines()[-1])
                    fin = ct["done"] + ct["skipped"]
                    print(
                        f"[{utc()}] T1-GINE GPU{gpu_id}.{slot} OK ({fin}/{ct['total']}, fail={ct['failed']}) "
                        f"{tk} {rd} s{s} val={meta['best_val_rmse']:.4g} ({meta['elapsed_sec']}s)",
                        flush=True,
                    )
                else:
                    ct["failed"] += 1
                    err_tail = (p.stderr or p.stdout)[-300:].replace("\n", " | ")
                    print(f"[{utc()}] T1-GINE GPU{gpu_id}.{slot} FAIL {tk} {rd} s{s}: {err_tail}", flush=True)
            q.task_done()

    print(f"Launching {len(jobs)} EXP-V6-T1 (PyG GINE) jobs across GPUs {gpus} ({args.jobs_per_gpu}/GPU)...", flush=True)
    threads = [threading.Thread(target=worker, args=(g, sl), daemon=True) for g in gpus for sl in range(args.jobs_per_gpu)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    print(f"\nEXP-V6-T1 (PyG GINE) finished in {(time.time() - t0)/60:.1f} min: {ct}", flush=True)
    summarize_results(readouts, seeds)


if __name__ == "__main__":
    main()
