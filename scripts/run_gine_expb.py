#!/usr/bin/env python3
"""Exp B: Independent 2D MPNN Backbone (PyG GINE) Across 7 Core Size-Extrapolation Benchmarks.

Completely independent of Chemprop (uses PyTorch Geometric GINEConv, Hu et al. 2020 / Xu et al. 2019:
undirected node-level message passing with edge features, 4 layers, hidden_dim=256, residual + BN).

Controlled readout attribution (exact same encoder, training recipe, and seeds; ONLY readout varies):
  1. mean_mlp      : global_mean_pool -> 1-hidden-layer 256-unit ReLU MLP
  2. sum_mlp       : global_add_pool  -> 1-hidden-layer 256-unit ReLU MLP
  3. sum_bn_mlp    : global_add_pool  -> BN(256) -> 1-hidden-layer 256-unit ReLU MLP
  4. sum_bn_linear : global_add_pool  -> BN(256) -> Linear(256, 1)
  5. add_bn        : global_add_pool(ReLU(Linear(256, 256)(h_v))) -> BN(256) -> Linear(256, 1)

Tasks (7 core size-extrapolation benchmarks, 5 seeds 0..4 each = 175 runs):
  - 4 within-dataset size splits (@sizeood): qm9_alpha, qm9_cv, qm9_zpve, 10k_mr
  - 3 cross-source QM9->QM40 transfers (@qm40qp): qm9_alpha, qm9_cv, qm9_zpve

Pre-caches compact RDKit -> PyG graph tensors once per split family for blazing-fast GPU training.
Outputs: results_table_inputs/gine_expb_v5.json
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
import torch
from torch import nn
from torch_geometric.data import Batch, Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINEConv, global_add_pool, global_mean_pool
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
GATE_PYTHON = os.environ.get("BDSE_GATE_PYTHON", sys.executable)
RUN_ROOT = ROOT / "runs_icml" / "ExpB_gine"
CACHE_DIR = RUN_ROOT / "_graph_cache"

TASKS = [
    ("qm9_alpha", "sizeood"),
    ("qm9_cv", "sizeood"),
    ("qm9_zpve", "sizeood"),
    ("10k_mr", "sizeood"),
    ("qm9_alpha", "qm40qp"),
    ("qm9_cv", "qm40qp"),
    ("qm9_zpve", "qm40qp"),
]

READOUTS = ("mean_mlp", "sum_mlp", "sum_bn_mlp", "sum_bn_linear", "add_bn")
GDB_COL = {"alpha": 6, "homo": 7, "gap": 9, "zpve": 11, "cv": 16}

ATOM_LIST = [6, 7, 8, 9, 15, 16, 17, 35, 53]  # C, N, O, F, P, S, Cl, Br, I (+ other)
DEGREE_LIST = [0, 1, 2, 3, 4, 5]
CHARGE_LIST = [-2, -1, 0, 1, 2]
NUM_H_LIST = [0, 1, 2, 3, 4]
HYB_LIST = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
]
CHIRAL_LIST = [
    Chem.rdchem.ChiralType.CHI_UNSPECIFIED,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW,
    Chem.rdchem.ChiralType.CHI_OTHER,
]
BOND_TYPES = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
]
STEREO_LIST = [
    Chem.rdchem.BondStereo.STEREONONE,
    Chem.rdchem.BondStereo.STEREOANY,
    Chem.rdchem.BondStereo.STEREOZ,
    Chem.rdchem.BondStereo.STEREOE,
    Chem.rdchem.BondStereo.STEREOCIS,
    Chem.rdchem.BondStereo.STEREOTRANS,
]

ATOM_DIM = (len(ATOM_LIST) + 1) + (len(DEGREE_LIST) + 1) + (len(CHARGE_LIST) + 1) + (len(NUM_H_LIST) + 1) + (len(HYB_LIST) + 1) + 2 + len(CHIRAL_LIST) + 1  # 42
EDGE_DIM = len(BOND_TYPES) + 2 + len(STEREO_LIST)  # 12


def utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def rmse(y: np.ndarray, yp: np.ndarray) -> float:
    return float(np.sqrt(np.mean((yp - y) ** 2)))


def ols_slope(y: np.ndarray, yp: np.ndarray) -> float:
    yc = y - y.mean()
    d = float(np.dot(yc, yc))
    return float(np.dot(yc, yp - yp.mean()) / d) if d > 0 else float("nan")


def one_hot_unk(val, choices) -> list[float]:
    vec = [0.0] * (len(choices) + 1)
    try:
        vec[choices.index(val)] = 1.0
    except ValueError:
        vec[-1] = 1.0
    return vec


def one_hot_exact(val, choices) -> list[float]:
    vec = [0.0] * len(choices)
    if val in choices:
        vec[choices.index(val)] = 1.0
    return vec


def smiles_to_graph_arrays(smi: str):
    mol = Chem.MolFromSmiles(smi)
    assert mol is not None, f"Invalid SMILES: {smi}"
    x_rows = []
    for a in mol.GetAtoms():
        feat = (
            one_hot_unk(a.GetAtomicNum(), ATOM_LIST)
            + one_hot_unk(a.GetTotalDegree(), DEGREE_LIST)
            + one_hot_unk(a.GetFormalCharge(), CHARGE_LIST)
            + one_hot_unk(a.GetTotalNumHs(), NUM_H_LIST)
            + one_hot_unk(a.GetHybridization(), HYB_LIST)
            + [1.0 if a.GetIsAromatic() else 0.0, 1.0 if a.IsInRing() else 0.0]
            + one_hot_exact(a.GetChiralTag(), CHIRAL_LIST)
            + [float(a.GetMass()) / 100.0]
        )
        x_rows.append(feat)
    x = np.asarray(x_rows, dtype=np.float32)

    src, dst, e_rows = [], [], []
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        ef = (
            one_hot_exact(b.GetBondType(), BOND_TYPES)
            + [1.0 if b.GetIsConjugated() else 0.0, 1.0 if b.IsInRing() else 0.0]
            + one_hot_exact(b.GetStereo(), STEREO_LIST)
        )
        src.extend([u, v])
        dst.extend([v, u])
        e_rows.extend([ef, ef])

    if src:
        edge_index = np.asarray([src, dst], dtype=np.int64)
        edge_attr = np.asarray(e_rows, dtype=np.float32)
    else:
        edge_index = np.zeros((2, 0), dtype=np.int64)
        edge_attr = np.zeros((0, EDGE_DIM), dtype=np.float32)
    return x, edge_index, edge_attr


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
    assert np.isfinite(ys).all()
    df["y"] = ys
    return df


def split_family_key(task: str, split: str) -> str:
    return f"{'qm9' if task.startswith('qm9_') else task}@{split}"


def build_or_load_graph_cache(task: str, split: str) -> Path:
    """Build compact collated graph tensors once per split family (train/val/id/ood)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    fam = split_family_key(task, split)
    cache_path = CACHE_DIR / f"{fam}.pt"
    if cache_path.is_file():
        return cache_path

    # Reference CSV for this split family
    ref_task = "qm9_alpha" if fam.startswith("qm9@") else task
    df = pd.read_csv(ROOT / "data" / "splits" / f"{ref_task}@{split}.csv", low_memory=False)
    df["source_row"] = np.arange(len(df), dtype=int)

    t0 = time.time()
    print(f"Building PyG graph cache for family {fam} ({len(df)} mols)...", flush=True)
    payload = {"family": fam, "atom_dim": ATOM_DIM, "edge_dim": EDGE_DIM, "parts": {}}
    for part in ("train", "val", "id", "ood"):
        sub = df[df["split"] == part].reset_index(drop=True)
        xs, eis, eas = [], [], []
        node_ptr = [0]
        edge_ptr = [0]
        for smi in sub["smiles"].tolist():
            x, ei, ea = smiles_to_graph_arrays(smi)
            xs.append(x)
            eis.append(ei)
            eas.append(ea)
            node_ptr.append(node_ptr[-1] + len(x))
            edge_ptr.append(edge_ptr[-1] + ei.shape[1])
        payload["parts"][part] = {
            "x": torch.from_numpy(np.concatenate(xs, axis=0)),
            "edge_index": torch.from_numpy(np.concatenate(eis, axis=1)),
            "edge_attr": torch.from_numpy(np.concatenate(eas, axis=0)),
            "node_ptr": torch.tensor(node_ptr, dtype=torch.int64),
            "edge_ptr": torch.tensor(edge_ptr, dtype=torch.int64),
            "source_row": sub["source_row"].to_numpy(dtype=np.int64),
            "smiles": sub["smiles"].tolist(),
        }
    tmp = cache_path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(cache_path)
    print(f"  Saved {cache_path.name} ({cache_path.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.1f}s", flush=True)
    return cache_path


class CachedGraphDataset(torch.utils.data.Dataset):
    """Zero-copy sliced PyG graph dataset backed by contiguous tensors in RAM."""

    def __init__(self, part_dict: dict, y: np.ndarray | None = None):
        self.x = part_dict["x"]
        self.edge_index = part_dict["edge_index"]
        self.edge_attr = part_dict["edge_attr"]
        self.node_ptr = part_dict["node_ptr"]
        self.edge_ptr = part_dict["edge_ptr"]
        self.n = len(self.node_ptr) - 1
        self.y = torch.from_numpy(y.astype(np.float32)) if y is not None else None

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> Data:
        n0, n1 = int(self.node_ptr[idx]), int(self.node_ptr[idx + 1])
        e0, e1 = int(self.edge_ptr[idx]), int(self.edge_ptr[idx + 1])
        d = Data(
            x=self.x[n0:n1],
            edge_index=self.edge_index[:, e0:e1],
            edge_attr=self.edge_attr[e0:e1],
        )
        if self.y is not None:
            d.y = self.y[idx : idx + 1]
        return d


class GINEModel(nn.Module):
    """4-layer 256-dim residual GINEConv encoder + controlled readout head."""

    def __init__(self, atom_dim: int, edge_dim: int, hidden_dim: int = 256, num_layers: int = 4, readout: str = "sum_bn_linear"):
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

        # Controlled readout heads (exact same encoder across all 5 readouts)
        if readout == "add_bn":
            self.pre_proj = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU())
        else:
            self.pre_proj = None

        if readout in ("sum_bn_mlp", "sum_bn_linear", "add_bn"):
            self.pool_bn = nn.BatchNorm1d(hidden_dim)
        else:
            self.pool_bn = nn.Identity()

        if readout in ("mean_mlp", "sum_mlp", "sum_bn_mlp"):
            self.head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1),
            )
        elif readout in ("sum_bn_linear", "add_bn"):
            self.head = nn.Linear(hidden_dim, 1)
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
        if self.pre_proj is not None:
            hv = self.pre_proj(hv)
        if self.readout == "mean_mlp":
            z = global_mean_pool(hv, batch.batch)
        else:
            z = global_add_pool(hv, batch.batch)
        z = self.pool_bn(z)
        return self.head(z).squeeze(-1)


def train_and_eval_worker(task: str, split: str, readout: str, seed: int, epochs: int = 100, batch_size: int = 128) -> dict:
    """Single-process worker executed with CUDA_VISIBLE_DEVICES set to one GPU."""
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

    # Load pre-cached graphs and exact split targets (train/val only during fit!)
    cache_path = CACHE_DIR / f"{split_family_key(task, split)}.pt"
    cache = torch.load(cache_path, weights_only=False)
    df = pd.read_csv(ROOT / "data" / "splits" / f"{tk}.csv", low_memory=False)
    y_tr = df[df["split"] == "train"]["y"].to_numpy(dtype=np.float64)
    y_val = df[df["split"] == "val"]["y"].to_numpy(dtype=np.float64)
    assert np.isfinite(y_tr).all() and np.isfinite(y_val).all()

    # Verify SMILES alignment with cache
    assert df[df["split"] == "train"]["smiles"].tolist()[:5] == cache["parts"]["train"]["smiles"][:5]

    y_mu = float(y_tr.mean())
    y_sd = float(y_tr.std()) if float(y_tr.std()) > 1e-12 else 1.0
    y_tr_norm = (y_tr - y_mu) / y_sd

    ds_tr = CachedGraphDataset(cache["parts"]["train"], y_tr_norm)
    ds_val = CachedGraphDataset(cache["parts"]["val"], None)
    ds_id = CachedGraphDataset(cache["parts"]["id"], None)
    ds_ood = CachedGraphDataset(cache["parts"]["ood"], None)

    g_gen = torch.Generator().manual_seed(seed)
    tr_loader = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, num_workers=0, generator=g_gen)
    val_loader = DataLoader(ds_val, batch_size=512, shuffle=False, num_workers=0)
    id_loader = DataLoader(ds_id, batch_size=512, shuffle=False, num_workers=0)
    ood_loader = DataLoader(ds_ood, batch_size=512, shuffle=False, num_workers=0)

    model = GINEModel(ATOM_DIM, EDGE_DIM, hidden_dim=256, num_layers=4, readout=readout).to(device)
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

    # Save best checkpoint + blind predictions on id and ood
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
        "schema": "icml2027-expb-gine-v5",
        "backbone": "PyG-GINE-4L-256",
        "task": task,
        "split": split,
        "readout": readout,
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "best_epoch": best_epoch,
        "best_val_rmse": best_val,
        "started_utc": started,
        "finished_utc": utc(),
        "elapsed_sec": round(time.time() - t0, 1),
        "status": "complete",
    }
    mpath.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def summarize_results(seeds: list[int] = [0, 1, 2, 3, 4]) -> dict:
    qm9_truth, qm40_truth = load_raw_truth_maps()
    out = {"schema": "icml2027-expb-gine-summary-v5", "generated_utc": utc(), "tasks": {}}
    print("\n=== Exp B PyG GINE Summary ===", flush=True)
    for task, split in TASKS:
        tk = f"{task}@{split}"
        df = pd.read_csv(ROOT / "data" / "splits" / f"{tk}.csv", low_memory=False)
        if split == "qm40qp":
            df = fill_x5_truth(df, task.removeprefix("qm9_"), qm9_truth, qm40_truth)
        y_id = df[df["split"] == "id"]["y"].to_numpy(dtype=np.float64)
        y_ood = df[df["split"] == "ood"]["y"].to_numpy(dtype=np.float64)

        t_res = {}
        for rd in READOUTS:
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
            f"{rd}={t_res[rd]['ood_rmse_mean']:.4g}±{t_res[rd]['ood_rmse_std']:.2g}(n={t_res[rd]['n_seeds']},sl={t_res[rd]['ood_slope_mean']:.2f})"
            for rd in READOUTS if rd in t_res
        ]
        print(f"  {tk:18s} | " + " | ".join(parts), flush=True)

    out_p = ROOT / "results_table_inputs" / "gine_expb_v5.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {out_p}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0,1,2,3")
    ap.add_argument("--jobs-per-gpu", type=int, default=2)
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--summarize-only", action="store_true")
    ap.add_argument("--single", nargs=4, metavar=("TASK", "SPLIT", "READOUT", "SEED"), help="Internal subprocess mode")
    args = ap.parse_args()

    if args.single:
        t, sp, rd, s = args.single
        meta = train_and_eval_worker(t, sp, rd, int(s), epochs=args.epochs)
        print(json.dumps(meta), flush=True)
        return

    # Build all 3 split-family graph caches once before spawning workers
    for t, sp in TASKS:
        build_or_load_graph_cache(t, sp)

    seeds = [int(x) for x in args.seeds.split(",")]
    if args.summarize_only:
        summarize_results(seeds)
        return

    if args.smoke:
        for rd in READOUTS:
            print(f"Exp B GINE smoke: 10k_mr@sizeood {rd} seed0 (2 epochs)...", flush=True)
            meta = train_and_eval_worker("10k_mr", "sizeood", rd, 0, epochs=2)
            print(f"  SMOKE OK ({rd}): val={meta['best_val_rmse']:.4g}, {meta['elapsed_sec']}s", flush=True)
            shutil.rmtree(RUN_ROOT / "10k_mr@sizeood" / rd / "seed0")
        return

    gpus = [int(x) for x in args.gpus.split(",")]
    jobs = [(t, sp, rd, s) for t, sp in TASKS for rd in READOUTS for s in seeds]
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
                str(ROOT / "scripts" / "run_gine_expb.py"),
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
                        f"[{utc()}] GINE GPU{gpu_id}.{slot} OK ({fin}/{ct['total']}, fail={ct['failed']}) "
                        f"{tk} {rd} s{s} val={meta['best_val_rmse']:.4g} ({meta['elapsed_sec']}s)",
                        flush=True,
                    )
                else:
                    ct["failed"] += 1
                    err_tail = (p.stderr or p.stdout)[-300:].replace("\n", " | ")
                    print(f"[{utc()}] GINE GPU{gpu_id}.{slot} FAIL {tk} {rd} s{s}: {err_tail}", flush=True)
            q.task_done()

    print(f"Launching {len(jobs)} Exp B (PyG GINE) jobs across GPUs {gpus} ({args.jobs_per_gpu}/GPU)...", flush=True)
    threads = [threading.Thread(target=worker, args=(g, sl), daemon=True) for g in gpus for sl in range(args.jobs_per_gpu)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    print(f"\nExp B (PyG GINE) finished in {(time.time() - t0)/60:.1f} min: {ct}", flush=True)
    summarize_results(seeds)


if __name__ == "__main__":
    main()
