#!/usr/bin/env python3
"""Quick Q3 probe: Active ReLU fraction of trained PyG GINE bias_free_sum_mlp vs GINE sum_mlp on QM9->QM40."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import torch
from torch_geometric.loader import DataLoader
from torch_geometric.nn import global_add_pool

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_gine_expb import ATOM_DIM, CACHE_DIR, EDGE_DIM, CachedGraphDataset, split_family_key
from run_gine_biasfree_v6 import GINEHomogeneousModel

dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
out = {}
for prop in ("alpha", "cv", "zpve"):
    tk = f"qm9_{prop}@qm40qp"
    cache = torch.load(CACHE_DIR / f"{split_family_key(f'qm9_{prop}', 'qm40qp')}.pt", weights_only=False)
    tr_loader = DataLoader(CachedGraphDataset(cache["parts"]["train"], None), batch_size=512, shuffle=False)
    ood_loader = DataLoader(CachedGraphDataset(cache["parts"]["ood"], None), batch_size=512, shuffle=False)
    tr_acts, ood_acts = [], []
    for s in range(5):
        ckpt = ROOT / "runs_icml" / "ExpV6_biasfree_gine" / tk / "bias_free_sum_mlp" / f"seed{s}" / "best.pt"
        payload = torch.load(ckpt, map_location=dev, weights_only=False)
        model = GINEHomogeneousModel(ATOM_DIM, EDGE_DIM, hidden_dim=256, num_layers=4, readout="bias_free_sum_mlp").to(dev)
        model.load_state_dict(payload["model_state_dict"])
        model.eval()
        W1 = model.head[0].weight.detach()  # (256, 256)
        with torch.no_grad():
            for loader, lst in ((tr_loader, tr_acts), (ood_loader, ood_acts)):
                tot_on, tot_el = 0, 0
                for batch in loader:
                    batch = batch.to(dev)
                    hv = model.encode_atoms(batch.x, batch.edge_index, batch.edge_attr)
                    z = global_add_pool(hv, batch.batch)
                    pre = z @ W1.T
                    tot_on += int((pre > 0).sum().item())
                    tot_el += int(pre.numel())
                lst.append(tot_on / max(tot_el, 1))
    out[prop] = {
        "train_active_mean": float(np.mean(tr_acts)),
        "train_active_std": float(np.std(tr_acts, ddof=1)),
        "ood_active_mean": float(np.mean(ood_acts)),
        "ood_active_std": float(np.std(ood_acts, ddof=1)),
        "train_per_seed": tr_acts,
        "ood_per_seed": ood_acts,
    }
(ROOT / "results_table_inputs" / "v6_review_probe_gine.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print(json.dumps(out, indent=2))
