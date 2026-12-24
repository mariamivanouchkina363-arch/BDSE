"""Gate 4 of PREREGISTRATION_gate.md: BOOM's Graphormer-3D on a BOOM QM9 split with one of three readouts.

    python scripts/gate4_g3d.py --task qm9_alpha@boom --readout sumbnlin --seed 0 --out-dir ext/gate4/...

Readouts: mean / sum = BOOM's global mean / add pooling followed by BOOM's decoder MLP([d, d, 1], SiLU);
sumbnlin = add pooling -> BatchNorm1d(d) -> Linear(d, 1). Everything else follows BOOM (experiments/graphormer3d,
LitGraphormer_3d and GraphormerDataset_3d; the model classes are imported unchanged from third_party/mode):
  * fully connected graph with the interatomic distance as the only edge feature. BOOM builds it with
    radius_graph(pos, r=1e6), whose default max_num_neighbors=32 keeps every pair for QM9 (at most 29 atoms), so the
    pairs are enumerated directly here;
  * DFT geometries from the official archive (data/qm9_3d_boom.npz), species H C N O F (BOOM's 10k code has no F);
  * targets standardised with the training mean and standard deviation; MSE loss; Adam, peak lr 5e-5 (amendment 2; BOOM uses 1e-4); batch 64; 400k
    steps; EMA of the weights (decay 0.9999, torch AveragedModel, which copies batch-norm statistics from the trained
    model) used for prediction;
  * amendment 1 of the preregistration (2026-11-11): BOOM's constant-lr Adam diverged in 9 of 12 QM9 runs, so training
    adds the stabilisers of Graphormer's official PCQM4M recipe (examples/property_prediction/pcqv1.sh, also batch 64
    and Adam (0.9, 0.999), eps 1e-8): gradient-norm clipping at 5.0 and a linear warm-up over the first 6% of steps
    followed by linear decay to 1e-9 (fairseq polynomial_decay, power 1), scaled from 1M to 400k steps;
  * amendment 2 (2026-11-12): with that recipe the mean readout still diverged when the warm-up reached the 1e-4 peak,
    so the peak lr is 5e-5, the larger of 5e-5 and 3e-5 under which a training-loss-only pilot (qm9_alpha@boom, mean
    seeds 0-2 and sumbnlin seed 0, stopped at 100k steps) showed no divergence; everything else is unchanged;
  * structure Graphormer-Base: 12 layers, width 768, FFN 768, 32 heads, edge width 128 (43.4M parameters with the MLP
    head), the published Graphormer size closest to the 47.1M that BOOM reports.
Deviations, the same for every readout: training uses our train split (BOOM's train minus the 10% validation part, as
for every other model in the gates); the last incomplete batch of an epoch is dropped (batch norm needs >1 sample).
Writes val/id/ood predictions (columns smiles,y) and run.json to --out-dir; it prints no OOD metric.
"""
import argparse
import importlib.util
import json
import math
import os
import os.path as osp
import random
import sys
import time
import types

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
SPECIES = [1, 6, 7, 8, 9]
ARCH = dict(node_dim=768, ff_dim=768, num_convs=12, num_heads=32, edge_dim=128)


def boom_modules():
    if importlib.util.find_spec("lightning") is None:  # only BOOM's LightningModule needs it, and it is not used here
        stub = types.ModuleType("lightning")
        stub.LightningModule = nn.Module
        sys.modules["lightning"] = stub
    spec = importlib.util.spec_from_file_location("boom_graphormer3d", osp.join(ROOT, "third_party", "mode", "graphormer3d", "modules.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Molecules(torch.utils.data.Dataset):
    def __init__(self, smiles, y, geo):
        from torch_geometric.data import Data  # noqa: F401  (checked at construction)
        idx = {s: i for i, s in enumerate(geo["smiles"])}
        rows = np.array([idx[s] for s in smiles])
        self.smiles = list(smiles)
        self.n = geo["n_atoms"][rows].astype(int)
        lut = np.full(10, -1)
        lut[SPECIES] = np.arange(len(SPECIES))
        self.x = lut[geo["Z"][rows]]
        self.pos = geo["R"][rows]
        self.y = np.asarray(y, np.float32)
        self.pairs = {}

    def __len__(self):
        return len(self.y)

    def _pairs(self, n):
        if n not in self.pairs:
            i, j = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
            keep = i != j
            self.pairs[n] = torch.stack([j[keep], i[keep]])  # source, target as in radius_graph
        return self.pairs[n]

    def __getitem__(self, k):
        from torch_geometric.data import Data
        n = self.n[k]
        pos = torch.tensor(self.pos[k, :n])
        ei = self._pairs(n)
        d = torch.linalg.norm(pos[ei[1]] - pos[ei[0]], dim=1, keepdim=True)
        return Data(x=torch.tensor(self.x[k, :n], dtype=torch.long), pos=pos, edge_index=ei, edge_attr=d,
                    y=torch.tensor([[self.y[k]]]))


def build(mod, readout):
    from torch_geometric.nn import global_add_pool, global_mean_pool
    d = ARCH["node_dim"]
    pool = global_mean_pool if readout == "mean" else global_add_pool
    decoder = mod.MLP([d, d, 1], act=nn.SiLU()) if readout in ("mean", "sum") else nn.Sequential(nn.BatchNorm1d(d), nn.Linear(d, 1))
    return mod.Graphormer(encoder=mod.Encoder(num_species=len(SPECIES), node_dim=d, edge_dim=ARCH["edge_dim"]),
                          processor=mod.Processor(num_convs=ARCH["num_convs"], node_dim=d, num_heads=ARCH["num_heads"],
                                                  ff_dim=ARCH["ff_dim"], edge_dim=ARCH["edge_dim"]),
                          global_pool=pool, decoder=decoder)


@torch.no_grad()
def predict(model, ds, dev, batch_size=256):
    from torch_geometric.loader import DataLoader
    model.eval()
    out = [model(b.x, b.edge_index, b.edge_attr, b.batch).cpu() for b in
           (b.to(dev) for b in DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2))]
    return torch.cat(out).numpy().reshape(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--readout", required=True, choices=["mean", "sum", "sumbnlin"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--steps", type=int, default=400_000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--ema-decay", type=float, default=0.9999)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-mols", type=int, default=None, help="smoke tests only")
    ap.add_argument("--ckpt-every", type=int, default=25_000)
    ap.add_argument("--clip-norm", type=float, default=5.0)
    ap.add_argument("--warmup-frac", type=float, default=0.06)
    ap.add_argument("--end-lr", type=float, default=1e-9)
    a = ap.parse_args()
    warmup = max(1, round(a.warmup_frac * a.steps))

    def lr_at(u):  # fairseq polynomial_decay with power 1, as in Graphormer's pcqv1.sh
        if u <= warmup:
            return a.lr * u / warmup
        return (a.lr - a.end_lr) * max(0.0, 1 - (u - warmup) / max(1, a.steps - warmup)) + a.end_lr
    os.makedirs(a.out_dir, exist_ok=True)
    random.seed(a.seed), np.random.seed(a.seed), torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from torch_geometric.loader import DataLoader

    df = pd.read_csv(osp.join(ROOT, "data", "splits", f"{a.task}.csv"))
    if a.max_mols:
        df = pd.concat([g.sample(min(len(g), a.max_mols // 4), random_state=0) for _, g in df.groupby("split")])
    geo = dict(np.load(osp.join(ROOT, "data", "qm9_3d_boom.npz")))
    tr = df[df.split == "train"]
    mu, sd = tr.y.mean(), tr.y.std(ddof=0)  # sklearn StandardScaler, as in BOOM
    sets = {s: Molecules(df[df.split == s].smiles, (df[df.split == s].y - mu) / sd, geo) for s in ("train", "val", "id", "ood")}

    mod = boom_modules()
    model = build(mod, a.readout).to(dev)
    decay = a.ema_decay
    ema = torch.optim.swa_utils.AveragedModel(model, avg_fn=lambda avg, p, n: decay * avg + (1 - decay) * p)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    n_params = sum(p.numel() for p in model.parameters())
    ckpt = osp.join(a.out_dir, "ckpt.pt")
    step, resumed = 0, []
    if osp.exists(ckpt):  # resume after an infrastructure failure
        c = torch.load(ckpt, map_location=dev, weights_only=False)
        model.load_state_dict(c["model"]), ema.load_state_dict(c["ema"]), opt.load_state_dict(c["opt"])
        step, resumed = c["step"], c["resumed"] + [c["step"]]
        torch.set_rng_state(c["rng"])
    n_train = len(sets["train"])
    loader = DataLoader(sets["train"], batch_size=a.batch_size, shuffle=True, drop_last=True, num_workers=a.workers,
                        pin_memory=dev.type == "cuda", persistent_workers=a.workers > 0)
    print(f"{a.task} {a.readout} seed {a.seed}: {n_train} train molecules, {n_params / 1e6:.2f}M parameters, device {dev}", flush=True)
    t0, run_loss, n_loss, g_sum, g_max = time.time(), 0.0, 0, 0.0, 0.0
    model.train()
    while step < a.steps:
        for b in loader:
            b = b.to(dev, non_blocking=True)
            loss = nn.functional.mse_loss(model(b.x, b.edge_index, b.edge_attr, b.batch), b.y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip_norm))  # norm before clipping
            for g in opt.param_groups:
                g["lr"] = lr_at(step + 1)
            opt.step()
            ema.update_parameters(model)
            step += 1
            run_loss, n_loss = run_loss + loss.item(), n_loss + 1
            g_sum, g_max = g_sum + gnorm, max(g_max, gnorm)
            if step == 1 and a.readout == "sumbnlin":  # the EMA copy must carry the trained batch-norm statistics
                assert torch.equal(ema.module.decoder[0].running_mean, model.decoder[0].running_mean)
            if step % 5000 == 0 or step == a.steps:
                print(f"step {step} train_mse {run_loss / n_loss:.4f} {time.time() - t0:.0f}s "
                      f"gnorm_mean {g_sum / n_loss:.3g} gnorm_max {g_max:.3g} lr {lr_at(step):.3g}", flush=True)
                run_loss, n_loss, g_sum, g_max = 0.0, 0, 0.0, 0.0
                if not math.isfinite(loss.item()):
                    print("non-finite loss; training continues as in BOOM", flush=True)
            if step % a.ckpt_every == 0 and step < a.steps:
                torch.save(dict(model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), step=step,
                                resumed=resumed, rng=torch.get_rng_state()), ckpt + ".tmp")
                os.replace(ckpt + ".tmp", ckpt)
            if step >= a.steps:
                break
    for s in ("val", "id", "ood"):
        pred = predict(ema.module, sets[s], dev) * sd + mu
        pd.DataFrame({"smiles": sets[s].smiles, "y": pred}).to_csv(osp.join(a.out_dir, f"{s}_preds.csv"), index=False)
    val_rmse = float(np.sqrt(np.mean((pd.read_csv(osp.join(a.out_dir, "val_preds.csv")).y.to_numpy()
                                      - df[df.split == "val"].y.to_numpy()) ** 2)))
    recipe = dict(peak_lr=a.lr, clip_norm=a.clip_norm, warmup_steps=warmup, end_lr=a.end_lr, schedule="linear warm-up, linear decay")
    json.dump(dict(task=a.task, readout=a.readout, seed=a.seed, steps=step, n_params=n_params, arch=ARCH, recipe=recipe, resumed=resumed,
                   val_rmse=val_rmse, seconds=time.time() - t0, torch=torch.__version__), open(osp.join(a.out_dir, "run.json"), "w"), indent=1)
    print(f"finished: val RMSE {val_rmse:.4g}", flush=True)
    if osp.exists(ckpt):
        os.remove(ckpt)


if __name__ == "__main__":
    main()
