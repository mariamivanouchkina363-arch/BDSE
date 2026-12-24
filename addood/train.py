"""Train/evaluate one (task, model, seed) and write runs/<task>/<model>/seed<k>/{metrics.json,preds.npz}.

    python -m addood.train --task qm9_alpha --model add_brics --seed 0
"""
import argparse
import json
import os
import os.path as osp
import pickle
import time
from functools import partial
from multiprocessing import Pool

import numpy as np
import torch

from . import baselines
from .data import ROOT, load_task
from .featurize import collate, featurize, to_device
from .metrics import evaluate
from .models import build_model

MODELS = {
    # baselines sharing our encoder: chemprop-style pooled MLP readout
    "dmpnn_mean": dict(kind="gnn", head="mlp", agg="mean", scheme="none"),
    "dmpnn_sum": dict(kind="gnn", head="mlp", agg="sum", scheme="none"),
    # capacity control: hidden=432 gives 606,961 parameters vs 608,403 for the two-encoder additive models
    "dmpnn_sum_w": dict(kind="gnn", head="mlp", agg="sum", scheme="none", hidden=432),
    "dmpnn_mean_w": dict(kind="gnn", head="mlp", agg="mean", scheme="none", hidden=432),
    # diagnostic: mean readout + explicit atom count (does restoring size information fix extrapolation?)
    "dmpnn_mean_n": dict(kind="gnn", head="mlp", agg="mean", scheme="none", size_feat=True),
    "dmpnn_mean_c": dict(kind="gnn", head="mlp", agg="mean", scheme="none", comp_feat=True),
    # E-C (PREREGISTRATION_abc.md): is the element-count effect the H count?
    "dmpnn_mean_nh": dict(kind="gnn", head="mlp", agg="mean", scheme="none", size_feat=True, hcount_feat=True),
    "dmpnn_mean_ce": dict(kind="gnn", head="mlp", agg="mean", scheme="none", elem_feat=True),
    # E-B: sum -> BatchNorm -> single linear layer (no MLP after the sum)
    "dmpnn_sumlin": dict(kind="gnn", head="mlp", agg="sum", scheme="none", bn=True, ffn_layers=1),
    # second architecture family (GIN with edge features): readout comparison is architecture-independent?
    "gin_mean": dict(kind="gnn", head="mlp", agg="mean", scheme="none", enc="gin"),
    "gin_sum": dict(kind="gnn", head="mlp", agg="sum", scheme="none", enc="gin"),
    "gin_sum_w": dict(kind="gnn", head="mlp", agg="sum", scheme="none", enc="gin", hidden=428),  # 1,325,092 params
    "gin_add": dict(kind="gnn", head="additive", scheme="none", eps_bound=0.5, enc="gin"),
    # ours: fragment contributions + bounded correction
    "add_brics": dict(kind="gnn", head="additive", scheme="brics", eps_bound=0.5),
    "add_env1": dict(kind="gnn", head="additive", scheme="env1", frag_depth=1, eps_bound=0.5),
    "add_env2": dict(kind="gnn", head="additive", scheme="env2", frag_depth=2, eps_bound=0.5),
    "ratio_brics": dict(kind="gnn", head="ratio", scheme="brics", eps_bound=0.5),
    # ablations
    "add_brics_noeps": dict(kind="gnn", head="additive", scheme="brics", eps_bound=0.0),
    "add_brics_eps2": dict(kind="gnn", head="additive", scheme="brics", eps_bound=2.0),
    "add_none": dict(kind="gnn", head="additive", scheme="none", eps_bound=0.5),
    # pure additive (no bounded correction): exact extrapolation for exactly additive labels (see THEORY.md, Prop. 3)
    "add_env1_noeps": dict(kind="gnn", head="additive", scheme="env1", frag_depth=1, eps_bound=0.0),
    "add_none_noeps": dict(kind="gnn", head="additive", scheme="none", eps_bound=0.0),
    # non-GNN baselines
    "ridge_brics": dict(kind="ridge", scheme="brics"),
    "ridge_env1": dict(kind="ridge", scheme="env1"),
    "ridge_env2": dict(kind="ridge", scheme="env2"),
    "rf_ecfp": dict(kind="rf"),
    "blt_ecfp": dict(kind="blt"),
}


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_graphs(task, smiles, scheme, workers, cache):
    path = osp.join(ROOT, "cache", f"{task}_{scheme}.pkl")
    if cache and osp.exists(path):
        with open(path, "rb") as f:
            graphs = pickle.load(f)
        if len(graphs) == len(smiles):
            return graphs
    fn = partial(featurize, scheme=scheme)
    if workers > 1:
        with Pool(workers) as pool:
            graphs = pool.map(fn, smiles, chunksize=256)
    else:
        graphs = [fn(s) for s in smiles]
    if cache:
        os.makedirs(osp.dirname(path), exist_ok=True)
        tmp = f"{path}.{os.getpid()}.tmp"  # atomic: parallel shards may cache the same task
        with open(tmp, "wb") as f:
            pickle.dump(graphs, f, protocol=4)
        os.replace(tmp, path)
    return graphs


class _Collate:
    def __init__(self, graphs, y):
        self.graphs, self.y = graphs, y

    def __call__(self, idx):
        return collate([self.graphs[i] for i in idx], None if self.y is None else self.y[idx])


def _loader(graphs, idx, y, batch_size, shuffle, workers, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.utils.data.DataLoader(
        np.asarray(idx), batch_size=batch_size, shuffle=shuffle, generator=g,
        collate_fn=_Collate(graphs, y), num_workers=workers, persistent_workers=workers > 0)


def predict(model, graphs, idx, device, batch_size, workers):
    model.eval()
    preds, aux_all = [], {}
    with torch.no_grad():
        for batch in _loader(graphs, idx, None, batch_size, False, workers, 0):
            p, aux = model(to_device(batch, device))
            preds.append(p.float().cpu())
            for k, v in aux.items():
                aux_all.setdefault(k, []).append(v.float().cpu())
    return torch.cat(preds).numpy(), {k: torch.cat(v).numpy() for k, v in aux_all.items()}


def train_gnn(df, cfg, args, device, log):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    smiles, y, split = df.smiles.tolist(), df.y.to_numpy(np.float64), df.split.to_numpy()
    graphs = get_graphs(args.task, smiles, cfg["scheme"], args.feat_workers, args.max_mols is None)
    tr, va = np.where(split == "train")[0], np.where(split == "val")[0]
    mu, sd = y[tr].mean(), y[tr].std()
    # Centering forces an additive head's scalar intercept to travel to -mu/sd, which Adam does at
    # ~lr per step and the size-dependent contributions cannot absorb; scale-only keeps intercept ~0.
    if args.center == "no" or (args.center == "auto" and cfg.get("head") == "additive"):
        mu = 0.0
    ys = ((y - mu) / sd).astype(np.float32)

    hp = {k: v for k, v in cfg.items() if k not in ("kind", "scheme", "hidden")}
    model = build_model(hidden=cfg.get("hidden", args.hidden), depth=args.depth, dropout=args.dropout, **hp).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    steps_per_epoch = int(np.ceil(len(tr) / args.batch_size))
    warm, total = 2 * steps_per_epoch, max(args.epochs * steps_per_epoch, 1)

    def lr_lambda(step):  # chemprop's Noam-like schedule: 0.1x -> 1x warmup, then exp decay to 0.1x
        if step < warm:
            return 0.1 + 0.9 * step / max(warm, 1)
        return 0.1 ** ((step - warm) / max(total - warm, 1))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    loader = _loader(graphs, tr, ys, args.batch_size, True, args.workers, args.seed)
    best, best_state, bad = float("inf"), None, 0
    for epoch in range(args.epochs):
        model.train()
        t0, tot, cnt = time.time(), 0.0, 0
        for batch in loader:
            batch = to_device(batch, device)
            pred, aux = model(batch)
            loss = torch.mean((pred - batch["y"]) ** 2)
            if "eps" in aux and args.eps_l2 > 0:
                loss = loss + args.eps_l2 * torch.mean(aux["eps"] ** 2)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(batch["y"])
            cnt += len(batch["y"])
        pv, _ = predict(model, graphs, va, device, args.eval_batch_size, args.workers)
        val_rmse = float(np.sqrt(np.mean((pv * sd + mu - y[va]) ** 2)))
        log.append({"epoch": epoch, "train_loss": tot / cnt, "val_rmse": val_rmse, "sec": time.time() - t0})
        print(f"  epoch {epoch:3d} loss {tot / cnt:.4f} val_rmse {val_rmse:.4f} ({time.time() - t0:.1f}s)", flush=True)
        if val_rmse < best:
            best, bad = val_rmse, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if args.patience and bad >= args.patience:
                break
    model.load_state_dict(best_state)
    p, aux = predict(model, graphs, np.arange(len(y)), device, args.eval_batch_size, args.workers)
    extra = {k: v * sd for k, v in aux.items()}  # components in label units (mean goes to the bias)
    return p * sd + mu, extra, {"n_params": sum(q.numel() for q in model.parameters())}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=20, help="early-stop patience on val RMSE (0 = off)")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--eval-batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=300)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--eps-l2", type=float, default=1e-2, help="penalty pushing signal into the additive part")
    ap.add_argument("--eps-bound", type=float, default=None, help="override epsilon bound (units of train std)")
    ap.add_argument("--center", default="auto", choices=["auto", "yes", "no"],
                    help="subtract the train mean from targets; auto = not for the additive head")
    ap.add_argument("--max-mols", type=int, default=None, help="subsample the task (smoke tests)")
    ap.add_argument("--workers", type=int, default=0, help="DataLoader workers")
    ap.add_argument("--feat-workers", type=int, default=1, help="processes for featurisation")
    ap.add_argument("--rf-trees", type=int, default=500)
    ap.add_argument("--blt-epochs", type=int, default=200)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    out = osp.join(args.out, args.task, args.model, f"seed{args.seed}")
    if osp.exists(osp.join(out, "metrics.json")) and not args.overwrite:
        print(f"skip {out} (exists)")
        return
    os.makedirs(out, exist_ok=True)
    cfg = dict(MODELS[args.model])
    if args.eps_bound is not None and "eps_bound" in cfg:
        cfg["eps_bound"] = args.eps_bound
    device = pick_device(args.device)
    df = load_task(args.task, args.max_mols, seed=0)
    smiles, y, split = df.smiles.tolist(), df.y.to_numpy(np.float64), df.split.to_numpy()
    print(f"[{args.task} | {args.model} | seed {args.seed}] n={len(df)} "
          f"{dict(zip(*np.unique(split, return_counts=True)))} device={device}", flush=True)

    t0, log, extra, info = time.time(), [], {}, {}
    kind = cfg["kind"]
    if kind == "gnn":
        pred, extra, info = train_gnn(df, cfg, args, device, log)
    elif kind == "ridge":
        pred, info = baselines.run_ridge(smiles, y, split, cfg["scheme"])
    elif kind == "rf":
        pred, info = baselines.run_rf(smiles, y, split, args.seed, args.rf_trees)
    elif kind == "blt":
        pred, info = baselines.run_blt(smiles, y, split, args.seed, device, epochs=args.blt_epochs)
    else:
        raise ValueError(kind)

    metrics = evaluate(y, np.asarray(pred, np.float64), split)
    metrics.update({"task": args.task, "model": args.model, "seed": args.seed, "config": cfg,
                    "args": vars(args), "info": info, "seconds": time.time() - t0})
    with open(osp.join(out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=1)
    np.savez_compressed(osp.join(out, "preds.npz"), smiles=np.array(smiles), y=y, pred=pred,
                        split=split.astype(str), **extra)
    if log:
        import pandas as pd
        pd.DataFrame(log).to_csv(osp.join(out, "train_log.csv"), index=False)
    o = metrics.get("ood", {})
    c = metrics.get("ood_compression", {})
    print(f"done in {time.time() - t0:.0f}s  ID rmse {metrics.get('id', {}).get('rmse', float('nan')):.4f}  "
          f"OOD rmse {o.get('rmse', float('nan')):.4f}  slope {c.get('slope', float('nan')):.3f}", flush=True)


if __name__ == "__main__":
    main()
