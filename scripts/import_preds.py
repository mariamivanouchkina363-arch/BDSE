"""Turn an external model's predictions into a runs/<task>/<model>/seed<k>/ entry so that
analyze.py treats it like any other model.

The prediction files need a SMILES column and a prediction column; rows are matched by SMILES.
Usually you pass the id and ood prediction files (train/val optional).

    python scripts/import_preds.py --task qm9_alpha --model chemprop_v2 --seed 0 \
        --preds ext/qm9_alpha/id_preds.csv ext/qm9_alpha/ood_preds.csv --pred-col y
"""
import argparse
import json
import os
import os.path as osp
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))
from addood.data import load_task  # noqa: E402
from addood.metrics import compression, evaluate  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--preds", nargs="+", required=True)
    ap.add_argument("--smiles-col", default="smiles")
    ap.add_argument("--pred-col", default="pred")
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()

    df = load_task(args.task)
    preds = pd.concat([pd.read_csv(p) for p in args.preds])
    preds = preds.drop_duplicates(args.smiles_col).set_index(args.smiles_col)[args.pred_col]
    pred = df.smiles.map(preds).to_numpy(float)
    has = ~np.isnan(pred)
    y, split = df.y.to_numpy(float), df.split.to_numpy()
    missing = {s: int(((split == s) & ~has).sum()) for s in ("id", "ood")}
    if any(missing.values()):
        print(f"warning: missing predictions {missing}")

    metrics = evaluate(y[has], pred[has], split[has])
    ood = (split == "ood") & has
    metrics["ood_compression"] = compression(y[split == "train"], y[ood], pred[ood])
    metrics.update({"task": args.task, "model": args.model, "seed": args.seed,
                    "config": {"kind": "external"}, "info": {"sources": args.preds, "missing": missing}})
    out = osp.join(args.out, args.task, args.model, f"seed{args.seed}")
    os.makedirs(out, exist_ok=True)
    with open(osp.join(out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=1)
    np.savez_compressed(osp.join(out, "preds.npz"), smiles=df.smiles.to_numpy()[has].astype(str),
                        y=y[has], pred=pred[has], split=split[has].astype(str))
    print(f"{out}: ID rmse {metrics.get('id', {}).get('rmse')}  OOD rmse {metrics.get('ood', {}).get('rmse')}")


if __name__ == "__main__":
    main()
