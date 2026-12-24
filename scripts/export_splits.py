"""Write per-task train/val/id/ood CSVs (columns smiles,y) for external models (official
Chemprop v2, Uni-Mol, GEM, MolRuleLoss...). Their predictions come back via import_preds.py.

    python scripts/export_splits.py --out export
"""
import argparse
import os
import os.path as osp
import sys

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))
from addood.data import TASKS, load_task  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="*", default=TASKS)
    ap.add_argument("--out", default="export")
    ap.add_argument("--max-mols", type=int, default=None)
    args = ap.parse_args()
    for task in args.tasks:
        df = load_task(task, args.max_mols)
        d = osp.join(args.out, task)
        os.makedirs(d, exist_ok=True)
        for s in ("train", "val", "id", "ood"):
            df[df.split == s][["smiles", "y"]].to_csv(osp.join(d, f"{s}.csv"), index=False)
        print(task, df.split.value_counts().to_dict())


if __name__ == "__main__":
    main()
