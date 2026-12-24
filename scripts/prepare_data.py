"""Download raw data, build every task split and featurisation cache once (in parallel).

    python scripts/prepare_data.py              # all tasks
    python scripts/prepare_data.py --tasks 10k_hof qm9_alpha --no-graphs
"""
import argparse
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from addood.data import TASKS, load_10k, load_qm9, load_task  # noqa: E402
from addood.train import get_graphs  # noqa: E402

SCHEMES = ["none", "brics", "env1", "env2"]


def _split(task):
    df = load_task(task)
    return task, df.split.value_counts().to_dict()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="*", default=TASKS)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--no-graphs", action="store_true", help="skip the featurisation cache")
    args = ap.parse_args()

    load_10k()
    if any(t.startswith("qm9") for t in args.tasks):
        print("QM9 source:", load_qm9().source.iloc[0])
    with Pool(args.workers) as pool:  # the 1-D KDE over 134k QM9 labels takes minutes per task
        for task, counts in pool.imap_unordered(_split, args.tasks):
            print(f"split {task}: {counts}", flush=True)
    if args.no_graphs:
        return
    for task in args.tasks:
        smiles = load_task(task).smiles.tolist()
        for scheme in SCHEMES:
            get_graphs(task, smiles, scheme, args.workers, cache=True)
            print(f"graphs {task}/{scheme}", flush=True)


if __name__ == "__main__":
    main()
