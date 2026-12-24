"""Run a grid of (task, model, seed) jobs, skipping finished ones. Jobs run sequentially in this
process's GPU; launch several copies with --shard i/n to fill multiple GPUs or share one.

    python scripts/run_grid.py --grid main
    CUDA_VISIBLE_DEVICES=0 python scripts/run_grid.py --grid main --shard 0/2 &
    CUDA_VISIBLE_DEVICES=1 python scripts/run_grid.py --grid main --shard 1/2 &
"""
import argparse
import itertools
import os
import os.path as osp
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from addood.data import COMBO_TASKS, QM9_PROPS, SIZE_SPLIT_TASKS, SIZE_TASKS, SYN_TASKS  # noqa: E402
from addood.train import main as train_main  # noqa: E402

BOOM = ["10k_density", "10k_hof"] + [f"qm9_{p}" for p in QM9_PROPS]
SYNTH = ["10k_logp", "10k_mr", "10k_logp_nl", "qm9_logp"]
MAIN_MODELS = ["dmpnn_mean", "dmpnn_sum", "add_brics", "add_env1", "add_env2", "ratio_brics",
               "ridge_brics", "ridge_env1", "ridge_env2", "rf_ecfp", "blt_ecfp"]
ABLATIONS = ["add_brics_noeps", "add_brics_eps2", "add_none"]

GRIDS = {
    # Fig.1 / week-1 evidence: compression of standard heads vs. dumb additive baseline
    "week1": dict(tasks=["10k_hof", "qm9_alpha", "qm9_cv", "10k_logp"],
                  models=["dmpnn_mean", "ridge_brics", "ridge_env1", "add_brics"], seeds=[0]),
    "main": dict(tasks=BOOM + SYNTH, models=MAIN_MODELS, seeds=[0, 1, 2]),
    "ablation": dict(tasks=["10k_hof", "qm9_alpha", "qm9_cv", "10k_logp_nl"], models=ABLATIONS, seeds=[0, 1, 2]),
    # Exp. A: does fragment locality matter anywhere? add_none = same head, no locality
    "none_full": dict(tasks=BOOM + SYNTH, models=["add_none"], seeds=[0, 1, 2]),
    # Control: equal capacity (dmpnn_sum_w) + longer training + 5 seeds. Run with
    #   --epochs 300 --patience 30 --out runs_ctrl
    "ctrl": dict(tasks=["10k_hof", "10k_mr", "qm9_alpha", "qm9_cv", "qm9_zpve"],
                 models=["dmpnn_sum", "dmpnn_sum_w", "add_env1", "add_env2", "add_none"], seeds=[0, 1, 2, 3, 4]),
    # Mechanism checks (run with --out runs_extra; compared against dmpnn_* in runs/ at the same budget)
    "size": dict(tasks=["10k_hof", "10k_mr", "10k_logp", "10k_density", "qm9_alpha", "qm9_cv", "qm9_zpve"],
                 models=["dmpnn_mean_n"], seeds=[0, 1, 2]),
    "arch": dict(tasks=["10k_hof", "10k_mr", "10k_density", "qm9_alpha", "qm9_cv", "qm9_zpve"],
                 models=["gin_mean", "gin_sum", "gin_sum_w", "gin_add"], seeds=[0, 1, 2]),
    # Homologous series: train on short chains, test on much longer ones (--epochs 300 --patience 50 --out runs_alk)
    "alkane": dict(tasks=["alkane_mr"],
                   models=["dmpnn_mean", "dmpnn_sum", "dmpnn_mean_n", "gin_mean", "gin_sum", "gin_sum_w", "gin_add",
                           "add_env1", "add_none", "ridge_env1"], seeds=[0, 1, 2, 3, 4]),
    # Size-matched label OOD vs size OOD (see PREREGISTRATION_size.md); run with --out runs_size
    "sizeexp": dict(tasks=SIZE_SPLIT_TASKS,
                    models=["dmpnn_mean", "dmpnn_mean_n", "dmpnn_sum", "add_env1", "add_none"], seeds=[0, 1, 2]),
    # Is the bounded correction eps a liability on (near-)additive labels? (run with --out runs_extra)
    "noeps": dict(tasks=["10k_hof", "10k_mr", "10k_logp", "10k_logp_nl", "qm9_alpha", "qm9_cv", "qm9_zpve"],
                  models=["add_env1_noeps", "add_none_noeps"], seeds=[0, 1, 2]),
    # P1-a: mean + per-element counts (see PREREGISTRATION_p1.md); run with --out runs_p1
    "comp": dict(tasks=[t if k == "orig" else f"{t}@{k}" for t in SIZE_TASKS for k in ("orig", "sizematch", "sizeood")],
                 models=["dmpnn_mean_c"], seeds=[0, 1, 2]),
    # PREREGISTRATION_abc.md, run with --out runs_abc. E-C: which counts close the mean-sum gap?
    "abc_c": dict(tasks=[t if k == "orig" else f"{t}@{k}" for t in ("qm9_alpha", "qm9_cv", "qm9_zpve")
                         for k in ("orig", "sizematch", "sizeood")],
                  models=["dmpnn_mean", "dmpnn_mean_n", "dmpnn_mean_nh", "dmpnn_mean_ce", "dmpnn_mean_c", "dmpnn_sum"],
                  seeds=[0, 1, 2]),
    # E-B: synthetic non-additivity sweep (ridge_env1 is deterministic: seed 0 only, grid abc_b_ridge)
    "abc_b": dict(tasks=SYN_TASKS, models=["dmpnn_mean", "dmpnn_mean_n", "dmpnn_mean_c", "dmpnn_sum", "dmpnn_sumlin"],
                  seeds=[0, 1, 2]),
    "abc_b_ridge": dict(tasks=SYN_TASKS, models=["ridge_env1"], seeds=[0]),
    # Exp. B: OOD = new combinations of seen local environments (fragment-combination holdout)
    "combo": dict(tasks=COMBO_TASKS, models=["add_env1", "add_env2", "add_brics", "add_none",
                                             "dmpnn_sum", "dmpnn_mean", "ridge_env1"], seeds=[0, 1, 2]),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default="main", choices=sorted(GRIDS))
    ap.add_argument("--tasks", nargs="*")
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--seeds", nargs="*", type=int)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--queue", default=None,
                    help="work-stealing mode: directory of lock dirs shared by all workers (longest jobs first)")
    args, passthrough = ap.parse_known_args()  # anything else goes to addood.train

    g = GRIDS[args.grid]
    jobs = list(itertools.product(args.tasks or g["tasks"], args.models or g["models"], args.seeds or g["seeds"]))
    k, n = map(int, args.shard.split("/"))
    jobs = jobs[k::n]
    if args.queue:  # longest-processing-time-first: big QM9 training sets before 10k ones
        os.makedirs(args.queue, exist_ok=True)
        jobs = sorted(jobs, key=lambda j: (not j[0].startswith("qm9"), "@sizeood" in j[0]))
    print(f"{len(jobs)} jobs in shard {args.shard}")
    failed = []
    for task, model, seed in jobs:
        if args.queue and not args.dry_run:
            try:
                os.mkdir(osp.join(args.queue, f"{task}__{model}__{seed}"))
            except FileExistsError:
                continue  # another worker took it
        argv = ["--task", task, "--model", model, "--seed", str(seed)] + passthrough
        if args.dry_run:
            print("python -m addood.train " + " ".join(argv))
            continue
        try:
            train_main(argv)
        except Exception:
            traceback.print_exc()
            failed.append((task, model, seed))
    if failed:
        print("FAILED:", failed)
        sys.exit(1)


if __name__ == "__main__":
    main()
