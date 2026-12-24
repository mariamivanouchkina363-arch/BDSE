"""Run the official Chemprop CLI with the extra `addsum` aggregation registered (and, for CheMeleon, the requested
aggregation instead of the hard-coded mean; see build_model below).

    python scripts/chemprop_plug.py train ... --aggregation addsum --ffn-num-layers 0
    python scripts/chemprop_plug.py predict ...
"""
import os.path as osp
import sys

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
import addood_chemprop_agg  # noqa: E402,F401  (registers `addsum`)
import chemprop.cli.train as cli_train  # noqa: E402
from chemprop.cli.main import main  # noqa: E402
from chemprop.nn import AggregationRegistry  # noqa: E402

_build_model = cli_train.build_model


def build_model(args, *a, **kw):
    """Chemprop 2.2.4 builds the aggregation of a CheMeleon model as `mean` whatever --aggregation says
    (cli/train.py, build_model). Gate 3 of PREREGISTRATION_gate.md swaps the readout, so while the model is built the
    name `mean` points to the requested aggregation; everything else is the official code path, and a `mean` run is
    unchanged. Runs without --from-foundation are not touched."""
    if args.from_foundation is None or args.aggregation == "mean":
        return _build_model(args, *a, **kw)
    mean = AggregationRegistry["mean"]
    AggregationRegistry["mean"] = AggregationRegistry[args.aggregation]
    try:
        return _build_model(args, *a, **kw)
    finally:
        AggregationRegistry["mean"] = mean


cli_train.build_model = build_model

if __name__ == "__main__":
    main()
