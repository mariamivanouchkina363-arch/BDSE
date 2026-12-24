"""Chemprop CLI wrapper for Exp D1 (Gate 2 equal-budget tuning of cp_max, cp_pma, cp_multiagg).

Imports archived icml_readouts (registering icml_max, icml_pma, icml_multiagg for predict)
and hooks cli_train.build_model when EXPD1_KIND is set so Gate 2 dynamic hidden dims
(200, 300, 500) flow cleanly into build_regression_mpnn without modifying archived scripts.
"""
import os
import os.path as osp
import sys

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
import addood_chemprop_agg  # noqa: E402,F401
import icml_readouts  # noqa: E402
import chemprop.cli.train as cli_train  # noqa: E402
from chemprop.cli.main import main  # noqa: E402

_orig_build_model = cli_train.build_model


def _expd1_build_model(args, train_dset, unscale, transforms):
    kind = os.environ.get("EXPD1_KIND")
    if not kind:
        return _orig_build_model(args, train_dset, unscale, transforms)
    base = _orig_build_model(args, train_dset, unscale, transforms)
    # args.ffn_hidden_dim may be a single int or a 1-element list/tuple depending on CLI parse
    hdim = args.ffn_hidden_dim[0] if isinstance(args.ffn_hidden_dim, (list, tuple)) else int(args.ffn_hidden_dim)
    return icml_readouts.build_regression_mpnn(
        base.message_passing,
        kind,
        predictor_kwargs=dict(
            hidden_dim=hdim,
            n_layers=args.ffn_num_layers,
            dropout=args.dropout,
            activation=cli_train.parse_activation(
                cli_train._ACTIVATION_FUNCTIONS[args.activation], args.activation_args
            ),
            output_transform=unscale,
        ),
        mpnn_kwargs=dict(
            warmup_epochs=args.warmup_epochs,
            init_lr=args.init_lr,
            max_lr=args.max_lr,
            final_lr=args.final_lr,
            X_d_transform=transforms[0],
        ),
    )


cli_train.build_model = _expd1_build_model

if __name__ == "__main__":
    main()
