"""Candidate X4/X6 readouts for Chemprop 2.2.4. No training or data I/O."""
import math

import torch
from torch import nn
from chemprop.models import MPNN
from chemprop.nn import RegressionFFN
from chemprop.nn.agg import Aggregation, AggregationRegistry


def counts(H, batch):
    # Chemprop collates nonempty graphs, with contiguous molecule indices.
    return torch.bincount(batch, minlength=1).to(dtype=H.dtype).unsqueeze(1)


def reduce_sum(H, batch, n):
    return H.new_zeros((n, H.shape[1])).index_add_(0, batch, H)


def reduce_max(H, batch, n):
    return H.new_full((n, H.shape[1]), -torch.inf).scatter_reduce_(
        0, batch.unsqueeze(1).expand_as(H), H, reduce="amax", include_self=True
    )


@AggregationRegistry.register("icml_mean_size")
class MeanWithSize(Aggregation):
    """Emit mean features and the dimensionless n/n_bar in a separate column."""
    def __init__(self, dim=0, n_bar=1.0, **kwargs):
        super().__init__(dim, **kwargs)
        if dim != 0 or not math.isfinite(n_bar) or n_bar <= 0:
            raise ValueError("require dim=0 and positive finite train-only n_bar")
        self.n_bar = float(n_bar)
        self.hparams["n_bar"] = self.n_bar

    def forward(self, H, batch):
        n = counts(H, batch)
        h = reduce_sum(H, batch, len(n)) / n
        return torch.cat((h, n / self.n_bar), dim=-1)


class H1RegressionFFN(RegressionFFN):
    """Scale the default scalar FFN after BN and nonlinear layers, not before."""
    def __init__(self, n_tasks=1, input_dim=300, hidden_dim=300, n_layers=1, dropout=0.0,
                 activation="relu", criterion=None, task_weights=None, threshold=None,
                 output_transform=None):
        if n_tasks != 1:
            raise ValueError("X4 H1 is a single-target regressor")
        super().__init__(n_tasks=n_tasks, input_dim=input_dim, hidden_dim=hidden_dim,
                         n_layers=n_layers, dropout=dropout, activation=activation,
                         criterion=criterion, task_weights=task_weights, threshold=threshold,
                         output_transform=output_transform)
        self.input_bn = nn.BatchNorm1d(input_dim)
        self.bias = nn.Parameter(torch.zeros(()))

    def forward(self, Z):
        h, scale = Z[:, :-1], Z[:, -1:]
        return self.output_transform(scale * self.ffn(self.input_bn(h)) + self.bias)

    train_step = forward

    def encode(self, Z, i=-1):
        return super().encode(self.input_bn(Z[:, :-1]), i)


@AggregationRegistry.register("icml_max")
class MaxAggregation(Aggregation):
    def forward(self, H, batch):
        return reduce_max(H, batch, len(counts(H, batch)))


@AggregationRegistry.register("icml_multiagg")
class MultiAggregation(Aggregation):
    """Concatenate mean, sum, max, population std in this order."""
    def forward(self, H, batch):
        n = counts(H, batch)
        s = reduce_sum(H, batch, len(n))
        mean = s / n
        centered = H - mean[batch]
        var = reduce_sum(centered.square(), batch, len(n)) / n
        # Do not take sqrt's singular derivative at 0; singleton std is 0.
        std = torch.where(var > 0, var.clamp_min(torch.finfo(var.dtype).tiny).sqrt(), 0.0)
        return torch.cat((mean, s, reduce_max(H, batch, len(n)), std), dim=-1)


@AggregationRegistry.register("icml_pma")
class PMAAggregation(Aggregation):
    """PMA with one learned seed and four heads; do not attend to padding."""
    def __init__(self, dim=0, d_h=300, heads=4, **kwargs):
        super().__init__(dim, **kwargs)
        if dim != 0 or heads != 4 or d_h % heads:
            raise ValueError("PMA requires dim=0 and width divisible by four heads")
        self.hparams.update(d_h=d_h, heads=heads)
        self.seed = nn.Parameter(torch.empty(1, 1, d_h).normal_(std=d_h ** -0.5))
        self.pre = nn.Sequential(nn.Linear(d_h, d_h), nn.ReLU(), nn.Linear(d_h, d_h))
        self.attn = nn.MultiheadAttention(d_h, heads, batch_first=True)
        self.norm1 = nn.LayerNorm(d_h)
        self.post = nn.Sequential(nn.Linear(d_h, d_h), nn.ReLU(), nn.Linear(d_h, d_h))
        self.norm2 = nn.LayerNorm(d_h)

    def forward(self, H, batch):
        order = torch.argsort(batch, stable=True)
        batch = batch[order]
        n = torch.bincount(batch)
        width = int(n.max())
        starts = (n.cumsum(0) - n)[batch]
        positions = torch.arange(batch.numel(), device=batch.device) - starts
        padded = H.new_zeros((len(n), width, H.shape[-1]))
        padded[batch, positions] = self.pre(H[order])
        mask = torch.arange(width, device=batch.device)[None, :] >= n[:, None]
        seed = self.seed.expand(len(n), -1, -1)
        attended = self.attn(seed, padded, padded, key_padding_mask=mask, need_weights=False)[0]
        z = self.norm1(seed + attended)
        return self.norm2(z + self.post(z)).squeeze(1)


def build_regression_mpnn(message_passing, kind, *, n_bar=None, predictor_kwargs=None,
                          mpnn_kwargs=None):
    """Build an official MPNN with one candidate readout, no global patches.

    A3 runner must compute n_bar from training graphs and pass it explicitly.
    Global molecular descriptors are outside the planned comparisons.
    """
    d = message_passing.output_dim
    predictor_kwargs = dict(predictor_kwargs or {})
    mpnn_kwargs = dict(mpnn_kwargs or {})
    if mpnn_kwargs.pop("batch_norm", False):
        raise ValueError("do not add outer BN; H1 owns its mean-feature BN")
    if kind == "cp_nmlp":
        if n_bar is None:
            raise ValueError("explicit train-only n_bar is required")
        agg = MeanWithSize(n_bar=n_bar)
        pred = H1RegressionFFN(input_dim=d, **predictor_kwargs)
    else:
        if kind == "cp_max":
            agg, width = MaxAggregation(), d
        elif kind == "cp_pma":
            agg, width = PMAAggregation(d_h=d), d
        elif kind == "cp_multiagg":
            agg, width = MultiAggregation(), 4 * d
        else:
            raise ValueError(f"unknown candidate readout: {kind}")
        pred = RegressionFFN(input_dim=width, **predictor_kwargs)
    return MPNN(message_passing, agg, pred, batch_norm=False, **mpnn_kwargs)
