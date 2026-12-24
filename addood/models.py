"""D-MPNN encoder with three heads.

MLPHead      : chemprop-style  y = MLP(pool_v h_v)                      (baseline)
AdditiveHead : y = sum_v c(h_v^frag) + b + B * tanh(e(mean_v h_v^full))  (ours)
               h^frag is computed on the graph with fragment-boundary bonds removed, so
               sum_{v in f} c(h_v^frag) = w(f) depends on the fragment f alone, i.e.
               y = sum_f n_f w(f) + bounded correction.
RatioHead    : y = sum_v a(h_v^frag) / sum_v softplus(d(h_v^frag)) + b + correction, for
               intensive labels that are ratios of additive quantities (density = mass / volume).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .featurize import ATOM_DIM, BOND_DIM, CHARGES, CHIRAL, CUT_DIM, DEGREES, ELEMENTS, NUM_HS

# columns of the atom feature vector (see featurize.atom_features): element one-hot first, then degree, charge, chirality, #H
N_ELEM = len(ELEMENTS) + 1
H_OFFSET = N_ELEM + len(DEGREES) + 1 + len(CHARGES) + 1 + len(CHIRAL) + 1


def scatter_sum(src, index, n):
    out = src.new_zeros((n,) + src.shape[1:])
    return out.index_add_(0, index, src)


def scatter_mean(src, index, n):
    cnt = scatter_sum(torch.ones_like(index, dtype=src.dtype), index, n).clamp(min=1)
    return scatter_sum(src, index, n) / cnt.unsqueeze(-1)


def mlp(d_in, hidden, d_out, layers=2, dropout=0.0):
    mods, d = [], d_in
    for _ in range(layers - 1):
        mods += [nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout)]
        d = hidden
    mods.append(nn.Linear(d, d_out))
    return nn.Sequential(*mods)


class DMPNN(nn.Module):
    """Directed bond message passing (Yang et al. 2019), edge e and its reverse are e and e ^ 1."""

    def __init__(self, hidden=300, depth=3, dropout=0.0, use_cut=False):
        super().__init__()
        self.use_cut = use_cut
        a_dim = ATOM_DIM + (CUT_DIM if use_cut else 0)
        self.depth = depth
        self.W_i = nn.Linear(a_dim + BOND_DIM, hidden, bias=False)
        self.W_h = nn.Linear(hidden, hidden, bias=False)
        self.W_o = nn.Linear(a_dim + hidden, hidden)
        self.drop = nn.Dropout(dropout)

    def forward(self, batch, graph):
        x = batch["x"]
        if self.use_cut:
            x = torch.cat([x, F.one_hot(batch["cut_deg"], CUT_DIM).to(x.dtype)], -1)
        g = batch[graph]
        src, dst, n = g["src"], g["dst"], x.shape[0]
        h0 = F.relu(self.W_i(torch.cat([x[src], g["ef"]], -1)))
        h = h0
        rev = torch.arange(src.numel(), device=src.device) ^ 1
        for _ in range(self.depth - 1):
            incoming = scatter_sum(h, dst, n)
            h = self.drop(F.relu(h0 + self.W_h(incoming[src] - h[rev])))
        incoming = scatter_sum(h, dst, n)
        return self.drop(F.relu(self.W_o(torch.cat([x, incoming], -1))))


class GINE(nn.Module):
    """GIN with edge features (Hu et al. 2020): a second architecture family for the readout comparison."""

    def __init__(self, hidden=300, depth=3, dropout=0.0, use_cut=False):
        super().__init__()
        self.use_cut = use_cut
        a_dim = ATOM_DIM + (CUT_DIM if use_cut else 0)
        self.inp = nn.Linear(a_dim, hidden)
        self.edge = nn.ModuleList([nn.Linear(BOND_DIM, hidden) for _ in range(depth)])
        self.mlps = nn.ModuleList([mlp(hidden, hidden, hidden, 2) for _ in range(depth)])
        self.eps = nn.Parameter(torch.zeros(depth))
        self.drop = nn.Dropout(dropout)

    def forward(self, batch, graph):
        x = batch["x"]
        if self.use_cut:
            x = torch.cat([x, F.one_hot(batch["cut_deg"], CUT_DIM).to(x.dtype)], -1)
        g = batch[graph]
        n = x.shape[0]
        h = F.relu(self.inp(x))
        for layer in range(len(self.mlps)):
            msg = F.relu(h[g["src"]] + self.edge[layer](g["ef"]))
            h = self.drop(F.relu(self.mlps[layer]((1 + self.eps[layer]) * h + scatter_sum(msg, g["dst"], n))))
        return h


def make_encoder(enc, hidden, depth, dropout, use_cut=False):
    return {"dmpnn": DMPNN, "gin": GINE}[enc](hidden, depth, dropout, use_cut=use_cut)


class MLPHead(nn.Module):
    def __init__(self, hidden=300, depth=3, dropout=0.0, agg="mean", ffn_layers=2, enc="dmpnn",
                 size_feat=False, comp_feat=False, hcount_feat=False, elem_feat=False, bn=False, **_):
        super().__init__()
        self.enc = make_encoder(enc, hidden, depth, dropout)
        self.agg = agg
        self.size_feat = size_feat  # diagnostic: hand the readout the atom count it would otherwise lose
        self.comp_feat = comp_feat  # diagnostic: per-element atom counts + total H count (superset of the size feature)
        self.hcount_feat = hcount_feat  # E-C: total implicit-H count only
        self.elem_feat = elem_feat  # E-C: per-element heavy-atom counts without the H count
        d_in = hidden + int(size_feat) + (N_ELEM + 1) * int(comp_feat) + int(hcount_feat) + N_ELEM * int(elem_feat)
        # E-B: bn=True with ffn_layers=1 is sum -> BatchNorm -> one linear layer (affine at inference)
        self.bn = nn.BatchNorm1d(d_in) if bn else None
        self.ffn = mlp(d_in, hidden, 1, ffn_layers, dropout)

    def forward(self, batch):
        h = self.enc(batch, "full")
        n = batch["n_mols"]
        if self.agg == "mean":
            z = scatter_mean(h, batch["mol"], n)
        elif self.agg == "sum":
            z = scatter_sum(h, batch["mol"], n)
        else:  # chemprop's "norm": sum / 100
            z = scatter_sum(h, batch["mol"], n) / 100.0
        if self.size_feat:
            n_atoms = scatter_sum(torch.ones_like(batch["mol"], dtype=h.dtype), batch["mol"], n)
            z = torch.cat([z, (n_atoms / 20.0).unsqueeze(-1)], -1)
        if self.comp_feat:
            x = batch["x"]
            h_count = (x[:, H_OFFSET:H_OFFSET + len(NUM_HS)] * torch.arange(len(NUM_HS), device=x.device, dtype=x.dtype)).sum(-1, keepdim=True)
            comp = scatter_sum(torch.cat([x[:, :N_ELEM], h_count], -1), batch["mol"], n)
            z = torch.cat([z, comp / 20.0], -1)
        if self.hcount_feat or self.elem_feat:
            x = batch["x"]
            if self.hcount_feat:
                h_count = (x[:, H_OFFSET:H_OFFSET + len(NUM_HS)] * torch.arange(len(NUM_HS), device=x.device, dtype=x.dtype)).sum(-1, keepdim=True)
                z = torch.cat([z, scatter_sum(h_count, batch["mol"], n) / 20.0], -1)
            if self.elem_feat:
                z = torch.cat([z, scatter_sum(x[:, :N_ELEM], batch["mol"], n) / 20.0], -1)
        if self.bn is not None:
            z = self.bn(z)
        return self.ffn(z).squeeze(-1), {}


class AdditiveHead(nn.Module):
    def __init__(self, hidden=300, depth=3, dropout=0.0, frag_depth=None, eps_bound=0.5,
                 ratio=False, enc="dmpnn", **_):
        super().__init__()
        self.enc_frag = make_encoder(enc, hidden, frag_depth or depth, dropout, use_cut=True)
        self.contrib = mlp(hidden, hidden, 1, 2, dropout)
        self.ratio = ratio
        if ratio:
            self.denom = mlp(hidden, hidden, 1, 2, dropout)
        self.bias = nn.Parameter(torch.zeros(()))
        self.eps_bound = eps_bound
        if eps_bound > 0:
            self.enc_full = make_encoder(enc, hidden, depth, dropout)
            self.eps = mlp(hidden, hidden, 1, 2, dropout)

    def forward(self, batch):
        n, mol = batch["n_mols"], batch["mol"]
        h = self.enc_frag(batch, "frag")
        c = self.contrib(h).squeeze(-1)
        add = scatter_sum(c, mol, n)
        if self.ratio:
            d = F.softplus(self.denom(h).squeeze(-1)) + 1e-3
            add = add / scatter_sum(d, mol, n)
        out = add + self.bias
        aux = {"additive": add}
        if self.eps_bound > 0:
            z = scatter_mean(self.enc_full(batch, "full"), mol, n)
            eps = self.eps_bound * torch.tanh(self.eps(z).squeeze(-1))
            out = out + eps
            aux["eps"] = eps
        return out, aux


def build_model(head, **kw):
    if head == "mlp":
        return MLPHead(**kw)
    if head == "additive":
        return AdditiveHead(**kw)
    if head == "ratio":
        return AdditiveHead(ratio=True, **kw)
    raise ValueError(head)
