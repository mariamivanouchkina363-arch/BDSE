"""Dense SchNet (Schutt et al. 2017) for QM9-sized molecules, with three readouts compared in the paper.

    add  : y = sum_i MLP(x_i) + b            (the standard SchNet atom-wise readout; linear in per-atom contributions)
    sum  : y = MLP(sum_i x_i)
    mean : y = MLP(mean_i x_i)

Smaller than the original (64 features, 3 interaction blocks) so that 81 runs fit the compute budget.
Molecules are padded to 29 atoms; all atom pairs within the cutoff interact.
"""
import math

import torch
import torch.nn as nn

NMAX = 29


class SSP(nn.Module):
    def forward(self, x):
        return nn.functional.softplus(x) - math.log(2.0)


class Interaction(nn.Module):
    def __init__(self, f, k):
        super().__init__()
        self.in2f = nn.Linear(f, f, bias=False)
        self.filt = nn.Sequential(nn.Linear(k, f), SSP(), nn.Linear(f, f))
        self.out = nn.Sequential(nn.Linear(f, f), SSP(), nn.Linear(f, f))

    def forward(self, x, rbf, fc):
        w = self.filt(rbf) * fc.unsqueeze(-1)                       # [B,N,N,F]
        m = (w * self.in2f(x).unsqueeze(1)).sum(2)                  # sum_j W_ij * x_j
        return x + self.out(m)


class SchNet(nn.Module):
    def __init__(self, readout="add", f=64, k=50, n_inter=3, cutoff=5.0):
        super().__init__()
        assert readout in ("add", "sum", "mean")
        self.readout, self.cutoff = readout, cutoff
        self.emb = nn.Embedding(10, f, padding_idx=0)
        self.blocks = nn.ModuleList([Interaction(f, k) for _ in range(n_inter)])
        self.register_buffer("mu", torch.linspace(0, cutoff, k))
        self.gamma = 10.0
        if readout == "add":
            self.head = nn.Sequential(nn.Linear(f, f // 2), SSP(), nn.Linear(f // 2, 1))
            self.bias = nn.Parameter(torch.zeros(()))
        else:
            self.head = nn.Sequential(nn.Linear(f, f), SSP(), nn.Linear(f, 1))

    def forward(self, z, r):
        mask = z > 0
        d = torch.cdist(r, r)
        eye = torch.eye(z.shape[1], dtype=torch.bool, device=z.device).unsqueeze(0)
        nm = mask.unsqueeze(1) & mask.unsqueeze(2) & ~eye
        fc = 0.5 * (torch.cos(math.pi * d / self.cutoff) + 1.0) * (d < self.cutoff) * nm
        rbf = torch.exp(-self.gamma * (d.unsqueeze(-1) - self.mu) ** 2)
        x = self.emb(z)
        for blk in self.blocks:
            x = blk(x, rbf, fc)
        x = x * mask.unsqueeze(-1)
        if self.readout == "add":
            return (self.head(x).squeeze(-1) * mask).sum(1) + self.bias
        pooled = x.sum(1)
        if self.readout == "mean":
            pooled = pooled / mask.sum(1, keepdim=True)
        return self.head(pooled).squeeze(-1)
