"""Chemprop-style atom/bond featurisation and batching for a directed MPNN.

Each molecule is stored with undirected bonds; the collate function expands them to directed
edges (2i, 2i+1 are reverse pairs, so rev(e) = e ^ 1) for two graphs:
  full : all bonds, used by the baseline encoder and the epsilon branch
  frag : bonds cut by the fragment scheme removed, used by the additive branch
"""
import numpy as np
import torch
from rdkit import Chem

from .fragments import cut_bonds

ELEMENTS = [1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53]
DEGREES = [0, 1, 2, 3, 4, 5]
CHARGES = [-2, -1, 0, 1, 2]
CHIRAL = [0, 1, 2, 3]
NUM_HS = [0, 1, 2, 3, 4]
HYBRID = [Chem.HybridizationType.S, Chem.HybridizationType.SP, Chem.HybridizationType.SP2,
          Chem.HybridizationType.SP3, Chem.HybridizationType.SP3D, Chem.HybridizationType.SP3D2]
BOND_TYPES = [Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE, Chem.BondType.AROMATIC]
STEREO = list(range(6))
MAX_CUT = 4  # one-hot of "number of cut bonds at this atom" (attachment points in the fragment)


def _onehot(v, choices):
    out = [0.0] * (len(choices) + 1)
    out[choices.index(v) if v in choices else -1] = 1.0
    return out


def atom_features(a):
    return (_onehot(a.GetAtomicNum(), ELEMENTS) + _onehot(a.GetTotalDegree(), DEGREES)
            + _onehot(a.GetFormalCharge(), CHARGES) + _onehot(int(a.GetChiralTag()), CHIRAL)
            + _onehot(a.GetTotalNumHs(), NUM_HS) + _onehot(a.GetHybridization(), HYBRID)
            + [float(a.GetIsAromatic()), a.GetMass() * 0.01])


def bond_features(b):
    return (_onehot(b.GetBondType(), BOND_TYPES)
            + [float(b.GetIsConjugated()), float(b.IsInRing())]
            + _onehot(int(b.GetStereo()), STEREO))


ATOM_DIM = len(atom_features(Chem.MolFromSmiles("C").GetAtomWithIdx(0)))
BOND_DIM = len(bond_features(Chem.MolFromSmiles("CC").GetBondWithIdx(0)))
CUT_DIM = MAX_CUT + 1


def featurize(smiles, scheme):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"bad SMILES {smiles}")
    x = np.array([atom_features(a) for a in mol.GetAtoms()], dtype=np.float32)
    bi = np.array([[b.GetBeginAtomIdx(), b.GetEndAtomIdx()] for b in mol.GetBonds()],
                  dtype=np.int64).reshape(-1, 2)
    bf = np.array([bond_features(b) for b in mol.GetBonds()], dtype=np.float32).reshape(-1, BOND_DIM)
    cut = np.zeros(len(bi), dtype=bool)
    cut[cut_bonds(mol, scheme)] = True
    cut_deg = np.zeros(mol.GetNumAtoms(), dtype=np.int64)
    for a, b in bi[cut]:
        cut_deg[a] += 1
        cut_deg[b] += 1
    return {"x": x, "bi": bi, "bf": bf, "cut": cut, "cut_deg": np.minimum(cut_deg, MAX_CUT)}


def _directed(bi, bf, offset):
    src = np.stack([bi[:, 0], bi[:, 1]], 1).reshape(-1) + offset
    dst = np.stack([bi[:, 1], bi[:, 0]], 1).reshape(-1) + offset
    return src, dst, np.repeat(bf, 2, axis=0)


def collate(graphs, ys=None):
    xs, cds, mol_idx = [], [], []
    full, frag = ([], [], []), ([], [], [])
    off = 0
    for i, g in enumerate(graphs):
        n = len(g["x"])
        xs.append(g["x"])
        cds.append(g["cut_deg"])
        mol_idx.append(np.full(n, i))
        for store, keep in ((full, slice(None)), (frag, ~g["cut"])):
            s, d, f = _directed(g["bi"][keep], g["bf"][keep], off)
            store[0].append(s), store[1].append(d), store[2].append(f)
        off += n

    def pack(store):
        src = np.concatenate(store[0]) if store[0] else np.zeros(0, np.int64)
        return {"src": torch.from_numpy(src).long(),
                "dst": torch.from_numpy(np.concatenate(store[1])).long(),
                "ef": torch.from_numpy(np.concatenate(store[2]).reshape(-1, BOND_DIM))}

    batch = {
        "x": torch.from_numpy(np.concatenate(xs)),
        "cut_deg": torch.from_numpy(np.concatenate(cds)),
        "mol": torch.from_numpy(np.concatenate(mol_idx)).long(),
        "n_mols": len(graphs),
        "full": pack(full),
        "frag": pack(frag),
    }
    if ys is not None:
        batch["y"] = torch.as_tensor(np.asarray(ys), dtype=torch.float32)
    return batch


def to_device(batch, device):
    out = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device)
        elif isinstance(v, dict):
            out[k] = to_device(v, device)
        else:
            out[k] = v
    return out
