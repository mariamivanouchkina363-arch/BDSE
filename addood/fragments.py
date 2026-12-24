"""Fragment schemes shared by the additive model, the counting baselines and coverage analysis.

A scheme decides (a) which bonds are cut before message passing in the additive branch and
(b) a hashable key for every fragment, used to measure train-set fragment coverage.

Schemes
-------
brics   : cut BRICS bonds; fragment = connected component after cutting (dummy atoms -> '*').
envR    : no bonds cut, message depth limited to R; fragment = radius-R Morgan environment of
          every heavy atom (Benson-style group additivity for R=1).
none    : nothing cut, full-depth message passing (ablation: contributions are not local).
"""
from collections import Counter

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, BRICS

RDLogger.DisableLog("rdApp.*")


def parse_scheme(scheme):
    """Returns (kind, radius). radius is None unless kind == 'env'."""
    if scheme in ("brics", "none"):
        return scheme, None
    if scheme.startswith("env"):
        return "env", int(scheme[3:])
    raise ValueError(f"unknown fragment scheme {scheme!r}")


def brics_bonds(mol):
    """Indices of bonds that BRICS would break."""
    idx = []
    for (a, b), _ in BRICS.FindBRICSBonds(mol):
        bond = mol.GetBondBetweenAtoms(a, b)
        if bond is not None:
            idx.append(bond.GetIdx())
    return sorted(set(idx))


def cut_bonds(mol, scheme):
    kind, _ = parse_scheme(scheme)
    return brics_bonds(mol) if kind == "brics" else []


def _brics_keys(mol):
    bonds = brics_bonds(mol)
    if not bonds:
        return [Chem.MolToSmiles(mol)]
    frag = Chem.FragmentOnBonds(mol, bonds, addDummies=True, dummyLabels=[(0, 0)] * len(bonds))
    keys = []
    for piece in Chem.GetMolFrags(frag, asMols=True, sanitizeFrags=False):
        for atom in piece.GetAtoms():
            if atom.GetAtomicNum() == 0:
                atom.SetIsotope(0)
        keys.append(Chem.MolToSmiles(piece))
    return keys


def _env_keys(mol, radius):
    info = {}
    AllChem.GetMorganFingerprint(mol, radius, bitInfo=info)
    best = {}  # atom -> (radius, id): largest available radius <= R for every atom
    for bit, hits in info.items():
        for atom, r in hits:
            if atom not in best or r > best[atom][0]:
                best[atom] = (r, bit)
    return [f"r{r}:{bit}" for r, bit in best.values()]


def fragment_keys(mol, scheme):
    """List (with multiplicity) of fragment keys of a molecule under `scheme`."""
    kind, radius = parse_scheme(scheme)
    if kind == "brics":
        return _brics_keys(mol)
    if kind == "env":
        return _env_keys(mol, radius)
    return [Chem.MolToSmiles(mol)]


def fragment_counts(smiles_list, scheme):
    out = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        out.append(Counter(fragment_keys(mol, scheme)))
    return out


def coverage(test_counts, train_vocab, min_count=1):
    """Fraction of each test molecule's fragments (with multiplicity) seen >= min_count times in train."""
    res = []
    for c in test_counts:
        total = sum(c.values())
        seen = sum(n for k, n in c.items() if train_vocab.get(k, 0) >= min_count)
        res.append(seen / total if total else 1.0)
    return res


def build_vocab(train_counts):
    vocab = Counter()
    for c in train_counts:
        vocab.update(c)
    return vocab
