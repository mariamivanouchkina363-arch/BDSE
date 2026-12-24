"""Structural guarantees the theory relies on.

    python -m pytest tests -q      (or: python tests/test_additivity.py)
"""
import os
import sys

import numpy as np
import torch
from rdkit import Chem

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from addood.featurize import collate, featurize  # noqa: E402
from addood.fragments import fragment_keys  # noqa: E402
from addood.models import build_model  # noqa: E402


def _additive_part(model, smiles, scheme):
    batch = collate([featurize(s, scheme) for s in smiles])
    with torch.no_grad():
        _, aux = model(batch)
    return aux["additive"].double().numpy()


def test_fragment_exchange_is_additive():
    # BRICS splits these at the ester / amide links into {A, B} x {C, D}
    a_c, a_d = "CCCCOC(=O)c1ccccc1", "CCCCOC(=O)c1ccncc1"
    b_c, b_d = "c1ccc(cc1)COC(=O)c1ccccc1", "c1ccc(cc1)COC(=O)c1ccncc1"
    for s in (a_c, a_d, b_c, b_d):
        assert len(fragment_keys(Chem.MolFromSmiles(s), "brics")) >= 2
    torch.manual_seed(0)
    model = build_model("additive", hidden=32, depth=3, eps_bound=0.5).eval()
    v = _additive_part(model, [a_c, a_d, b_c, b_d], "brics")
    # w(A)+w(C) - w(A)-w(D) == w(B)+w(C) - w(B)-w(D)
    assert abs((v[0] - v[1]) - (v[2] - v[3])) < 1e-4, v


def test_env_scheme_is_not_trivially_additive_without_cut():
    """Sanity: with full-depth message passing ('none') the exchange identity generally fails."""
    torch.manual_seed(0)
    model = build_model("additive", hidden=32, depth=6, eps_bound=0.0).eval()
    v = _additive_part(model, ["CCCCOC(=O)c1ccccc1", "CCCCOC(=O)c1ccncc1",
                               "c1ccc(cc1)COC(=O)c1ccccc1", "c1ccc(cc1)COC(=O)c1ccncc1"], "none")
    assert abs((v[0] - v[1]) - (v[2] - v[3])) > 1e-6


def test_atom_order_invariance():
    torch.manual_seed(0)
    s = "CC(=O)Nc1ccc(O)cc1"
    mol = Chem.MolFromSmiles(s)
    perm = Chem.RenumberAtoms(mol, list(np.random.default_rng(0).permutation(mol.GetNumAtoms()).tolist()))
    s2 = Chem.MolToSmiles(perm, canonical=False)
    for head in ("mlp", "additive", "ratio"):
        model = build_model(head, hidden=32, depth=3).eval()
        with torch.no_grad():
            p = model(collate([featurize(s, "brics"), featurize(s2, "brics")]))[0]
        assert torch.allclose(p[0], p[1], atol=1e-5), (head, p)


def test_eps_is_bounded():
    torch.manual_seed(0)
    model = build_model("additive", hidden=32, depth=3, eps_bound=0.5).eval()
    with torch.no_grad():
        for p in model.eps.parameters():
            p.mul_(100.0)
        _, aux = model(collate([featurize(s, "brics") for s in ["CCO", "c1ccccc1CCCCCCCCCCCC", "O"]]))
    assert aux["eps"].abs().max() <= 0.5 + 1e-6


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
