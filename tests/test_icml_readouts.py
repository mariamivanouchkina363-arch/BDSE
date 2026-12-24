"""CPU-only Chemprop 2.2.4 tests; no data files, checkpoints, or OOD."""
import unittest

import chemprop
import torch
from chemprop.data import BatchMolGraph
from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
from chemprop.nn import BondMessagePassing
from rdkit import Chem

from scripts.icml_readouts import (MaxAggregation, MultiAggregation, PMAAggregation,
                                   build_regression_mpnn)


class TestReadouts(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(246)
        self.featurize = SimpleMoleculeMolGraphFeaturizer()
        self.base = Chem.MolFromSmiles("CC(=O)N")

    def graph_batch(self, *molecules):
        return BatchMolGraph([self.featurize(m) for m in molecules])

    def test_repeated_disconnected_graph(self):
        model = build_regression_mpnn(BondMessagePassing(d_h=16), "cp_nmlp",
                                      n_bar=6, predictor_kwargs={"hidden_dim": 16}).eval()
        with torch.no_grad():
            model.predictor.bias.fill_(0.73)
            model.predictor.input_bn.running_mean.normal_()
            model.predictor.input_bn.running_var.uniform_(0.2, 2)
            b = model.predictor.bias
            ref = model(self.graph_batch(self.base)) - b
            repeated = self.base
            for k in range(2, 7):
                repeated = Chem.CombineMols(repeated, self.base)
                scaled = model(self.graph_batch(repeated)) - b
                torch.testing.assert_close(scaled, k * ref, atol=2e-6, rtol=2e-6)
            # Also verify predictor.train_step uses the same post-FFN scale.
            batch = self.graph_batch(self.base, repeated)
            torch.testing.assert_close(model.predictor.train_step(model.fingerprint(batch)),
                                       model(batch))

    def test_max_and_population_sd(self):
        h = torch.tensor([[-3.0, 2.0], [-1.0, 6.0], [-5.0, -4.0]], requires_grad=True)
        batch = torch.tensor([0, 0, 1])
        torch.testing.assert_close(MaxAggregation()(h, batch),
                                   torch.tensor([[-1.0, 6.0], [-5.0, -4.0]]))
        o = MultiAggregation()(h, batch)
        torch.testing.assert_close(o, torch.tensor([
            [-2., 4., -4., 8., -1., 6., 1., 2.],
            [-5., -4., -5., -4., -5., -4., 0., 0.],
        ]))
        o.sum().backward()
        self.assertTrue(torch.isfinite(h.grad).all())

    def test_pma_mask_and_order(self):
        pma = PMAAggregation(d_h=16).eval()
        h = torch.randn(7, 16, requires_grad=True)
        batch = torch.tensor([0, 0, 1, 1, 1, 1, 1])
        z = pma(h, batch)
        torch.testing.assert_close(z[0], pma(h[:2], batch[:2])[0], atol=2e-6, rtol=2e-6)
        order = torch.tensor([5, 1, 0, 3, 4, 6, 2])
        torch.testing.assert_close(z, pma(h[order], batch[order]), atol=2e-6, rtol=2e-6)
        z.square().sum().backward()
        self.assertTrue(torch.isfinite(h.grad).all())

    def test_all_chemprop_candidates(self):
        self.assertEqual(chemprop.__version__, "2.2.4")
        graphs = self.graph_batch(self.base, Chem.MolFromSmiles("CO"))
        for kind in ("cp_nmlp", "cp_max", "cp_pma", "cp_multiagg"):
            with self.subTest(kind=kind):
                model = build_regression_mpnn(BondMessagePassing(d_h=16), kind, n_bar=6,
                                              predictor_kwargs={"hidden_dim": 16})
                y = model(graphs)
                self.assertEqual(tuple(y.shape), (2, 1))
                self.assertTrue(torch.isfinite(y).all())
                y.square().sum().backward()


if __name__ == "__main__":
    unittest.main()
