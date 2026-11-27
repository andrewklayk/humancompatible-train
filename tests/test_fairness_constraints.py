import unittest

import torch

from humancompatible.train.fairness import demographic_parity, equalized_odds, loss_gap

try:
    import fairret  # noqa: F401
    HAS_FAIRRET = True
except ImportError:
    HAS_FAIRRET = False

# 3 groups; group 2 is absent from the batch.
SENS = torch.tensor([[1., 0, 0], [1, 0, 0], [0, 1, 0], [0, 1, 0]])
PRED = torch.tensor([0.9, 0.7, 0.2, 0.4], requires_grad=True)
LABEL = torch.tensor([1., 0, 1, 0])


@unittest.skipUnless(HAS_FAIRRET, "fairret not installed")
class TestFairretConstraints(unittest.TestCase):
    def test_demographic_parity(self):
        c = demographic_parity(PRED, SENS)
        # ordered pairs (0,1),(0,2),(1,0),(1,2),(2,0),(2,1); rates 0.8, 0.3, absent
        expected = torch.tensor([0.5, 0, -0.5, 0, 0, 0])
        torch.testing.assert_close(c, expected)
        c[0].backward()
        self.assertTrue(PRED.grad.abs().sum() > 0)
        PRED.grad = None

    def test_equalized_odds(self):
        c = equalized_odds(PRED, SENS, LABEL)
        self.assertEqual(c.numel(), 2 * 3 * 2)
        # TPR 0.9 vs 0.2, FPR 0.7 vs 0.4
        torch.testing.assert_close(c[0], torch.tensor(0.7))
        torch.testing.assert_close(c[6], torch.tensor(0.3))


class TestLossGap(unittest.TestCase):
    def test_loss_gap(self):
        loss = torch.tensor([1., 3, 2, 2])
        c = loss_gap(loss, SENS)
        torch.testing.assert_close(c, torch.tensor([0., 0, 0, 0, 0, 0]))
        c = loss_gap(torch.tensor([1., 3, 0, 0]), SENS)
        torch.testing.assert_close(c[[0, 2]], torch.tensor([2., -2]))


if __name__ == "__main__":
    unittest.main()
