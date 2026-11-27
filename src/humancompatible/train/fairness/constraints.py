"""Group-fairness constraints, shaped for a dual optimizer with ``is_ineq=True``.

Each function returns the gap :math:`s_i - s_j` of a per-group statistic for every
*ordered* pair of groups :math:`i \\ne j`, i.e. :math:`k(k-1)` values for :math:`k`
groups. Bounding all of them by :math:`\\epsilon` is the same as
:math:`|s_i - s_j| \\le \\epsilon`, but each constraint is smooth, unlike ``abs``::

    dual = ALM(m=k * (k - 1), lr=0.01, is_ineq=True)
    ...
    c = demographic_parity(torch.sigmoid(logits), sens) - 0.05
    dual.forward_update(loss, c).backward()

``sens`` is a one-hot ``(n, k)`` group-membership matrix, as in fairret.

On a minibatch, a group may have no samples (or, for the rates conditioned on the
label, no samples with that label). Its statistic is then undefined -- fairret
silently reports 0 -- so every pair involving it is set to 0 instead: no evidence,
rather than a spurious violation. Note this still reads as "satisfied" once the
bound is subtracted; group-balanced batches
(:class:`~humancompatible.train.fairness.utils.BalancedBatchSampler`) avoid the
case altogether.
"""

import torch
from torch import Tensor

__all__ = ["demographic_parity", "equalized_odds", "loss_gap"]


def _pairwise(stat: Tensor, present: Tensor) -> Tensor:
    """Ordered pairwise gaps ``stat[i] - stat[j]``, ``i != j``, zeroed where a group is absent."""
    k = stat.shape[0]
    diff = stat.unsqueeze(1) - stat.unsqueeze(0)
    valid = present.unsqueeze(1) & present.unsqueeze(0)
    diff = torch.where(valid, diff, torch.zeros_like(diff))
    return diff[~torch.eye(k, dtype=torch.bool, device=stat.device)]


def demographic_parity(pred: Tensor, sens: Tensor) -> Tensor:
    """Pairwise gaps in positive rate :math:`P(\\hat Y = 1 \\mid S = g)`.

    :param pred: Predicted probabilities of the positive class, shape ``(n,)`` or ``(n, 1)``.
    :param sens: One-hot group membership, shape ``(n, k)``.
    :return: ``k * (k - 1)`` gaps.
    """
    from fairret.statistic import PositiveRate

    stat = PositiveRate()(pred.reshape(-1, 1), sens)
    return _pairwise(stat, sens.sum(0) > 0)


def equalized_odds(pred: Tensor, sens: Tensor, label: Tensor) -> Tensor:
    """Pairwise gaps in true-positive rate, followed by pairwise gaps in false-positive rate.

    :param pred: Predicted probabilities of the positive class, shape ``(n,)`` or ``(n, 1)``.
    :param sens: One-hot group membership, shape ``(n, k)``.
    :param label: Binary targets, shape ``(n,)`` or ``(n, 1)``.
    :return: ``2 * k * (k - 1)`` gaps: TPR gaps first, then FPR gaps.
    """
    from fairret.statistic import FalsePositiveRate, TruePositiveRate

    pred, label = pred.reshape(-1, 1), label.reshape(-1, 1).to(pred.dtype)
    tpr = TruePositiveRate()(pred, sens, label)
    fpr = FalsePositiveRate()(pred, sens, label)
    return torch.cat([
        _pairwise(tpr, (sens * label).sum(0) > 0),
        _pairwise(fpr, (sens * (1 - label)).sum(0) > 0),
    ])


def loss_gap(loss: Tensor, sens: Tensor) -> Tensor:
    """Pairwise gaps in per-group mean loss.

    :param loss: Per-sample loss, shape ``(n,)`` -- e.g. from a criterion with ``reduction="none"``.
    :param sens: One-hot group membership, shape ``(n, k)``.
    :return: ``k * (k - 1)`` gaps.
    """
    counts = sens.sum(0)
    group_loss = loss.reshape(-1) @ sens / counts.clamp(min=1)
    return _pairwise(group_loss, counts > 0)
