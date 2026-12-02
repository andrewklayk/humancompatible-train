"""Group-fairness constraints, shaped for a dual optimizer with ``is_ineq=True``.

Each function compares a per-group statistic :math:`s_g` across :math:`k` groups, in
one of two ways (``mode``):

- ``"pairwise"`` (default): :math:`s_i - s_j` for every *ordered* pair :math:`i != j`,
  i.e. :math:`k(k-1)` values.
- ``"overall"``: :math:`s - s_g` for every group :math:`g`, i.e. :math:`k` values, where
  :math:`s` is the statistic over the whole batch (groups ignored).
  ``ratio=True`` gives the relative gap :math:`1 - s_g / s` instead.
  One-sided: only groups *below* the batch value are penalized (:func:`loss_gap`:
  *above*, since lower loss is better), unless ``absolute=True``.

Pairwise gaps come with both signs, so bounding all of them by :math:`\\epsilon` is the
same as bounding :math:`|s_i - s_j|`, but each constraint is smooth. Pass
``absolute=True`` to get :math:`|s_i - s_j|` over the :math:`k(k-1)/2` unordered pairs
instead, or :math:`|s - s_g|` in overall mode (two-sided; nonsmooth at 0)::

    dual = ALM(m=k * (k - 1), lr=0.01, is_ineq=True)
    ...
    c = demographic_parity(torch.sigmoid(logits), sens) - 0.05
    dual.forward_update(loss, c).backward()

``sens`` is a one-hot ``(n, k)`` group-membership matrix. Everything is a few matrix
products with no host-device syncs, so the functions are cheap to call and backpropagate
through on every step.

On a minibatch, a group may have no samples (or, for the rates conditioned on the
label, no samples with that label). Its statistic is then undefined, so every gap
involving it is set to 0 instead: no evidence,
rather than a spurious violation. Note this still reads as "satisfied" once the
bound is subtracted; group-balanced batches
(:class:`~humancompatible.train.fairness.utils.BalancedBatchSampler`) avoid the
case altogether.
"""

import torch
from torch import Tensor

__all__ = ["demographic_parity", "equalized_odds", "loss_gap"]


def _group_means(x: Tensor, w: Tensor, sens: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Weighted means ``sum(w * x) / sum(w)`` per group and over the batch, plus group presence.

    Rates are weighted means of ``pred``: weight 1 for the positive rate, ``label`` for
    TPR, ``1 - label`` for FPR. Counts are integers for one-hot ``sens``, so clamping at 1
    only affects empty groups (masked later) and keeps their gradient finite.
    """
    num, den = (w * x) @ sens, w @ sens
    return num / den.clamp(min=1), num.sum() / den.sum().clamp(min=1), den > 0


def _gaps(
    stat: Tensor, present: Tensor, mode: str, absolute: bool, ref: Tensor, ratio: bool
) -> Tensor:
    """Gaps of ``stat`` in the given ``mode`` (see module docstring), zeroed where a group is absent.

    ``ref`` is the batch-wide statistic, used in ``"overall"`` mode.
    """
    if mode == "overall":
        # shortcut: plain division, undefined if the batch-wide statistic is exactly 0; guard if that occurs.
        diff = 1 - stat / ref if ratio else ref - stat
        diff = torch.where(present, diff, torch.zeros_like(diff))
        return diff.abs() if absolute else diff
    if mode != "pairwise":
        raise ValueError(f"mode must be 'pairwise' or 'overall', got {mode!r}")
    if ratio:
        raise ValueError("ratio=True is only supported for mode='overall'")
    # Integer pair indices instead of boolean masks: boolean indexing syncs with the device.
    k, device = stat.shape[0], stat.device
    if absolute:
        i, j = torch.triu_indices(k, k, 1, device=device)
    else:  # ordered pairs i != j, row-major
        i = torch.arange(k, device=device).repeat_interleave(k - 1)
        j = torch.arange(k - 1, device=device).repeat(k)
        j = j + (j >= i)
    diff = torch.where(present[i] & present[j], stat[i] - stat[j], 0.0)
    return diff.abs() if absolute else diff


def demographic_parity(
    pred: Tensor, sens: Tensor, mode: str = "pairwise", absolute: bool = False, ratio: bool = False
) -> Tensor:
    """Demographic-parity gaps in the positive rate :math:`p_g = P(\\hat Y = 1 | S = g)` of each group :math:`g`.

    :param pred: Predicted probabilities of the positive class, shape ``(n,)`` or ``(n, 1)``.
    :param sens: One-hot group membership, shape ``(n, k)``.
    :param mode: ``"pairwise"``: :math:`p_i - p_j` for every ordered pair of groups
        :math:`i != j` (both signs, so bounding all by :math:`\\epsilon` bounds the absolute gap).
        ``"overall"``: :math:`p - p_g` for every group :math:`g`, where :math:`p` is the
        positive rate over the whole batch; penalizes only groups below it.
    :param absolute: Return :math:`|p_i - p_j|` over unordered pairs :math:`i < j`
        (pairwise), or the two-sided :math:`|p - p_g|` (overall).
    :param ratio: Overall mode only: return the relative gap :math:`1 - p_g / p` instead
        (:math:`|1 - p_g / p|` with ``absolute``).
    :return: ``k(k-1)`` gaps (pairwise), ``k(k-1)/2`` (pairwise, ``absolute``), or ``k`` (overall).
        Gaps involving a group absent from the batch are 0.
    """
    pred = pred.reshape(-1)
    stat, ref, present = _group_means(pred, torch.ones_like(pred), sens)
    return _gaps(stat, present, mode, absolute, ref, ratio)


def equalized_odds(
    pred: Tensor,
    sens: Tensor,
    label: Tensor,
    mode: str = "pairwise",
    absolute: bool = False,
    ratio: bool = False,
) -> Tensor:
    """Equalized-odds gaps in the true-positive rate and the false-positive rate of each group :math:`g`.

    Both rates :math:`r_g` are compared in the same way; see ``mode``.

    :param pred: Predicted probabilities of the positive class, shape ``(n,)`` or ``(n, 1)``.
    :param sens: One-hot group membership, shape ``(n, k)``.
    :param label: Binary targets, shape ``(n,)`` or ``(n, 1)``.
    :param mode: ``"pairwise"``: :math:`r_i - r_j` for every ordered pair of groups
        :math:`i != j` (both signs, so bounding all by :math:`\\epsilon` bounds the absolute gap).
        ``"overall"``: :math:`r - r_g` for every group :math:`g`, where :math:`r` is the
        rate over the whole batch; penalizes only groups below it.
    :param absolute: Return :math:`|r_i - r_j|` over unordered pairs :math:`i < j`
        (pairwise), or the two-sided :math:`|r - r_g|` (overall).
    :param ratio: Overall mode only: return the relative gap :math:`1 - r_g / r` instead
        (:math:`|1 - r_g / r|` with ``absolute``).
    :return: TPR gaps, then FPR gaps: ``2k(k-1)`` values (pairwise), ``k(k-1)`` (pairwise,
        ``absolute``), or ``2k`` (overall). Gaps involving a group with no samples of the
        relevant label in the batch are 0.
    """
    pred, label = pred.reshape(-1), label.reshape(-1).to(pred.dtype)
    gaps = []
    for w in (label, 1 - label):  # TPR, FPR
        stat, ref, present = _group_means(pred, w, sens)
        gaps.append(_gaps(stat, present, mode, absolute, ref, ratio))
    return torch.cat(gaps)


def loss_gap(
    loss: Tensor, sens: Tensor, mode: str = "pairwise", absolute: bool = False, ratio: bool = False
) -> Tensor:
    """Gaps in the mean loss :math:`l_g` of each group :math:`g`.

    :param loss: Per-sample loss, shape ``(n,)`` -- e.g. from a criterion with ``reduction="none"``.
    :param sens: One-hot group membership, shape ``(n, k)``.
    :param mode: ``"pairwise"``: :math:`l_i - l_j` for every ordered pair of groups
        :math:`i != j` (both signs, so bounding all by :math:`\\epsilon` bounds the absolute gap).
        ``"overall"``: :math:`l_g - l` for every group :math:`g`, where :math:`l` is the mean
        loss over the whole batch; penalizes only groups with above-average loss.
    :param absolute: Return :math:`|l_i - l_j|` over unordered pairs :math:`i < j`
        (pairwise), or the two-sided :math:`|l_g - l|` (overall).
    :param ratio: Overall mode only: return the relative gap :math:`l_g / l - 1` instead
        (:math:`|l_g / l - 1|` with ``absolute``).
    :return: ``k(k-1)`` gaps (pairwise), ``k(k-1)/2`` (pairwise, ``absolute``), or ``k`` (overall).
        Gaps involving a group absent from the batch are 0.
    """
    loss = loss.reshape(-1)
    stat, ref, present = _group_means(loss, torch.ones_like(loss), sens)
    gaps = _gaps(stat, present, mode, absolute, ref, ratio)
    return -gaps if mode == "overall" and not absolute else gaps
