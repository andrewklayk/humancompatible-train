"""Group-fairness constraints, shaped for a dual optimizer with ``is_ineq=True``.

Each function compares a per-group statistic :math:`s_g` across :math:`k` groups, in
one of two ways (``mode``):

- ``"pairwise"`` (default): :math:`s_i - s_j` for every *ordered* pair :math:`i \\neq j`,
  i.e. :math:`k(k-1)` values, in row-major order: :math:`(0, 1), (0, 2), \\dots, (0, k-1),
  (1, 0), (1, 2), \\dots`. With ``absolute=True``, the unordered pairs :math:`i < j` come
  in the order of :func:`torch.triu_indices`.
- ``"overall"``: :math:`s - s_g` for every group :math:`g`, i.e. :math:`k` values, where
  :math:`s` is the statistic over the whole batch (groups ignored).
  ``ratio=True`` gives the relative gap :math:`1 - s_g / s` instead; if :math:`s = 0`,
  all values are 0 (no bound subtracted).
  One-sided: only groups *below* the batch value are penalized (:func:`fpr_parity` and
  :func:`loss_parity`: *above*, since a lower false-positive rate or loss is better),
  unless ``absolute=True``.

Every function subtracts its ``bound`` :math:`\\epsilon` from the gaps, so a returned
value is :math:`\\le 0` exactly when that constraint holds. Pairwise gaps come with both
signs, so bounding all of them by :math:`\\epsilon` is the same as bounding
:math:`|s_i - s_j|`, but each constraint is smooth. Pass ``absolute=True`` to get
:math:`|s_i - s_j|` over the :math:`k(k-1)/2` unordered pairs instead, or
:math:`|s - s_g|` in overall mode (two-sided; nonsmooth at 0)::

    dual = ALM(m=k * (k - 1), lr=0.01, is_ineq=True)
    ...
    c = demographic_parity(torch.sigmoid(logits), sens, bound=0.05)
    dual.update_forward(loss, c).backward()

``sens`` is a float one-hot ``(n, k)`` group-membership matrix: every sample must
belong to exactly one group (each row has exactly one 1). Rates are computed from
predicted probabilities, i.e. they are soft (differentiable) versions of the usual
rates of hard predictions.

On a minibatch, a group may have no samples (or, for the rates conditioned on the
label, no samples with that label). Its statistic is then undefined, so every value
involving it is set to exactly 0, with no bound subtracted: no evidence, rather than a
spurious violation or satisfaction. Subtracting the bound yourself instead would make
these values read as satisfied.
"""

import torch
from torch import Tensor

__all__ = ["demographic_parity", "equal_opportunity", "fpr_parity", "loss_parity"]


def _group_means(x: Tensor, w: Tensor, sens: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Weighted means ``sum(w * x) / sum(w)`` per group, over the batch, and group presence.

    ``x`` is the predictions for rate constraints, loss for loss constraints.
    ``w = torch.ones_like(x)`` for positive rate, ``label`` for TPR, 1-``label`` for FPR.
    
    If a group is absent from the batch, returns all zeros for that group.
    """
    num = (w * x) @ sens
    den = w @ sens
    return num / den.clamp(min=1), num.sum() / den.sum().clamp(min=1), den > 0


def _gaps(
    stat: Tensor,
    present: Tensor,
    bound: float,
    mode: str,
    absolute: bool,
    ref: Tensor,
    ratio: bool,
    lower_is_better: bool = False,
) -> Tensor:
    """Gaps of ``stat`` in the given ``mode`` (see module docstring), zeroed where a group is absent.

    ``ref`` is the batch-wide statistic, used in ``"overall"`` mode. With
    ``lower_is_better``, the one-sided overall gap is reversed (:math:`s_g - s`), so that
    groups *above* the batch value are penalized.
    """
    if mode == "overall":
        if ratio:
            ok = (ref != 0) & present # "overall is not 0" and "group is not absent from batch"
            diff = torch.where(ok, 1 - stat / torch.where(ok, ref, torch.ones_like(ref)), 0.0)
        else:
            ok = present
            diff = ref - stat
        diff = torch.where(ok, diff, torch.zeros_like(diff))
        if lower_is_better:
            # reverse before the bound is subtracted, so the bound still loosens the constraint
            diff = -diff
        if absolute:
            diff = diff.abs()
        return diff - torch.where(ok, bound, 0.0)
    
    if mode != "pairwise":
        raise ValueError(f"mode must be 'pairwise' or 'overall', got {mode!r}")
    if ratio:
        raise ValueError("ratio=True is only supported for mode='overall'")
    k, device = stat.shape[0], stat.device
    if absolute:
        i, j = torch.triu_indices(k, k, 1, device=device)
    else:  # ordered pairs i != j, row-major
        i = torch.arange(k, device=device).repeat_interleave(k - 1)
        j = torch.arange(k - 1, device=device).repeat(k)
        j = j + (j >= i)
    both_present = present[i] & present[j]
    diff = torch.where(both_present, stat[i] - stat[j], 0.0)
    if absolute:
        diff = diff.abs()
    return diff - torch.where(both_present, bound, 0.0)


def demographic_parity(
    pred: Tensor, sens: Tensor, bound: float = 0, mode: str = "pairwise", absolute: bool = False, ratio: bool = False
) -> Tensor:
    """Demographic-parity gaps in the positive rate :math:`p_g` of each group :math:`g`: the
    mean of ``pred`` over the group, a soft version of :math:`P(\\hat Y = 1 | S = g)`.

    :param pred: Predicted probabilities of the positive class, shape ``(n,)`` or ``(n, 1)``.
    :param sens: One-hot group membership, shape ``(n, k)``; exactly one 1 per row.
    :param bound: Tolerance :math:`\\epsilon` subtracted from every gap (see module docstring).
    :param mode: ``"pairwise"``: :math:`p_i - p_j` for every ordered pair of groups
        :math:`i \\neq j` (both signs, so bounding all by :math:`\\epsilon` bounds the absolute gap).
        ``"overall"``: :math:`p - p_g` for every group :math:`g`, where :math:`p` is the
        positive rate over the whole batch; penalizes only groups below it.
    :param absolute: Return :math:`|p_i - p_j|` over unordered pairs :math:`i < j`
        (pairwise), or the two-sided :math:`|p - p_g|` (overall).
    :param ratio: Overall mode only: return the relative gap :math:`1 - p_g / p` instead
        (:math:`|1 - p_g / p|` with ``absolute``).
    :return: ``k(k-1)`` gaps (pairwise), ``k(k-1)/2`` (pairwise, ``absolute``), or ``k`` (overall).
        Gaps minus ``bound``; those involving a group absent from the batch are 0.
    """
    pred = pred.reshape(-1)
    stat, ref, present = _group_means(pred, torch.ones_like(pred), sens)
    return _gaps(stat, present, bound, mode, absolute, ref, ratio)


def equal_opportunity(
    pred: Tensor,
    sens: Tensor,
    label: Tensor,
    bound: float = 0,
    mode: str = "pairwise",
    absolute: bool = False,
    ratio: bool = False,
) -> Tensor:
    """Gaps in the true-positive rate :math:`r_g` of each group :math:`g`: the mean of
    ``pred`` over the group's samples with ``label == 1``, a soft version of
    :math:`P(\\hat Y = 1 | Y = 1, S = g)`.

    :param pred: Predicted probabilities of the positive class, shape ``(n,)`` or ``(n, 1)``.
    :param sens: One-hot group membership, shape ``(n, k)``; exactly one 1 per row.
    :param label: Binary targets, shape ``(n,)`` or ``(n, 1)``.
    :param bound: Tolerance :math:`\\epsilon` subtracted from every gap (see module docstring).
    :param mode: ``"pairwise"``: :math:`r_i - r_j` for every ordered pair of groups
        :math:`i \\neq j` (both signs, so bounding all by :math:`\\epsilon` bounds the absolute gap).
        ``"overall"``: :math:`r - r_g` for every group :math:`g`, where :math:`r` is the
        rate over the whole batch; penalizes only groups below it.
    :param absolute: Return :math:`|r_i - r_j|` over unordered pairs :math:`i < j`
        (pairwise), or the two-sided :math:`|r - r_g|` (overall).
    :param ratio: Overall mode only: return the relative gap :math:`1 - r_g / r` instead
        (:math:`|1 - r_g / r|` with ``absolute``).
    :return: TPR gaps: ``k(k-1)`` values (pairwise), ``k(k-1) / 2`` (pairwise,
        ``absolute``), or ``k`` (overall), minus ``bound``. Those involving a group with no
        samples of the relevant label in the batch are 0.
    """
    pred, label = pred.reshape(-1), label.reshape(-1).to(pred.dtype)
    stat, ref, present = _group_means(pred, label, sens)
    return _gaps(stat, present, bound, mode, absolute, ref, ratio)


def fpr_parity(
    pred: Tensor,
    sens: Tensor,
    label: Tensor,
    bound: float = 0,
    mode: str = "pairwise",
    absolute: bool = False,
    ratio: bool = False,
) -> Tensor:
    """Gaps in the false-positive rate :math:`r_g` of each group :math:`g`: the mean of
    ``pred`` over the group's samples with ``label == 0``, a soft version of
    :math:`P(\\hat Y = 1 | Y = 0, S = g)`.

    :param pred: Predicted probabilities of the positive class, shape ``(n,)`` or ``(n, 1)``.
    :param sens: One-hot group membership, shape ``(n, k)``; exactly one 1 per row.
    :param label: Binary targets, shape ``(n,)`` or ``(n, 1)``.
    :param bound: Tolerance :math:`\\epsilon` subtracted from every gap (see module docstring).
    :param mode: ``"pairwise"``: :math:`r_i - r_j` for every ordered pair of groups
        :math:`i \\neq j` (both signs, so bounding all by :math:`\\epsilon` bounds the absolute gap).
        ``"overall"``: :math:`r_g - r` for every group :math:`g`, where :math:`r` is the
        rate over the whole batch; penalizes only groups above it. False positives are
        treated as the harm: no group's FPR may exceed the batch FPR by more than ``bound``.
        Use ``absolute=True`` to also bound groups below it.
    :param absolute: Return :math:`|r_i - r_j|` over unordered pairs :math:`i < j`
        (pairwise), or the two-sided :math:`|r_g - r|` (overall).
    :param ratio: Overall mode only: return the relative gap :math:`r_g / r - 1` instead
        (:math:`|r_g / r - 1|` with ``absolute``).
    :return: FPR gaps: ``k(k-1)`` values (pairwise), ``k(k-1) / 2`` (pairwise,
        ``absolute``), or ``k`` (overall), minus ``bound``. Those involving a group with no
        samples of the relevant label in the batch are 0.
    """
    pred, label = pred.reshape(-1), label.reshape(-1).to(pred.dtype)
    stat, ref, present = _group_means(pred, 1 - label, sens)
    return _gaps(stat, present, bound, mode, absolute, ref, ratio, lower_is_better=True)

def loss_parity(
    loss: Tensor, sens: Tensor, bound: float = 0, mode: str = "pairwise", absolute: bool = False, ratio: bool = False
) -> Tensor:
    """Gaps in the mean loss :math:`l_g` of each group :math:`g`.

    :param loss: Per-sample loss, shape ``(n,)`` -- e.g. from a criterion with ``reduction="none"``.
    :param sens: One-hot group membership, shape ``(n, k)``; exactly one 1 per row.
    :param bound: Tolerance :math:`\\epsilon` subtracted from every gap (see module docstring).
    :param mode: ``"pairwise"``: :math:`l_i - l_j` for every ordered pair of groups
        :math:`i \\neq j` (both signs, so bounding all by :math:`\\epsilon` bounds the absolute gap).
        ``"overall"``: :math:`l_g - l` for every group :math:`g`, where :math:`l` is the mean
        loss over the whole batch; penalizes only groups with above-average loss.
    :param absolute: Return :math:`|l_i - l_j|` over unordered pairs :math:`i < j`
        (pairwise), or the two-sided :math:`|l_g - l|` (overall).
    :param ratio: Overall mode only: return the relative gap :math:`l_g / l - 1` instead
        (:math:`|l_g / l - 1|` with ``absolute``).
    :return: ``k(k-1)`` gaps (pairwise), ``k(k-1)/2`` (pairwise, ``absolute``), or ``k`` (overall).
        Gaps minus ``bound``; those involving a group absent from the batch are 0.
    """
    loss = loss.reshape(-1)
    stat, ref, present = _group_means(loss, torch.ones_like(loss), sens)
    return _gaps(stat, present, bound, mode, absolute, ref, ratio, lower_is_better=True)
