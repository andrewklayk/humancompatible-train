import torch

"""
Module with the implementation of penalty/barrier functions.

A more detailed description of the properties of the barrier functions is listed here:
https://www.researchgate.net/publication/2775406_PenaltyBarrier_Multiplier_Methods_for_Convex_Programming_Problems

The piecewise functions use ``torch.where`` (no boolean indexing, so no GPU->CPU sync);
the inactive branch is fed a safe dummy input so it never produces NaN gradients.
"""


def augmented_lagrangian(t):
    """
    Vectorized version of augmented_lagrangian
    """
    return torch.where(t >= -1, t + 0.5 * torch.square(t), -0.5 * torch.ones_like(t))


def quad_log(t):
    """
    Vectorized version of quadratic_logarithmic_penalty
    """
    mask = t >= -0.5
    tl = torch.where(mask, -1.0, t)
    return torch.where(
        mask, t + 0.5 * torch.square(t), -0.25 * torch.log(-2 * tl) - 3 / 8
    )


def quad_recipr(t):
    """
    Vectorized version of quadratic_reciprocal_penalty
    """
    mask = t >= -1 / 3
    tl = torch.where(mask, -1.0, t)
    return torch.where(mask, t + 0.5 * torch.square(t), (32 / 27) / (1 - tl) - 7 / 6)


def aug_lagr_der(t):

    return torch.where(t >= -1, 1 + t, torch.zeros_like(t))


def quad_log_der(t):
    mask = t >= -0.5
    tl = torch.where(mask, -1.0, t)
    return torch.where(mask, 1 + t, -1 / (4 * tl))


def quad_recipr_der(t):
    mask = t >= -1 / 3
    tl = torch.where(mask, -1.0, t)
    return torch.where(mask, 1 + t, (32 / 27) / torch.square(1 - tl))
