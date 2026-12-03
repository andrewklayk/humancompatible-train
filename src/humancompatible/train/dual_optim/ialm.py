import torch
import torch.distributed as dist
from torch.nn import Parameter
from typing import Any, Optional, Tuple
from torch import Tensor

from .base import DualOptimizer

# cite: Stochastic inexact augmented Lagrangian method for nonconvex expectation constrained optimization
# https://link.springer.com/content/pdf/10.1007/s10589-023-00521-z.pdf


class iALM(DualOptimizer):
    def __init__(
        self,
        m: int = None,
        sigma: float = 1.0,
        gamma: float = 1.0,
        init_duals: float | Tensor = None,
        penalty: float = 1.0,
        *,
        dual_range: Tuple[float, float] = (-100.0, 100.0),
        momentum: float = 0.0,
        dampening: Optional[float] = None,
        is_ineq: bool = False,
        device=None,
        process_group: Optional[dist.ProcessGroup] = None,
        name: Optional[str] = None,
    ) -> None:

        params, settings = self._make_group(
            m,
            penalty,
            sigma,
            gamma,
            momentum,
            dampening,
            init_duals,
            dual_range,
            is_ineq,
            device,
        )
        if name is not None:
            settings["name"] = name
        super().__init__(
            [{"params": params, **settings}],
            # penalty/sigma/gamma are tensors in the group, which _scalar_defaults
            # drops, so later groups inherit them from these floats instead.
            {
                **self._scalar_defaults(settings),
                "penalty": penalty,
                "sigma": sigma,
                "gamma": gamma,
            },
            process_group=process_group,
        )

    @classmethod
    def _make_group(
        cls,
        m: int = None,
        penalty: float = None,
        sigma: float = None,
        gamma: float = None,
        momentum: float = None,
        dampening: float = None,
        init_duals: float | Tensor = None,
        dual_range: Tuple[float, float] = None,
        is_ineq: bool = None,
        device=None,
    ):
        if momentum is not None and (momentum < 0 or momentum > 1):
            raise ValueError(f"`momentum`must be within [0,1]; got {momentum}")

        # Default dampening to momentum (EMA) when unset and momentum > 0; else 0.
        if dampening is None:
            dampening = momentum if (momentum is not None and momentum > 0) else 0.0

        duals, settings = cls._base_group(m, init_duals, dual_range, is_ineq, device)
        settings.update(
            {
                # penalty is advanced in place by the sigma schedule, so it is a
                # tensor rather than a plain float.
                "penalty": Parameter(torch.tensor(penalty), requires_grad=False),
                "sigma": Parameter(torch.tensor(sigma), requires_grad=False),
                "gamma": Parameter(torch.tensor(gamma), requires_grad=False),
                "momentum": momentum,
                "dampening": dampening,
                "momentum_buffer": torch.zeros_like(
                    duals.data, requires_grad=False, device=device
                ),
            }
        )
        return [duals], cls._drop_none(settings)

    def add_constraint_group(
        self,
        m: int = None,
        sigma: float = None,
        gamma: float = None,
        init_duals: Tensor = None,
        penalty: float = None,
        momentum: float = None,
        dampening: Optional[float] = None,
        dual_range: tuple[float, float] = None,
        is_ineq: bool = None,
        device=None,
        *,
        name: str = None,
    ) -> None:
        """
        Allows to add a group of dual variables with separate initial values and learning rates.

        :param m: Size of group (number of dual variables to add)
        :type m: int
        :param penalty: Dual variable update rate
        :type penalty: float
        :param sigma: Multiplier for increasing `penalty`
        :type sigma: float
        :param gamma: Dual update parameter
        :type gamma: float
        :param momentum: Momentum for dual variable updates
        :type momentum: float
        :param dampening: Dampening for momentum
        :type dampening: float
        :param init_duals: Initial values for the new dual variables
        :type init_duals: Tensor
        :param dual_range: After each dual update, the dual variables will be clamped to this range.
        :type dual_range: Tuple[float, float]
        :param is_ineq: Whether to treat the constraints as equality or inequality. If`True`, dual variables will be relaxed on strict satisfaction and lower-bounded by `max(dual_range[0], 0)`.
        :type is_ineq: bool
        :param name: Name for this group, used when passing constraints as a mapping. Defaults to `group<k>`.
        :type name: str

        .. note::
            Parameters here will default to values set when initializing the dual optimizer.
        """
        d = self.defaults
        penalty = d["penalty"] if penalty is None else penalty
        sigma = d["sigma"] if sigma is None else sigma
        gamma = d["gamma"] if gamma is None else gamma
        # Resolved together: _make_group defaults dampening to momentum, which
        # must be the inherited momentum, not None.
        if momentum is None:
            momentum = d.get("momentum")
            if dampening is None:
                dampening = d.get("dampening")
        if is_ineq is None:
            is_ineq = d["is_ineq"]
        if dual_range is None:
            dual_range = d.get("dual_range")
        if device is None:
            device = self._device

        params, settings = self._make_group(
            m,
            penalty,
            sigma,
            gamma,
            momentum,
            dampening,
            init_duals,
            dual_range,
            is_ineq,
            device,
        )
        if name is not None:
            settings["name"] = name
        self.add_param_group({"params": params, **settings})

    # ------------------------------------------------------------------ #
    # hooks
    # ------------------------------------------------------------------ #

    def _dual_update(self, group: dict[str, Any], c: Tensor) -> None:
        momentum = group.get("momentum", 0.0)
        buffer = group.get("momentum_buffer")

        if group.get("is_ineq"):
            # c + s* for the slack s >= 0 minimised out of the AL in closed form.
            duals = group["params"][0]
            c = (torch.clamp(duals + group["penalty"] * c, min=0.0) - duals) / group[
                "penalty"
            ]

        if momentum > 0:
            _update_c_buffers(c, momentum, group.get("dampening", 0.0), buffer)

        _update_duals(
            group["params"][0],
            group.get("penalty"),
            group.get("gamma"),
            buffer if momentum > 0 else c,
        )

    def _add_constraint_contributions(
        self, lagrangian: Tensor, group: dict[str, Any], snapshot: Any, c: Tensor
    ) -> None:
        # On updating steps the penalty has already been advanced by _post_update.
        rho = group["penalty"]
        if group.get("is_ineq"):
            # HPR term = AL with the slack minimised out; value and gradient exact.
            with torch.no_grad():
                lam_star = torch.clamp(snapshot + rho * c, min=0.0)
                step = lam_star - snapshot
            lagrangian.add_(lam_star @ c)
            lagrangian.sub_(step.dot(step) / (2 * rho))
        else:
            lagrangian.add_(snapshot @ c)
            lagrangian.add_(0.5 * rho * torch.dot(c, c))

    def _post_update(self, group: dict[str, Any], c: Tensor) -> None:
        # Advance after the dual step (which uses beta_k) and before the surrogate
        # is built, so the surrogate pairs lambda_{k+1} with beta_{k+1}.
        group["penalty"].mul_(group["sigma"])


def _update_c_buffers(
    constraints: Tensor,
    momentum: float,
    dampening: float,
    buffer: Tensor,
) -> None:
    buffer.mul_(momentum).add_(constraints, alpha=1 - dampening)


def _update_duals(
    duals: Tensor,
    penalty: float,
    gamma: float,
    buffer: Tensor,
) -> None:

    update_mult = torch.min(penalty, gamma / torch.linalg.norm(buffer))
    duals.add_(buffer, alpha=update_mult)


iALM.__doc__ = (
    # \textbf{input}: \gamma \text{ (lr) }, \pmb{\lambda}_t \text{ (dual variables, created by method) }, \\
    # \mathbf{c}(\theta) \text{ (constraints) }, f(\theta) \text{ (objective) }, \rho \text{ (penalty coefficient) } \\
    r"""
    A Dual Optimizer that works on the dual maximization tasks according to the Augmented Lagrangian rule, with adaptive stepsize based on https://doi.org/10.1007/s10589-023-00521-z, Algorithm 1. Creates and updates dual variables.

    .. math::

        \pmb{\lambda}_{t+1} & \leftarrow \pmb{\lambda}_t + \min\left\{ \rho_t, \frac{\gamma}{\|\mathbf{c}_t(\theta_t)\|} \right\} \mathbf{c}_t(\theta_{t})

        \rho_{t+1} & \leftarrow \sigma \rho_t

        \mathcal{L}_{t+1} & \leftarrow f_t(\theta_{t}) + \pmb{\lambda}_{t+1}^T \mathbf{c}_t(\theta_{t}) + \frac{\rho_{t+1}}{2} \| \mathbf{c}_t(\theta_{t}) \|^2_2

    Each group's :math:`\rho` is multiplied by its :math:`\sigma` right after its
    dual step and before the surrogate is built, giving the geometric penalty
    schedule of the inexact ALM with the multiplier and penalty paired as in
    Algorithm 1.

    For constraint groups registered with ``is_ineq=True`` the slack reformulation
    :math:`\mathbf{c}(\theta) + \mathbf{s} = 0,\ \mathbf{s} \ge 0` of the paper is
    used with the slack minimised out in closed form, i.e. :math:`\mathbf{c}` is
    replaced by :math:`\tilde{\mathbf{c}} = \max(\mathbf{c}, -\pmb{\lambda}/\rho)`
    in both the dual step (with :math:`\pmb{\lambda}_t, \rho_t`) and the surrogate
    (with :math:`\pmb{\lambda}_{t+1}, \rho_{t+1}`). The surrogate term becomes the HPR
    form :math:`\frac{1}{2\rho}(\|[\pmb{\lambda} + \rho \mathbf{c}]_+\|^2_2 - \|\pmb{\lambda}\|^2_2)`,
    and since the step size never exceeds :math:`\rho_t` the duals stay non-negative
    without projection. With stochastic constraints :math:`\tilde{\mathbf{c}}` is a
    nonlinear function of the estimate, which biases the duals upward (Jensen).
    Note that :math:`\rho` is simultaneously the quadratic coefficient and the dual
    step size, so unlike :class:`~.alm.ALM` this method cannot be reduced to a pure
    Lagrangian by setting its penalty to zero.

    :param m: Number of constraints (determines the number of dual variables to create)
    :type m: int
    :param sigma: Multiplier for increasing `penalty`.
    :type sigma: float
    :param gamma: Dual update parameter.
    :type gamma: float
    :param init_duals: Initial values for the new dual variables. Defaults to 0 for all.
    :type init_duals: float | Tensor
    :param penalty: Dual variable update rate; also the coefficient of the quadratic penalty term.
    :type penalty: float
    :param dual_range: Safeguarding range for dual variables; they will be`clamp`-ed to this range.
    :type dual_range: Tuple[float, float]
    :param momentum: Momentum/Smoothing factor for dual variables. Equivalent to SGD momentum. Set to `0` to disable.
    :type momentum: float
    :param dampening: Dampening for momentum. Equivalent to SGD dampening. Set to `0` to disable. Defaults to `momentum` (EMA) when unset and momentum > 0.
    :type dampening: float
    :param is_ineq: Whether to treat the constraints as equality or inequality. If`True`, dual variables will be decreased on strict satisfaction and lower-bounded by `max(dual_range[0], 0)`.
    :type is_ineq: bool
    :param process_group: Distributed process group for DDP. When set, constraint values are averaged across all workers via ``dist.all_reduce`` before each dual update, keeping dual variables consistent across replicas. Defaults to ``None`` (no synchronization).
    :type process_group: dist.ProcessGroup, optional
    :param name: Name of the first constraint group, used when passing constraints as a mapping. Defaults to `group0`.
    :type name: str, optional

    .. note::
        Constraint values may be passed to :meth:`forward` / :meth:`update` /
        :meth:`forward_update` as a flat tensor, as one tensor per constraint
        group, or as a mapping from group name to tensor. See
        :meth:`~humancompatible.train.dual_optim.base.DualOptimizer._gather_constraints`.
    """
)
