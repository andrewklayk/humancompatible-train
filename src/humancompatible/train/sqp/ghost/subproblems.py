"""
The two convex subproblems solved at every iterate of the Ghost-penalty SQP
method (Facchinei & Kungurtsev, 2025). Both are solved exactly, in the full
n-dimensional space. ``solve_subproblem`` can also solve the QP through its
dual and/or without the trust region (see its options; :class:`.GhostConfig`
enables both by default, which departs from the paper).

* ``compute_kappa``    -- the ghost-penalty relaxation κ(x), Eq. (4), via an LP.
* ``solve_subproblem`` -- the search-direction QP, Eq. (3), via ``qpsolvers``.
"""

import numpy as np
import scipy.sparse as sparse
from qpsolvers import solve_qp
from scipy.optimize import linprog

def _qp(*args, solver, **kw):
    # qpsolvers returns None on failure; fail here rather than on arithmetic with None downstream
    x = solve_qp(*args, solver=solver, **kw)
    if x is None:
        raise RuntimeError(f"QP subproblem not solved by {solver!r}; try another qp_solver")
    return x


def compute_kappa(
        cval: np.ndarray,
        cgrad: np.ndarray,
        lamb: float,
        rho: float
    ) -> float:
    """Ghost-penalty relaxation κ(x), Eq. (4):

        κ(x) = (1-λ) max_i {C_i(x)_+}
             + λ  min_d { max_i (C_i(x) + ∇C_i(x)^T d)_+  :  ||d||_∞ ≤ ρ }

    The inner minimization is the LP (variables t ≥ 0 and d):

        min_{t,d} t   s.t.   C_i + ∇C_i^T d ≤ t,   t ≥ 0,   -ρ ≤ d ≤ ρ .

    The relaxation inflates the right-hand side of the QP (3) so that its
    feasible region is always non-empty: κ(x) is at least the LP value, which
    some d with ||d||_∞ ≤ ρ ≤ β attains (exactly that value only at λ = 1).
    """
    cval = np.asarray(cval, dtype=float)
    cgrad = np.asarray(cgrad, dtype=float)
    if cval.max() <= 0:
        return 0.0  # d = 0 is LP-feasible with t = 0, and term1 = 0
    m, n = cgrad.shape

    term1 = (1.0 - lamb) * np.maximum(cval, 0.0).max()

    # sparsify the cgrad - 0 gradient doesnt contribute to the LP    
    cgrad = cgrad[:, np.any(cgrad != 0.0, axis=0)]
    n = cgrad.shape[1]

    c_obj = np.zeros(n + 1)
    c_obj[0] = 1.0  # minimize t
    # -t + ∇C_i^T d ≤ -C_i
    A_ub = np.hstack([-np.ones((m, 1)), cgrad])
    b_ub = -cval
    bounds = np.full((n + 1, 2), [-rho, rho])
    bounds[0] = [0.0, np.inf]

    res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    term2 = lamb * res.fun

    return term1 + term2


def solve_subproblem(
        grad_f: np.ndarray,
        cval: np.ndarray,
        cgrad: np.ndarray,
        kappa: float,
        beta: float,
        tau: float,
        qp_solver: str = "osqp",
        solve_dual: bool = False,
        solve_relaxed: bool = False
    )-> np.ndarray:
    """Search-direction QP, Eq. (3):

        min_d  ∇F(x)^T d + (τ/2) ||d||^2
        s.t.   C(x) + ∇C(x)^T d ≤ κ(x) e            (m linear inequalities)
               ||d||_∞ ≤ β                          (box bounds)

    Cast into ``qpsolvers`` form  min ½ dᵀQ d + cᵀd  s.t.  A d ≤ b,  lb ≤ d ≤ ub
    with Q = τ I (diagonal), c = ∇F, A = ∇C, b = κ e − C. The rows of A and b
    are normalized first, which leaves the feasible set unchanged.

    ``solve_relaxed=True`` drops the box ||d||_∞ ≤ β (``beta`` may then be
    None). ``solve_dual=True`` instead solves the dual
    min_{y ≥ 0} ½ yᵀ(A Aᵀ/τ) y + (A c/τ + b)ᵀ y, with the box rows appended
    to A unless relaxed, and recovers d = −(Aᵀ y + c)/τ.

    Returns the direction ``d`` as an (n,) ndarray; raises if the solver fails.
    """
    
    # prepare the needed results
    grad_f = np.asarray(grad_f, dtype=float).reshape(-1)
    cval = np.asarray(cval, dtype=float).reshape(-1)
    cgrad = np.asarray(cgrad, dtype=float)
    m, n = cgrad.shape
    d = None

    # create the primal problem
    Q = tau * sparse.identity(n, format="csc")
    c = grad_f
    A = sparse.csc_matrix(cgrad)
    b = kappa * np.ones(m) - cval

    # normalize rows of A and b to avoid numerical issues - this does not change the feasible set in any way
    row_norm = np.sqrt(np.asarray(A.multiply(A).sum(axis=1)).ravel())
    row_norm[row_norm == 0] = 1.0          # zero rows: kappa makes b_i >= 0, so the row is vacuous
    A = (sparse.diags(1.0 / row_norm) @ A).tocsc()
    b = b / row_norm

    if solve_dual:  # solve the dual problem

        if solve_relaxed: # solve the dual problem with no beta constraints - relaxation

            # create the dual problem
            Q_dual = A @ A.T / tau
            c_dual = A @ c / tau + b

            # solve the dual problem, lambda >= 0 as a bound
            lambda_optimal = _qp(Q_dual, c_dual, lb=np.zeros(m), solver=qp_solver)

            # recover the primal solution from the dual solution
            d = -1/tau * (A.T @ lambda_optimal + c)
        
        else:   # solve the dual problem with beta constraints

            # append the box constraints (beta)
            A = sparse.vstack([A, sparse.identity(n), -sparse.identity(n)], format="csc")
            b = np.concatenate([b, beta * np.ones(n), beta * np.ones(n)])

            # create the dual problem
            Q_dual = A @ A.T / tau
            c_dual = A @ c / tau + b
            A_dual = -sparse.identity(m + 2*n, format="csc")
            b_dual = np.zeros(m + 2*n)

            # solve the dual problem
            lambda_optimal = _qp(Q_dual, c_dual, A_dual, b_dual, None, None, None, None, solver=qp_solver)

            # recover the primal solution from the dual solution
            d = -1/tau * (A.T @ lambda_optimal + c)


    else: # solve the primal problem

        if solve_relaxed:  # if relaxation is applied - beta is ignored in the subproblem - faster solution
            d = _qp(Q, c, A, b, None, None, None, None, solver=qp_solver)

        else:  # beta is not ignored in the subproblem - slower solution, but equal to the proposed stochastic ghost method
            lb = -beta * np.ones(n)
            ub = beta * np.ones(n)
            d = _qp(Q, c, A, b, None, None, lb, ub, solver=qp_solver)
        
    return d
