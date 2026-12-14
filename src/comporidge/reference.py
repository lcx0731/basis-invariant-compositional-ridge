"""Independent constrained normal-equation reference for small examples."""

import numpy as np

from .geometry import _composition_matrix
from .model import _training_targets


def kkt_reference(x, y, *, alpha=1.0):
    """Return (beta, intercept) without constructing ILR/ALR coordinates.

    This reference uses raw log amounts and a Lagrange multiplier for sum(beta)
    = 0. Normal equations can be less stable than the production SVD solver.
    """
    logs = np.log(_composition_matrix(x))
    n, d = logs.shape
    y, alpha = _training_targets(y, n, alpha)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            means = logs.mean(axis=0)
            centered = logs - means
            yc = y - y.mean()
            system = np.zeros((d + 1, d + 1))
            system[:d, :d] = centered.T @ centered / n + alpha * np.eye(d)
            system[:d, d] = 1
            system[d, :d] = 1
            rhs = np.append(centered.T @ yc / n, 0.0)
            beta = np.linalg.solve(system, rhs)[:d]
            intercept = y.mean() - means @ beta
    except (FloatingPointError, np.linalg.LinAlgError) as exc:
        raise ValueError("KKT reference failed within float64 arithmetic") from exc
    if not np.isfinite(beta).all() or not np.isfinite(intercept):
        raise ValueError("nonfinite reference parameters")
    return beta, float(intercept)
