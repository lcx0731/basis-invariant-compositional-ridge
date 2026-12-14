"""Ridge on the zero-sum logcontrast space, solved using an SVD."""

from dataclasses import dataclass

import numpy as np

from .geometry import _real_array, alr_mapping, clr, helmert_basis, validate_basis


@dataclass(frozen=True)
class RidgeModel:
    """Coefficients act on log amounts; their sum is zero up to rounding."""

    beta: tuple[float, ...]
    intercept: float
    alpha: float
    rank: int

    def predict(self, x):
        c = clr(x)
        if c.shape[1] != len(self.beta):
            raise ValueError("prediction components must match the training columns")
        try:
            with np.errstate(over="raise", invalid="raise"):
                result = self.intercept + c @ self.beta
        except FloatingPointError as exc:
            raise ValueError("prediction exceeds float64 arithmetic range") from exc
        if not np.isfinite(result).all():
            raise ValueError("nonfinite prediction")
        return result


def _training_targets(y, n, alpha):
    y = _real_array(y, "y")
    if n < 2 or y.shape != (n,):
        raise ValueError("fit needs at least two rows and a one-dimensional matching y")
    alpha = _real_array(alpha, "alpha")
    if alpha.ndim != 0 or not alpha > 0:
        raise ValueError("alpha must be a finite positive scalar")
    with np.errstate(over="ignore", under="ignore"):
        penalty = float(alpha) * n
    if not np.isfinite(penalty) or penalty <= 0:
        raise ValueError("n * alpha must be finite and positive")
    return y, float(alpha)


def _fit_mapping(c, y, alpha, mapping, standardize):
    y, alpha = _training_targets(y, len(c), alpha)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            z = c @ mapping
            centered = z - z.mean(axis=0)
            scales = np.ones(z.shape[1])
            if standardize:
                scales = np.sqrt(np.mean(centered ** 2, axis=0))
                scales = np.where(scales == 0, 1.0, scales)
            centered = centered / scales
            ymean = y.mean()
            yc = y - ymean
            u, s, vt = np.linalg.svd(centered, full_matrices=False)
            # alpha > 0: retain every singular value; rank is diagnostic only.
            weights = s / (s ** 2 + len(c) * alpha)
            theta = vt.T @ (weights * (u.T @ yc))
            beta = mapping @ (theta / scales)
            intercept = ymean - c.mean(axis=0) @ beta
            tolerance = np.finfo(float).eps * max(centered.shape) * s[0]
            rank = int(np.sum(s > tolerance))
    except (FloatingPointError, np.linalg.LinAlgError) as exc:
        raise ValueError("fit failed within float64 arithmetic") from exc
    if not np.isfinite(beta).all() or not np.isfinite(intercept):
        raise ValueError("nonfinite fitted parameters")
    return RidgeModel(tuple(float(b) for b in beta), float(intercept), alpha, rank)


def fit_ilr(x, y, *, alpha=1.0, basis=None, standardize_coordinates=False):
    """Fit MSE + alpha * ||beta||^2 with an unpenalized intercept.

    Standardization is an opt-in counterexample: it changes the penalty and
    generally loses invariance under orthogonal changes of the ILR basis.
    """
    c = clr(x)
    d = c.shape[1]
    if not isinstance(standardize_coordinates, (bool, np.bool_)):
        raise ValueError("standardize_coordinates must be boolean")
    basis = helmert_basis(d) if basis is None else validate_basis(basis, d)
    return _fit_mapping(c, y, alpha, basis, standardize_coordinates)


def fit_alr(x, y, *, reference, alpha=1.0, induced_metric=True):
    """Fit in ALR coordinates, using gamma' A' A gamma by default.

    With induced_metric=False, the penalty is ||gamma||^2 instead. It then
    depends on the choice of denominator component.
    """
    c = clr(x)
    if not isinstance(induced_metric, (bool, np.bool_)):
        raise ValueError("induced_metric must be boolean")
    mapping = alr_mapping(c.shape[1], reference)
    if induced_metric:
        # G=A.T A=L L.T; A L^{-T} is orthonormal. Solve, do not invert.
        lower = np.linalg.cholesky(mapping.T @ mapping)
        mapping = np.linalg.solve(lower, mapping.T).T
    return _fit_mapping(c, y, alpha, mapping, False)
