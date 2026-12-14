"""Logratio geometry; zero replacement is explicit and never automatic."""

import numpy as np


def _real_array(value, name):
    raw = np.asarray(value)
    if raw.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain real numbers")
    with np.errstate(over="ignore", invalid="ignore"):
        result = raw.astype(np.float64)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must be finite in float64")
    return result


def _composition_matrix(x, *, allow_zero=False):
    x = _real_array(x, "X")
    if x.ndim != 2 or x.shape[0] < 1 or x.shape[1] < 2:
        raise ValueError("X must have shape (n >= 1, d >= 2)")
    if np.any(x < 0) or (not allow_zero and np.any(x == 0)):
        raise ValueError("X must be strictly positive; handle zeros explicitly")
    if np.any(np.max(x, axis=1) == 0):
        raise ValueError("each row needs at least one positive component")
    return x


def clr(x):
    """Centered logratios of positive amounts; row normalization is unnecessary."""
    logs = np.log(_composition_matrix(x))
    return logs - logs.mean(axis=1, keepdims=True)


def helmert_basis(d):
    """An orthonormal basis for the d-dimensional zero-sum subspace."""
    if isinstance(d, (bool, np.bool_)) or not isinstance(d, (int, np.integer)) or d < 2:
        raise ValueError("d must be an integer >= 2")
    basis = np.zeros((d, d - 1))
    for k in range(d - 1):
        scale = np.sqrt((k + 1) * (k + 2))
        basis[:k + 1, k] = 1 / scale
        basis[k + 1, k] = -(k + 1) / scale
    return basis


def validate_basis(basis, d):
    basis = _real_array(basis, "basis")
    if basis.shape != (d, d - 1):
        raise ValueError("basis must have shape (d, d - 1)")
    with np.errstate(over="ignore", invalid="ignore"):
        orthogonal = np.allclose(basis.T @ basis, np.eye(d - 1), atol=1e-10, rtol=0)
        zero_sum = np.allclose(basis.sum(axis=0), 0, atol=1e-10, rtol=0)
    if not (orthogonal and zero_sum):
        raise ValueError("basis must be orthonormal with zero-sum columns")
    return basis


def alr_mapping(d, reference):
    """Columns e_j - e_reference, with j in ascending order excluding reference."""
    helmert_basis(d)  # Validate d consistently.
    if (isinstance(reference, (bool, np.bool_))
            or not isinstance(reference, (int, np.integer))
            or not 0 <= reference < d):
        raise ValueError("reference must be an integer in [0, d)")
    others = [j for j in range(d) if j != reference]
    mapping = np.eye(d)[:, others]
    mapping[reference, :] = -1
    return mapping


def multiplicative_replace(x, delta):
    """Close rows, give every zero mass delta, preserve ratios among positives.

    Delta is a proportion per zero, not a pseudocount. Structural zeros need a
    different model; this operation does not infer the cause of observed zeros.
    """
    x = _composition_matrix(x, allow_zero=True)
    delta = _real_array(delta, "delta")
    if delta.ndim != 0 or not 0 < delta < 1:
        raise ValueError("delta must be a scalar in (0, 1)")
    zero = x == 0
    k = zero.sum(axis=1, keepdims=True)
    if np.any(k * delta >= 1):
        raise ValueError("number of zeros times delta must be < 1 in every row")
    scaled = x / x.max(axis=1, keepdims=True)
    proportions = scaled / scaled.sum(axis=1, keepdims=True)
    replaced = np.where(zero, delta, proportions * (1 - k * delta))
    if np.any(replaced <= 0):
        raise ValueError("positive component underflow during normalization")
    return replaced
