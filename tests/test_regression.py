import numpy as np
import pytest
from numpy.testing import assert_allclose

from comporidge import clr, fit_alr, fit_ilr, helmert_basis, multiplicative_replace
from comporidge.reference import kkt_reference


def sample(seed=37):
    rng = np.random.default_rng(seed)
    x = rng.dirichlet([.3, .7, 1.1, 2.0, .5], size=48)
    y = .8 + clr(x) @ [1, -.5, 2, -1, -1.5] + rng.normal(0, .4, len(x))
    return rng, x, y


def test_hand_computable_alr_counterexample_and_metric_correction():
    logs = np.vstack([np.eye(3), -np.eye(3)])
    x = np.exp(logs)
    y = logs @ [1, -1, 0]
    expected = [.5, -.5, 0]
    assert_allclose(fit_ilr(x, y, alpha=1 / 3).beta, expected, atol=1e-14)
    assert_allclose(fit_alr(x, y, reference=0, alpha=1 / 3, induced_metric=False).beta,
                    [.75, -.625, -.125], atol=1e-14)
    assert_allclose(fit_alr(x, y, reference=2, alpha=1 / 3, induced_metric=False).beta,
                    expected, atol=1e-14)
    for r in range(3):
        assert_allclose(fit_alr(x, y, reference=r, alpha=1 / 3).beta, expected, atol=1e-14)


@pytest.mark.parametrize("n,d", [(2, 7), (20, 2), (32, 5), (12, 12)])
def test_svd_against_independent_constrained_kkt_reference(n, d):
    rng = np.random.default_rng(n * d)
    x = np.exp(rng.normal(size=(n, d)))
    y = rng.normal(size=n)
    for alpha in [.01, .4, 20]:
        model = fit_ilr(x, y, alpha=alpha)
        beta, intercept = kkt_reference(x, y, alpha=alpha)
        assert_allclose(model.beta, beta, atol=1e-11)
        assert_allclose(model.intercept, intercept, atol=1e-11)
        # First-order optimality in the zero-sum subspace.
        gradient = clr(x).T @ (model.predict(x) - y) / n + alpha * np.array(model.beta)
        assert_allclose(gradient - gradient.mean(), 0, atol=1e-11)


def test_rotations_all_alr_references_and_column_permutations_agree():
    rng, x, y = sample()
    test = rng.dirichlet(np.ones(5), size=19)
    base = fit_ilr(x, y, alpha=.4)
    for _ in range(16):
        q, _ = np.linalg.qr(rng.normal(size=(4, 4)))
        rotated = fit_ilr(x, y, alpha=.4, basis=helmert_basis(5) @ q)
        assert_allclose(rotated.beta, base.beta, atol=1e-12)
        assert_allclose(rotated.predict(test), base.predict(test), atol=1e-12)
    for r in range(5):
        corrected = fit_alr(x, y, reference=r, alpha=.4)
        assert_allclose(corrected.beta, base.beta, atol=1e-12)
    order = rng.permutation(5)
    permuted = fit_ilr(x[:, order], y, alpha=.4)
    assert_allclose(permuted.beta, np.array(base.beta)[order], atol=1e-12)
    assert_allclose(permuted.predict(test[:, order]), base.predict(test), atol=1e-12)


def test_row_units_and_training_order_do_not_change_fit():
    rng, x, y = sample()
    base = fit_ilr(x, y, alpha=.2)
    factors = np.exp(rng.uniform(-100, 100, size=(len(x), 1)))
    changed = fit_ilr(x * factors, y, alpha=.2)
    order = rng.permutation(len(x))
    shuffled = fit_ilr(x[order], y[order], alpha=.2)
    assert_allclose(changed.beta, base.beta, atol=1e-12)
    assert_allclose(changed.predict(x * factors), base.predict(x), atol=1e-12)
    assert_allclose(shuffled.beta, base.beta, atol=1e-12)


def test_multiplicative_component_effect_is_beta_times_log_factor():
    _, x, y = sample()
    model = fit_ilr(x, y)
    for j in range(5):
        changed = x.copy()
        changed[:, j] *= np.exp(.7)
        changed /= changed.sum(axis=1, keepdims=True)
        assert_allclose(model.predict(changed) - model.predict(x), .7 * model.beta[j], atol=1e-12)


def test_standardizing_ilr_coordinates_changes_under_rotation():
    rng, x, y = sample()
    q, _ = np.linalg.qr(rng.normal(size=(4, 4)))
    baseline = fit_ilr(x, y, standardize_coordinates=True)
    rotated = fit_ilr(x, y, basis=helmert_basis(5) @ q, standardize_coordinates=True)
    assert np.max(np.abs(baseline.predict(x) - rotated.predict(x))) > .1


def test_additive_pseudocounts_depend_on_units_but_replacement_does_not():
    _, x, y = sample()
    model = fit_ilr(x, y)
    zero_row = np.array([[0, .2, .3, .1, .4]])
    assert abs(model.predict(zero_row + 1)[0] - model.predict(1000 * zero_row + 1)[0]) > .1
    assert_allclose(model.predict(multiplicative_replace(zero_row, .001)),
                    model.predict(multiplicative_replace(1000 * zero_row, .001)))


def test_constant_design_constant_target_and_response_shift():
    x = np.ones((8, 4))
    model = fit_ilr(x, np.arange(8.0))
    assert_allclose(model.beta, 0)
    assert model.rank == 0
    assert_allclose(model.predict([[2, 3, 4, 5]]), [3.5])
    _, x, y = sample()
    constant = fit_ilr(x, np.full(len(x), 2.5))
    assert_allclose(constant.beta, 0)
    base, shifted = fit_ilr(x, y), fit_ilr(x, y + 7)
    assert_allclose(shifted.beta, base.beta, atol=1e-12)
    assert_allclose(shifted.intercept, base.intercept + 7)


@pytest.mark.parametrize("alpha", [0, -1, np.nan, np.inf, [1], 1e308])
def test_rejects_invalid_or_unrepresentable_penalty(alpha):
    with pytest.raises(ValueError):
        fit_ilr([[1, 2], [2, 1]], [1, 2], alpha=alpha)


def test_rejects_target_shape_nonfinite_prediction_shape_and_bad_options():
    x = [[1, 2], [2, 1]]
    for y in [[1], [[1], [2]], [1, np.inf]]:
        with pytest.raises(ValueError):
            fit_ilr(x, y)
    with pytest.raises(ValueError):
        fit_ilr([[1, 2]], [1])
    with pytest.raises(ValueError):
        fit_ilr(x, [1, 2], standardize_coordinates="yes")
    with pytest.raises(ValueError):
        fit_alr(x, [1, 2], reference=0, induced_metric="yes")
    model = fit_ilr(x, [1, 2])
    with pytest.raises(ValueError):
        model.predict([[1, 2, 3]])
    with pytest.raises(ValueError):
        model.predict([[0, 1]])


def test_extreme_targets_fail_explicitly_instead_of_returning_nan():
    with pytest.raises(ValueError):
        fit_ilr([[1, 2], [2, 1]], [1e308, 1e308])
