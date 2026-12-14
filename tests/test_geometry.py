import numpy as np
import pytest
from numpy.testing import assert_allclose

from comporidge import clr, helmert_basis, multiplicative_replace
from comporidge.geometry import alr_mapping, validate_basis


@pytest.mark.parametrize("d", [2, 3, 7, 20])
def test_basis_spans_exact_zero_sum_projection(d):
    b = helmert_basis(d)
    assert_allclose(b.T @ b, np.eye(d - 1), atol=1e-14)
    assert_allclose(b @ b.T, np.eye(d) - np.ones((d, d)) / d, atol=1e-14)
    validate_basis(b, d)


def test_clr_matches_hand_logratios_and_row_rescaling():
    x = np.exp([[0, 1, 2], [-2, 0, 5]])
    assert_allclose(clr(x), [[-1, 0, 1], [-3, -1, 4]], atol=1e-14)
    assert_allclose(clr(x * [[1e-100], [1e100]]), clr(x), atol=1e-12)


def test_clr_does_not_close_extreme_amounts_before_taking_logs():
    x = np.array([[np.nextafter(0.0, 1.0), np.finfo(float).max]])
    actual = clr(x)
    expected = (np.log(x[0, 0]) - np.log(x[0, 1])) / 2
    assert_allclose(actual, [[expected, -expected]])


def test_alr_mapping_reproduces_pairwise_logratios():
    x = np.array([[2.0, 3.0, 7.0, 11.0]])
    for r in range(4):
        others = [j for j in range(4) if j != r]
        assert_allclose(clr(x) @ alr_mapping(4, r), np.log(x[:, others] / x[:, [r]]))


def test_replacement_conserves_mass_and_positive_ratios():
    x = np.array([[0, 2, 3, 0], [1, 2, 3, 4]])
    actual = multiplicative_replace(x, .1)
    assert_allclose(actual, [[.1, .32, .48, .1], [.1, .2, .3, .4]])
    assert_allclose(actual.sum(axis=1), 1)
    assert_allclose(actual[0, 1] / actual[0, 2], 2 / 3)
    assert_allclose(multiplicative_replace(x * [[1e100], [1e-100]], .1), actual)


@pytest.mark.parametrize("bad", [
    [[0, 1]], [[-1, 2]], [[np.inf, 1]], [[np.nan, 1]],
    [1, 2], [[1]], np.empty((0, 2)), [[1 + 2j, 3]], [[True, False]],
])
def test_clr_rejects_inputs_outside_positive_finite_matrix_contract(bad):
    with pytest.raises(ValueError):
        clr(bad)


def test_replacement_rejects_invalid_delta_empty_rows_and_underflow():
    for x, delta in [
        ([[0, 1, 0]], .5), ([[0, 0]], .1), ([[1, 2]], 0),
        ([[1, 2]], np.nan), ([[1, 2]], [.1]), ([[1, -1]], .1),
        ([[np.nextafter(0.0, 1.0), np.finfo(float).max]], .1),
    ]:
        with pytest.raises(ValueError):
            multiplicative_replace(x, delta)


def test_rejects_invalid_basis_and_indices():
    for d in [1, 3.0, True]:
        with pytest.raises(ValueError):
            helmert_basis(d)
    for r in [-1, 3, 1.0, True]:
        with pytest.raises(ValueError):
            alr_mapping(3, r)
    for b in [np.eye(3), np.ones((3, 2)), helmert_basis(3) * 2, helmert_basis(3) + .1]:
        with pytest.raises(ValueError):
            validate_basis(b, 3)
