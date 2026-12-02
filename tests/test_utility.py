import math

import numpy as np
import pytest
import torch

from merton.utility import crra_from_log_wealth, empirical_log_ce, inverse_crra_log


def test_log_utility_is_log_wealth():
    log_w = np.array([-0.5, 0.0, 0.3])
    np.testing.assert_allclose(crra_from_log_wealth(log_w, 1.0), log_w)


def test_crra_matches_power_formula():
    w = np.array([0.5, 1.0, 2.0])
    for gamma in (0.5, 2.0, 5.0):
        expected = w ** (1 - gamma) / (1 - gamma)
        np.testing.assert_allclose(crra_from_log_wealth(np.log(w), gamma), expected)


@pytest.mark.parametrize("gamma", [0.5, 1.0, 2.0, 8.0])
def test_inverse_round_trip(gamma):
    log_w = 0.37
    u = float(crra_from_log_wealth(np.array(log_w), gamma))
    assert inverse_crra_log(u, gamma) == pytest.approx(log_w, abs=1e-12)


@pytest.mark.parametrize("gamma", [0.0, -1.0])
def test_rejects_non_positive_gamma(gamma):
    with pytest.raises(ValueError):
        crra_from_log_wealth(np.zeros(1), gamma)


@pytest.mark.parametrize("gamma", [1.0, 2.0, 5.0])
def test_empirical_ce_matches_lognormal_formula(gamma):
    # log W ~ N(m, s^2)  =>  log CE = m + (1 - gamma) s^2 / 2
    m, s = 0.05, 0.2
    log_w = np.random.default_rng(0).normal(m, s, size=400_000)
    expected = m + 0.5 * (1 - gamma) * s**2
    assert empirical_log_ce(log_w, gamma) == pytest.approx(expected, abs=2e-3)


def test_empirical_ce_of_constant_wealth_is_that_wealth():
    assert empirical_log_ce(np.full(10, math.log(1.5)), 3.0) == pytest.approx(math.log(1.5))


def test_torch_input_is_differentiable():
    log_w = torch.tensor([0.1, -0.2], requires_grad=True)
    crra_from_log_wealth(log_w, 2.0).sum().backward()
    # dU/dlogW = W^(1-gamma) = exp(-log W) for gamma = 2
    torch.testing.assert_close(log_w.grad, torch.exp(-log_w.detach()))
