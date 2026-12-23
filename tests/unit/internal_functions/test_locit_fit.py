"""The two fitting engines of locit on simulated delays."""

import numpy as np
import pytest

from astrohack.core import locit
from astrohack.utils.algorithms import least_squares, least_squares_jit


@pytest.mark.parametrize("fit_rate", [False, True])
@pytest.mark.parametrize("fit_kterm", [False, True])
def test_engines_agree(fit_kterm, fit_rate):
    """Test that the linear algebra engine gives the same values and errors as scipy, and that they fit the truth"""
    rng = np.random.default_rng(1)
    n_scans, latitude = 200, np.radians(34.1)
    hour_angle = rng.uniform(-1, 1, n_scans)
    declination = rng.uniform(-0.3, 1.2, n_scans)
    elevation = np.arcsin(
        np.sin(latitude) * np.sin(declination)
        + np.cos(latitude) * np.cos(declination) * np.cos(hour_angle)
    )
    time = np.sort(rng.uniform(0, 0.3, n_scans))
    coordinates = np.array([hour_angle, declination, elevation, time])

    # Fixed delay, x, y and z position [s], elevation axis offset [s] and delay rate [s/day]
    truth = [2e-10, 3e-12, -5e-12, 1e-11] + fit_kterm * [2e-12] + fit_rate * [4e-13]
    model, _ = locit._define_fit_function(fit_kterm, fit_rate)
    delays = model(coordinates, *truth) + rng.normal(scale=1e-12, size=n_scans)

    fit, variance = locit._solve_linear_algebra(
        coordinates, delays, fit_kterm, fit_rate
    )
    errors = np.sqrt(variance)
    np.testing.assert_array_less(np.abs(fit - truth), 4 * errors)

    scipy_fit, scipy_variance = locit._solve_scipy_optimize_curve_fit(
        coordinates, delays, fit_kterm, fit_rate
    )
    np.testing.assert_array_less(np.abs(fit - scipy_fit), 0.01 * errors)
    np.testing.assert_allclose(errors, np.sqrt(scipy_variance), rtol=1e-3)


@pytest.mark.parametrize("engine", ["numpy", "numba", "numba as Python"])
def test_errors_of_a_mean(engine):
    """Test the errors of both least squares functions on a mean, where they are known"""
    samples = np.array([1.0, 2.0, 4.0, 5.0])
    ones = np.ones([4, 1])
    if engine == "numpy":
        mean, variance, _, sigma = least_squares(ones, samples, return_sigma=True)
    elif engine == "numba":
        mean, variance, _, sigma = least_squares_jit(ones, samples)
    else:
        mean, variance, _, sigma = least_squares_jit.py_func(ones, samples)

    np.testing.assert_allclose(mean, 3)
    np.testing.assert_allclose(sigma, samples.std(ddof=1))
    np.testing.assert_allclose(variance, samples.var(ddof=1) / 4)
