"""Zernike models of the aperture illumination in the convention of XRADIO's antenna response models.

Basis ``zernike_osa``, frame ``altaz``: l and x point to increasing azimuth, m and y to increasing elevation, and
J(l, m) = integral A(x, y) exp(+2 pi i (l x + m y) / lambda) over the disc. Directions are in units of
lambda / diameter of the disc.
"""

from functools import lru_cache

import numpy as np
from scipy.special import eval_jacobi, jv

# lambda / diameter. A motion of this size changes the beam by less than 1e-4 of its peak
NEGLIGIBLE_MOTION = 0.02


def n_zernike_terms(order):
    """Number of terms up to a radial order"""
    return (order + 1) * (order + 2) // 2


def _radial_and_azimuthal_orders(n_term):
    """Radial and azimuthal order of each OSA/ANSI index"""
    index = np.arange(n_term)
    n = np.floor((np.sqrt(8.0 * index + 1) - 1) / 2).astype(int)
    return n, 2 * index - n * (n + 2)


def zernike_aperture_terms(n_term, x, y):
    """
    Normalized Zernike polynomials on the disc
    Args:
        n_term: Number of terms, in the order of the OSA/ANSI index
        x: Positions along azimuth in radii of the disc
        y: Positions along elevation in radii of the disc

    Returns:
        Polynomials [position, term]
    """
    rho, theta = np.hypot(x, y), np.arctan2(y, x)
    terms = []
    for n, m in zip(*_radial_and_azimuthal_orders(n_term), strict=True):
        k = (n - abs(m)) // 2
        radial = (-1) ** k * rho ** abs(m) * eval_jacobi(k, abs(m), 0, 1 - 2 * rho**2)
        angular = np.cos(m * theta) if m >= 0 else np.sin(-m * theta)
        terms.append(np.sqrt((n + 1) * (2 if m else 1)) * radial * angular)
    return np.stack(terms, axis=1)


@lru_cache
def _aperture_grid(n_term):
    """Points on the disc, the polynomials on them, and the matrix that fits the polynomials to values on them"""
    axis = np.linspace(-1, 1, 61)
    x, y = (a.ravel() for a in np.meshgrid(axis, axis))
    inside = np.hypot(x, y) <= 1
    x, y = x[inside], y[inside]
    terms = zernike_aperture_terms(n_term, x, y)
    return x, y, terms, np.linalg.pinv(terms)


def add_aperture_phase(coefficients, i_term, phase, n_iterations=4):
    """
    Multiply the illumination by exp(i phase Z), with the same phase for all correlations
    Args:
        coefficients: Coefficients [2, 2, term], normalized to J(0) = 1
        i_term: OSA/ANSI index of the polynomial Z
        phase: rms phase over the disc in rad

    Returns:
        Coefficients of the product, with the mean centre of the parallel hands at l = m = 0 and J(0) = 1
    """
    n_term = coefficients.shape[-1]
    x, y, terms, fit = _aperture_grid(n_term)
    illumination = (coefficients @ terms.T) * np.exp(1j * phase * terms[:, i_term])
    tilt = np.zeros(2)
    for _ in range(n_iterations):
        product = illumination * np.exp(1j * (tilt[0] * x + tilt[1] * y)) @ fit.T
        gain = np.linalg.inv(np.pi * product[..., 0])
        product = np.einsum("pa,aqj->pqj", gain, product)
        tilt += np.pi * parallel_hand_centres(product).mean(axis=0)
    return product


def zernike_beam_terms(n_term, l_at, m_at):
    """
    Transform of each normalized Zernike polynomial on the disc
    Args:
        n_term: Number of terms, in the order of the OSA/ANSI index
        l_at: Directions l
        m_at: Directions m

    Returns:
        Transform [direction, term]
    """
    k = np.maximum(np.pi * np.hypot(l_at, m_at), 1e-12)
    phi = np.arctan2(m_at, l_at)
    n, m = _radial_and_azimuthal_orders(n_term)
    bessel = {order: jv(order + 1, k) / k for order in set(n.tolist())}
    terms = np.empty((k.size, n_term), dtype=complex)
    for i, (order, frequency) in enumerate(zip(n.tolist(), m.tolist(), strict=True)):
        norm = np.sqrt((order + 1) * (2 if frequency else 1))
        angular = np.cos if frequency >= 0 else np.sin
        terms[:, i] = (
            2 * np.pi * 1j**order * norm * bessel[order] * angular(abs(frequency) * phi)
        )
    return terms


def moving_beam_terms(n_term, l_at, m_at, motion):
    """
    Mean of zernike_beam_terms along the path of the beam during an integration
    Args:
        n_term: Number of terms, in the order of the OSA/ANSI index
        l_at: Directions l at the middle of the integration
        m_at: Directions m at the middle of the integration
        motion: Changes of l and m from the start to the end of the integration [direction, 2]

    Returns:
        Mean transform [direction, term]
    """
    if np.max(np.hypot(*motion.T), initial=0.0) < NEGLIGIBLE_MOTION:
        return zernike_beam_terms(n_term, l_at, m_at)
    positions = np.stack([l_at, m_at])
    nodes, weights = np.polynomial.legendre.leggauss(3)
    return sum(
        weight / 2 * zernike_beam_terms(n_term, *(positions + node / 2 * motion.T))
        for node, weight in zip(nodes, weights, strict=True)
    )


def parallel_hand_centres(coefficients, step=0.04):
    """
    Maximum of the power of each parallel hand, from a parabola through 9 x 9 points about the axis
    Args:
        coefficients: Coefficients [2, 2, term]
        step: Distance between the points

    Returns:
        Directions l and m of the two centres [2, 2]
    """
    grid = np.arange(-4, 5) * step
    l_at, m_at = (axis.ravel() for axis in np.meshgrid(grid, grid, indexing="ij"))
    design = np.stack(
        [np.ones_like(l_at), l_at, m_at, l_at**2, l_at * m_at, m_at**2], axis=1
    )
    hands = coefficients[[0, 1], [0, 1]]
    power = np.abs(zernike_beam_terms(hands.shape[1], l_at, m_at) @ hands.T) ** 2
    fit = np.linalg.lstsq(design, power, rcond=None)[0]
    return np.array(
        [np.linalg.solve([[2 * p[3], p[4]], [p[4], 2 * p[5]]], -p[1:3]) for p in fit.T]
    )


class ZernikeNormalEquations:
    """Weighted least squares fit of Zernike terms to samples of a voltage pattern, for the four correlations in the
    order RR, RL, LR, LL or XX, XY, YX, YY. The terms are nested, so a fit of a lower order needs only a part of the
    equations."""

    def __init__(self, order):
        n_term = n_zernike_terms(order)
        self.order = order
        self.matrix = np.zeros((4, n_term, n_term), dtype=complex)
        self.vector = np.zeros((4, n_term), dtype=complex)
        self.power = np.zeros(4)
        self.n_sample = np.zeros(4, dtype=int)

    def add(self, l_at, m_at, vis, weight, motion=None):
        """
        Add samples
        Args:
            l_at: Directions l [time]
            m_at: Directions m [time]
            vis: Visibilities [time, 4]
            weight: Weights [time, 4]
            motion: Changes of l and m during each integration [time, 2]
        """
        if motion is None:
            motion = np.zeros((len(l_at), 2))
        terms = moving_beam_terms(self.vector.shape[1], l_at, m_at, motion)
        for i_pol in range(4):
            pol_vis, pol_weight = vis[:, i_pol], weight[:, i_pol]
            weighted_terms = terms.conj().T * pol_weight
            self.matrix[i_pol] += weighted_terms @ terms
            self.vector[i_pol] += weighted_terms @ pol_vis
            self.power[i_pol] += np.sum(pol_weight * np.abs(pol_vis) ** 2)
            self.n_sample[i_pol] += np.count_nonzero(pol_weight)

    def usable_order(self, max_condition):
        """Highest order whose fit has a condition number of at most max_condition, -1 if a correlation has no data"""
        if np.any(self.n_sample == 0):
            return -1
        for order in range(self.order, 0, -1):
            n_term = n_zernike_terms(order)
            condition = np.linalg.cond(self.matrix[:, :n_term, :n_term])
            if np.all(np.sqrt(condition) <= max_condition):
                return order
        return 0

    def solve(self, order):
        """
        Fit all terms up to an order, normalized to J(0)^-1 J(l, m): C_j := (pi C_0)^-1 C_j
        Args:
            order: Highest radial order

        Returns:
            Coefficients [2, 2, term] and their standard errors from the scatter of the residuals, without the error
            of the normalization
        """
        n_term = n_zernike_terms(order)
        matrix, vector = self.matrix[:, :n_term, :n_term], self.vector[:, :n_term]
        solution = np.linalg.solve(matrix, vector[..., None])[..., 0]
        residual = self.power - np.sum(vector.conj() * solution, axis=1).real
        variance = np.diagonal(np.linalg.inv(matrix), axis1=1, axis2=2).real * (
            residual / (self.n_sample - n_term)
        ).reshape(4, 1)
        jones = solution.reshape(2, 2, n_term)
        gain = np.linalg.inv(np.pi * jones[..., 0])
        variance = np.einsum(
            "pa,aqj->pqj", np.abs(gain) ** 2, variance.reshape(2, 2, n_term)
        )
        return np.einsum("pa,aqj->pqj", gain, jones), np.sqrt(np.maximum(variance, 0))
