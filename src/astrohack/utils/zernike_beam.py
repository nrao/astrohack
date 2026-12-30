"""Zernike models of the aperture illumination in the convention of XRADIO's antenna response models.

Basis ``zernike_osa``, frame ``altaz``: l and x point to increasing azimuth, m and y to increasing elevation, and
J(l, m) = integral A(x, y) exp(+2 pi i (l x + m y) / lambda) over the disc. Directions are in units of
lambda / diameter of the disc.
"""

import numpy as np
from scipy.special import jv


def n_zernike_terms(order):
    """Number of terms up to a radial order"""
    return (order + 1) * (order + 2) // 2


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
    index = np.arange(n_term)
    k = np.maximum(np.pi * np.hypot(l_at, m_at), 1e-12)
    phi = np.arctan2(m_at, l_at)
    n = np.floor((np.sqrt(8.0 * index + 1) - 1) / 2).astype(int)
    m = 2 * index - n * (n + 2)
    bessel = {order: jv(order + 1, k) / k for order in set(n.tolist())}
    terms = np.empty((k.size, n_term), dtype=complex)
    for i, (order, frequency) in enumerate(zip(n.tolist(), m.tolist(), strict=True)):
        norm = np.sqrt((order + 1) * (2 if frequency else 1))
        angular = np.cos if frequency >= 0 else np.sin
        terms[:, i] = (
            2 * np.pi * 1j**order * norm * bessel[order] * angular(abs(frequency) * phi)
        )
    return terms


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

    def add(self, l_at, m_at, vis, weight):
        """
        Add samples
        Args:
            l_at: Directions l [time]
            m_at: Directions m [time]
            vis: Visibilities [time, 4]
            weight: Weights [time, 4]
        """
        terms = zernike_beam_terms(self.vector.shape[1], l_at, m_at)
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
