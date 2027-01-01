"""Normalization of the gridded beams of an antenna whose parallel hands differ in phase."""

import numpy as np
import pytest

from astrohack.utils.gridding import _normalize_beam


@pytest.mark.parametrize("phase_difference", [0.0, 60.0, 120.0, 180.0])
@pytest.mark.parametrize(
    "pol_axis", [["RR", "RL", "LR", "LL"], ["XX", "XY", "YX", "YY"]]
)
def test_parallel_hands_differ_in_phase(pol_axis, phase_difference):
    """The phase between the hands must not change the amplitudes, and the beam must keep its relative phases"""
    axis = np.arange(21) - 10
    pattern = np.exp(-(axis[:, None] ** 2 + axis[None, :] ** 2) / 18.0)
    gains = np.array([3.0, 0.3j, -0.3, 2.0 * np.exp(1j * np.radians(phase_difference))])
    beam_grid = (gains[:, None, None] * pattern)[None]

    normalized, divisor = _normalize_beam(beam_grid.copy(), 1, pol_axis, "test")

    # The mean amplitude of the two parallel hands is 2.5
    np.testing.assert_allclose(normalized, beam_grid / 2.5, atol=1e-12)
    np.testing.assert_allclose(divisor, 2.5)
