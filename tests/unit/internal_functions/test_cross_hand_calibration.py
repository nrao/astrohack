import numpy as np

from astrohack.utils.cross_hand_calibration import (
    center_leakages,
    edge_channels,
    identify_standard,
    linear_polarization,
)


def test_centered_leakages_give_the_same_cross_hands():
    """An unpolarized source gives d_R(i) + conj(d_L(j)), which the common shift of the leakages must not change."""
    rng = np.random.default_rng(1)
    shape = (2, 3, 5)
    leakage = 0.05 * (rng.normal(size=shape) + 1j * rng.normal(size=shape))
    flags = np.zeros(shape, dtype=bool)
    flags[:, 1, 2] = True
    flags[0, 2, 4] = True
    centered = center_leakages(leakage, flags)

    def cross_hands(d):
        return d[0][:, :, None] + np.conj(d[1])[:, None, :]

    good = ~(flags[0][:, :, None] | flags[1][:, None, :])
    np.testing.assert_allclose(cross_hands(centered)[good], cross_hands(leakage)[good])
    np.testing.assert_array_equal(centered[flags], leakage[flags])
    both = ~flags.any(axis=0)
    for channel in range(shape[1]):
        d_r, d_l = centered[:, channel, both[channel]]
        np.testing.assert_allclose(np.mean(d_r - np.conj(d_l)), 0, atol=1e-15)


def test_polarization_of_the_standards():
    """The calibrators are found by their direction, and 3C286 has an angle of 33 degrees at 3 GHz."""
    direction = np.radians([202.784533, 30.509155])
    assert identify_standard(direction) == "3C286"
    assert identify_standard(direction + np.radians(0.1)) is None
    # The right ascension of a phase center can be negative
    assert identify_standard(direction - [2 * np.pi, 0]) == "3C286"
    q, u = linear_polarization("3C286", 2.95e9, 2014.4)
    np.testing.assert_allclose(np.hypot(q, u), 0.108)
    np.testing.assert_allclose(np.degrees(np.arctan2(u, q)) / 2, 33)


def test_edge_channels():
    assert edge_channels({2: 64, 3: 8}, 3) == ["2:0;1;2;62;63", "3:0;1;2;6;7"]
    assert edge_channels({2: 64}, 1) == ["2:0"]
    assert edge_channels({2: 64}, 0) == []
