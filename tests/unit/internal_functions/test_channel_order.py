"""Spectral windows with descending frequencies, and with a single channel."""

import numpy as np

from astrohack.core.extract_holog import _get_freq_summary
from astrohack.utils.algorithms import chunked_average
from astrohack.utils.gridding import _create_average_chan_map

FREQ = 100e9 + 31.25e6 * np.arange(64)


def _average(freq, vis, weight):
    chan_map, chunk_freq = _create_average_chan_map(freq, 0.005)
    return *chunked_average(vis, weight, chan_map, chunk_freq), chunk_freq


def test_chunked_average_does_not_depend_on_the_channel_order():
    """Test that all channels are averaged, whether their frequencies ascend or descend"""
    rng = np.random.default_rng(0)
    vis = rng.normal(size=(5, 64, 2)) + 1j * rng.normal(size=(5, 64, 2))
    weight = rng.uniform(size=(5, 64, 2))
    average, weight_sum, chunk_freq = _average(FREQ, vis, weight)
    assert chunk_freq.size == 3
    np.testing.assert_allclose(weight_sum.sum(axis=1), weight.sum(axis=1))

    reverse = _average(FREQ[::-1], vis[:, ::-1], weight[:, ::-1])
    np.testing.assert_allclose(reverse[0], average)
    np.testing.assert_allclose(reverse[1], weight_sum)


def test_frequency_summary():
    """Test the width and the range of a window in both orders, and of a single channel"""
    width = np.full(FREQ.size, 31.25e6)
    expected = [100e9 - 15.625e6, 102e9 - 15.625e6]
    for summary in (
        _get_freq_summary(FREQ, width),
        _get_freq_summary(FREQ[::-1], -width),
    ):
        assert summary["frequency range"] == expected
        assert summary["channel width"] == 31.25e6

    summary = _get_freq_summary(FREQ[:1], width[:1])
    assert summary["frequency range"] == [100e9 - 15.625e6, 100e9 + 15.625e6]
    assert summary["number of channels"] == 1
