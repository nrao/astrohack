import sys
import types

import numpy as np
import pytest

from astrohack.utils.pipeline_support import (
    basic_holography_parser,
    fetch_ms_metadata_for_holography,
    find_scanning_antennas,
    median_delays,
    rank_reference_antennas,
)

# X band pointing set-up in spectral windows 0 and 1, then S band with 3 bit samplers
SPW_NAMES = ["EVLA_X#A0C0#0", "EVLA_X#B0D0#1"]
SPW_NAMES += [f"EVLA_S#A1C1#{i}" for i in range(2, 5)]
SPW_NAMES += [f"EVLA_S#A2C2#{i}" for i in range(5, 7)]


class _Metadata:
    def open(self, name):
        pass

    def done(self):
        pass

    def scansforintent(self, intent):
        if "POL" in intent:
            return np.array([1, 4])
        return np.array([1, 5] if "PHASE" in intent else [2, 3])

    def spwsforintent(self, intent):
        return np.arange(2, 7)

    def nspw(self):
        return len(SPW_NAMES)

    def timesforscans(self, scans):
        return np.array([10.0, 20.0])

    def fieldsforscans(self, scans):
        return np.array([1])

    def nchan(self, spw):
        return 128 if spw == 6 else 64

    def namesforspws(self, spw):
        return [SPW_NAMES[spw]]

    def fieldnames(self):
        return ["3C286", "3C147"]


@pytest.mark.parametrize("cross_hands, scans", [(False, "1,5"), (True, "1,4,5")])
def test_base_bands_of_different_sizes(monkeypatch, cross_hands, scans):
    """The base bands of the 3 bit samplers can have different numbers of spectral windows"""
    casatools = types.SimpleNamespace(msmetadata=_Metadata)
    monkeypatch.setitem(sys.modules, "casatools", casatools)
    param_dict = {
        "ms_name": "test.ms",
        "holography_field": None,
        "quack_nchan": 4,
        "refant": "ea10",
        "calibrate_cross_hands": cross_hands,
    }
    param_dict = fetch_ms_metadata_for_holography(param_dict, "holography")
    assert param_dict["base_bands"] == [[2, 3, 4], [5, 6]]
    assert param_dict["quacked_spw_selection"] == "2:4~60,3:4~60,4:4~60,5:4~60,6:4~124"
    assert param_dict["full_spwmap"] == list(range(7))
    assert param_dict["refant"] == "ea10"
    assert param_dict["calibration_scans"] == scans


@pytest.mark.parametrize("order", [[0, 1, 2, 3, 4, 5], [5, 3, 1, 0, 2, 4]])
def test_reference_antenna_ranking(order):
    names = ["moving", "dead_hand", "flagged", "near", "far", "middle"]
    x = [0.0, 10.0, 20.0, -30.0, 5000.0, -900.0]
    good = [[1.0, 1.0], [1.0, 0.0], [0.4, 0.4], [0.95, 0.97], [1.0, 1.0], [0.96, 0.96]]
    positions = np.zeros((6, 3))
    positions[:, 0] = x
    ranked = rank_reference_antennas(
        [names[i] for i in order],
        positions[order],
        np.array(good)[order],
        np.array([name == "moving" for name in names])[order],
    )
    assert ranked == ["near", "middle", "flagged", "far"]


def test_scanning_antennas(monkeypatch):
    """A tracking antenna can have a few samples with an offset, and an antenna can have no samples"""
    all_samples = np.repeat([0, 1, 2], 100)
    with_offset = np.repeat([0, 1], [99, 2])

    class Table:
        def __init__(self, antennas=None):
            self.antennas = antennas

        def open(self, name):
            pass

        def close(self):
            pass

        def taql(self, command):
            return Table(with_offset if "POINTING_OFFSET" in command else all_samples)

        def getcol(self, name):
            return self.antennas

    monkeypatch.setitem(sys.modules, "casatools", types.SimpleNamespace(table=Table))
    is_moving = find_scanning_antennas("test.ms", 4, (10.0, 20.0))
    np.testing.assert_array_equal(is_moving, [True, False, False, False])


def test_delays_with_interference():
    """Strong interference in two of the five windows of a base band does not change the delays"""
    spws, _, antennas = (
        x.ravel() for x in np.meshgrid(np.arange(2, 9), np.arange(20), [0, 1])
    )
    truth = np.stack([1.0 * antennas, -2.0 * antennas]) * np.where(spws < 7, 1, 3)
    rng = np.random.default_rng(1)
    delays = truth + rng.normal(0, 0.1, truth.shape)
    bad = np.isin(spws, [3, 4])
    delays[:, bad] = rng.uniform(-240, 240, (2, bad.sum()))
    lost = (antennas == 1) & (spws > 6)
    flags = np.stack([np.zeros(spws.size, bool), lost])
    result = median_delays(delays, flags, spws, antennas, [[2, 3, 4, 5, 6], [7, 8]])
    np.testing.assert_array_equal(np.isnan(result), flags)
    np.testing.assert_allclose(result[~flags], truth[~flags], atol=0.05)


@pytest.mark.parametrize("option, value", [("all", "all"), ("3", 3)])
def test_number_of_baselines_to_average(option, value):
    parser = basic_holography_parser("holography", ["calibration"])
    arguments = parser.parse_args(["data.ms", "--baseline-average-nearest", option])
    assert arguments.baseline_average_nearest == value
