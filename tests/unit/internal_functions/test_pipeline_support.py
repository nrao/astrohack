import sys
import types

import numpy as np
import pytest

from astrohack.utils.pipeline_support import (
    fetch_ms_metadata_for_holography,
    find_scanning_antennas,
    keep_on_the_fly_data,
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


def test_base_bands_of_different_sizes(monkeypatch):
    """The base bands of the 3 bit samplers can have different numbers of spectral windows"""
    casatools = types.SimpleNamespace(msmetadata=_Metadata)
    monkeypatch.setitem(sys.modules, "casatools", casatools)
    param_dict = {
        "ms_name": "test.ms",
        "holography_field": None,
        "quack_nchan": 4,
        "refant": "ea10",
    }
    param_dict = fetch_ms_metadata_for_holography(param_dict, "holography")
    assert param_dict["quacked_base_band_selection"] == [
        "2:4~60,3:4~60,4:4~60",
        "5:4~60,6:4~124",
    ]
    assert param_dict["quacked_spw_selection"] == "2:4~60,3:4~60,4:4~60,5:4~60,6:4~124"
    assert param_dict["delay_spwmap"] == [2, 2, 2, 2, 2, 5, 5]
    assert param_dict["full_spwmap"] == list(range(7))
    assert param_dict["refant"] == "ea10"
    assert param_dict["calibration_scans"] == "1,5"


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


def _off_source(antenna, first, last):
    return (
        f"antenna='{antenna}&&*' timerange='2025/06/02/{first}~2025/06/02/{last}' "
        "reason='ANTENNA_NOT_ON_SOURCE'"
    )


def test_off_source_flags_of_on_the_fly_raster():
    """Scans 5 and 6 of 60 s each are the raster, ea03 tracks the source and ea04 has no flags"""
    day = 60828 * 86400.0
    mapping_scans = {5: (day + 60, day + 120), 6: (day + 180, day + 240)}
    focus = _off_source("ea01", "00:01:00.0", "00:04:00.0").replace(
        "ANTENNA_NOT_ON_SOURCE", "FOCUS_ERROR"
    )
    others = [focus, _off_source("ea03", "00:01:10.0", "00:01:20.0")]
    scanning = {"ea01", "ea02", "ea04"}

    on_the_fly = [
        _off_source(antenna, "00:00:50.0", "00:03:59.5") for antenna in ("ea01", "ea02")
    ]
    assert (
        keep_on_the_fly_data(on_the_fly + others, scanning, mapping_scans, [4, 7])
        == [f"{command} scan='4,7'" for command in on_the_fly] + others
    )
    assert (
        keep_on_the_fly_data(on_the_fly + others, scanning, mapping_scans, []) == others
    )

    with_stops = [
        _off_source(antenna, f"00:01:{second}.0", f"00:01:{second + 3}.0")
        for antenna in ("ea01", "ea02", "ea04")
        for second in range(10, 60, 10)
    ]
    assert (
        keep_on_the_fly_data(with_stops + others, scanning, mapping_scans, [4, 7])
        == with_stops + others
    )
