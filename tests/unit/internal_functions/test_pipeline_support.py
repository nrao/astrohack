import sys
import types

import numpy as np
import pytest

from astrohack.utils.pipeline_support import (
    basic_holography_parser,
    fetch_ms_metadata_for_holography,
    find_scanning_antennas,
    keep_on_the_fly_data,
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

    def observatorynames(self):
        return ["EVLA"]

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


class _PointingTable:
    """Samples of a pointing table for the conditions that find_scanning_antennas uses"""

    columns: dict = {}

    def __init__(self, selected=None):
        self.selected = selected

    def open(self, name):
        pass

    def close(self):
        pass

    def nrows(self):
        return np.count_nonzero(self.selected)

    def taql(self, command):
        selected = np.ones(len(self.columns["ANTENNA_ID"]), dtype=bool)
        for name in ("POINTING_OFFSET", "TARGET", "ENCODER"):
            if f"({name} != 0)" in command or f"({name}) > 1e-12" in command:
                values = self.columns[name]
                selected &= np.any(values != 0, axis=tuple(range(values.ndim - 1)))
        if "ANTENNA_ID == " in command:
            selected &= self.columns["ANTENNA_ID"] == int(command.split()[-1])
        return _PointingTable(selected)

    def getcol(self, name):
        return self.columns[name][..., self.selected]


def _use_pointing_table(monkeypatch, antenna, **columns):
    zero = np.zeros((2, 1, antenna.size))
    columns = {"TARGET": zero, "ENCODER": zero[:, 0], **columns}
    monkeypatch.setattr(_PointingTable, "columns", {"ANTENNA_ID": antenna, **columns})
    monkeypatch.setitem(
        sys.modules, "casatools", types.SimpleNamespace(table=_PointingTable)
    )


def test_scanning_antennas(monkeypatch):
    """A tracking antenna can have a few samples with an offset, and an antenna can have no samples"""
    offset = np.zeros((2, 1, 300))
    offset[0, 0, :99] = offset[0, 0, 100:102] = 1e-3
    _use_pointing_table(monkeypatch, np.repeat([0, 1, 2], 100), POINTING_OFFSET=offset)
    is_moving = find_scanning_antennas("test.ms", 4, (10.0, 20.0))
    np.testing.assert_array_equal(is_moving, [True, False, False, False])


def test_scanning_antennas_from_the_encoders(monkeypatch):
    """The pointing table can have the offsets of the raster for the antennas that track the source"""
    n_side = 27
    time = 10.0 * np.arange(n_side**2)
    x, y = np.meshgrid(
        np.linspace(-0.017, 0.017, n_side), np.linspace(-0.017, 0.017, n_side)
    )
    offset = np.stack([x.ravel(), y.ravel()])
    source = np.stack(
        [2 + 1.5 * time / time[-1], 1 + 0.25 * np.sin(np.pi * time / time[-1])]
    )
    moving = source + offset / np.stack([np.cos(source[1]), np.ones(time.size)])
    _use_pointing_table(
        monkeypatch,
        np.repeat([0, 1], time.size),
        TIME=np.tile(time, 2),
        POINTING_OFFSET=np.tile(offset, 2)[:, None],
        ENCODER=np.concatenate([source + 0.005, moving - 0.005], axis=1),
    )
    is_moving = find_scanning_antennas("test.ms", 2, (0.0, time[-1]))
    np.testing.assert_array_equal(is_moving, [False, True])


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


@pytest.mark.parametrize("option, value", [("all", "all"), ("3", 3)])
def test_number_of_baselines_to_average(option, value):
    parser = basic_holography_parser("holography", ["calibration"])
    arguments = parser.parse_args(["data.ms", "--baseline-average-nearest", option])
    assert arguments.baseline_average_nearest == value
