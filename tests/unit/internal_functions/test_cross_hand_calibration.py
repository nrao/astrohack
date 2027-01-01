import sys
import types
from collections import defaultdict

import numpy as np
import pytest

from astrohack.scripts.holography import holography_reduction_pipeline as pipeline
from astrohack.utils import cross_hand_calibration
from astrohack.utils.cross_hand_calibration import (
    baseline_flags,
    center_leakages,
    edge_channels,
    identify_standard,
    linear_polarization,
    median_levels,
    outlying_baselines,
    solved_channels,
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
    """The calibrators are found by their direction, and the angles are those of Perley et al. (2026)."""
    direction = np.radians([202.784533, 30.509155])
    assert identify_standard(direction) == "3C286"
    assert identify_standard(direction + np.radians(0.1)) is None
    # The right ascension of a phase center can be negative
    assert identify_standard(direction - [2 * np.pi, 0]) == "3C286"
    q, u = linear_polarization("3C286", 2.95e9, 2014.4)
    np.testing.assert_allclose(np.hypot(q, u), 0.108)
    for name, frequency, angle in [
        ("3C286", 2.95, 31.18),
        ("3C286", 4.5, 32.0),
        ("3C138", 2, -12.05),
        ("3C138", 2.95, -11.86),
        ("3C138", 4.5, -11),
    ]:
        q, u = linear_polarization(name, frequency * 1e9, 2014.4)
        np.testing.assert_allclose(np.degrees(np.arctan2(u, q)) / 2, angle, atol=0.05)


@pytest.mark.parametrize("unpolarized", ["3C84", "3C147"])
def test_calibrators_of_the_cross_hands(monkeypatch, unpolarized):
    """3C84 and 3C147 give the leakages, and only the sources with a stable flux density get its model."""
    names = ["3C286", unpolarized]

    class Metadata:
        def __getattr__(self, name):
            return lambda *_: None

        def fieldsforscan(self, scan):
            return [scan - 1]

        def phasecenter(self, field):
            direction = np.radians(cross_hand_calibration._STANDARDS[names[field]])
            return {f"m{i}": {"value": value} for i, value in enumerate(direction)}

        def spwsforintent(self, intent):
            return [2]

        def scansforintent(self, intent):
            return [1]

        def chanfreqs(self, spw):
            return np.array([3e9])

        def nchan(self, spw):
            return 64

        def namesforspws(self, spw):
            return ["EVLA_S#A0C0#2"]

        def timesforscan(self, scan):
            return np.array([5.26e9])

    models = []

    def record(task, parameters, *args, **kwargs):
        if task == "setjy":
            models.append(parameters["model"])
        return True

    monkeypatch.setitem(
        sys.modules, "casatools", types.SimpleNamespace(msmetadata=Metadata)
    )
    monkeypatch.setitem(sys.modules, "casatasks.private", types.SimpleNamespace())
    monkeypatch.setattr(cross_hand_calibration, "run_casatask", record)
    monkeypatch.setattr(
        cross_hand_calibration, "flag_outlying_baselines", lambda *_: None
    )
    parameters = defaultdict(str, calibration_scans="1,2", quack_nchan=4)
    _, calibrators = cross_hand_calibration.prepare_cross_hand_calibration(
        parameters, None
    )
    assert calibrators["unpolarized_scans"] == [2]
    assert calibrators["angle_scans"] == [1]
    assert models == ["3C286_S.im"] + ["3C147_S.im"] * (unpolarized == "3C147")


def test_edge_channels():
    assert edge_channels({2: 64, 3: 8}, 3) == ["2:0;1;2;62;63", "3:0;1;2;6;7"]
    assert edge_channels({2: 64}, 1) == ["2:0"]
    assert edge_channels({2: 64}, 0) == []


def test_outlying_baselines():
    """A fault of the correlator in all channels, interference in some channels, and strong data that are flagged"""
    rng = np.random.default_rng(1)
    antenna_1, antenna_2 = (np.tile(a, 10) for a in np.triu_indices(8, 1))
    shape = (4, 64, antenna_1.size)
    visibility = 0.2 + 0.05 * (rng.normal(size=shape) + 1j * rng.normal(size=shape))
    flags = np.zeros(shape, dtype=bool)
    visibility[:, :, (antenna_1 == 1) & (antenna_2 == 4)] *= 15
    visibility[3, 40:50, (antenna_1 == 2) & (antenna_2 == 3)] *= 100
    strong_and_flagged = (antenna_1 == 5) & (antenna_2 == 6)
    visibility[:, :, strong_and_flagged] *= 100
    flags[:, :, strong_and_flagged] = True
    flags[0, :, antenna_1 == 0] = True
    levels = median_levels(visibility, flags, antenna_1, antenna_2)
    assert outlying_baselines(levels) == {(1, 4), (2, 3)}


def test_baseline_flags():
    outlying = {scan: {(0, 2)} for scan in range(20)}
    outlying[7] = {(0, 2), (1, 2), (0, 1)}
    assert baseline_flags(outlying, 11, ["ea01", "ea02", "ea03"]) == [
        "mode='manual' spw='11' antenna='ea01&ea03'",
        "mode='manual' spw='11' scan='7' antenna='ea01&ea02;ea02&ea03'",
    ]
    assert baseline_flags({1: set()}, 11, ["ea01"]) == []


def test_solved_channels():
    # 4 antennas at 2 times, antenna 3 has no solutions
    flags, times = np.zeros((10, 8), bool), np.repeat([1.0, 2.0], 4)
    flags[:, [3, 7]] = True
    assert solved_channels(flags, times, 4) == "4~13"
    flags[0, 0] = True
    assert solved_channels(flags, times, 4) == "4~13"
    # Too few antennas at one of the times
    flags[9, :2] = flags[5, 4:6] = True
    assert solved_channels(flags, times, 4) == "4~8;10~12"
    flags[:] = True
    assert solved_channels(flags, times, 4) == ""


def test_tables_of_the_cross_hand_calibration(monkeypatch):
    """Channels without a bandpass are flagged, and the ionosphere is not applied to the mapping scans"""
    calls = []

    def record(task, parameters, *args, **kwargs):
        # The lists of tables grow after the call
        calls.append(
            (
                task,
                {
                    k: list(v)
                    for k, v in parameters.items()
                    if k in ("gaintable", "spwmap", "interp")
                },
            )
        )
        return True

    calibrators = {"unpolarized_scans": [1], "angle_scans": [2], "field_names": {}}
    for module in (pipeline, cross_hand_calibration):
        monkeypatch.setattr(module, "run_casatask", record)
    monkeypatch.setattr(
        cross_hand_calibration, "_center_leakage_table", lambda name: None
    )
    monkeypatch.setattr(
        cross_hand_calibration, "_select_solved_channels", lambda _, spws: spws
    )
    monkeypatch.setattr(pipeline, "use_median_delays", lambda *_: None)
    monkeypatch.setattr(
        pipeline,
        "prepare_cross_hand_calibration",
        lambda *_: (["antpos", "gceff", "tecim"], calibrators),
    )
    parameters = defaultdict(
        str,
        calibrate_cross_hands=True,
        full_spwmap=[0],
        bandpass_cal_name="bandpass",
        tecim_cal_name="tecim",
    )
    pipeline.run_casa_calibration(parameters, None)
    after = [(task, p) for task, p in calls if "bandpass" in p.get("gaintable", [])]
    assert [task for task, _ in after] == [
        "gaincal",
        "polcal",
        "polcal",
        *["applycal"] * 2,
    ]
    assert ["tecim" in p["gaintable"] for _, p in after] == [True] * 4 + [False]
    for _, p in after:
        assert len(p["gaintable"]) == len(p["spwmap"]) == len(p["interp"])
        flagged = [
            t
            for t, i in zip(p["gaintable"], p["interp"], strict=True)
            if i == ",linearflag"
        ]
        assert flagged == ["bandpass"]
