"""Calibration of the mapping baselines on their boresight dwells, on simulated visibilities."""

import numpy as np
import pytest

from astrohack.core import extract_holog

MAPPING, REFERENCES = 1, (0, 2)
POL = ["XX", "XY", "YX", "YY"]
# Six dwells of 10 s, with five rows of a map of 50 s between them
DWELL_TIME = (60.0 * np.arange(6)[:, None] + np.arange(0.5, 10.0)).ravel()
MAP_TIME = (60.0 * np.arange(5)[:, None] + np.arange(10.5, 60.0)).ravel()
AMPLITUDE = np.array([3.0, 0.1, 0.2, 2.0])


class _Table:
    """The rows that the query of the boresight dwells returns"""

    def __init__(self, **columns):
        self.columns = columns

    def getcol(self, name):
        return self.columns[name]

    def close(self):
        pass


def _simulate(times, response, hand_phase):
    """Rows of the baselines 0-1 and 1-2, whose phases drift by different amounts"""
    vis, ant1, ant2 = [], [], []
    for refant, drift in zip(REFERENCES, (-0.3, 0.5)):
        gain = AMPLITUDE * np.exp(1j * np.radians([0, 40, -70, hand_phase]))
        phase = np.radians(25.0 + drift * times)
        baseline = response[:, None] * np.exp(1j * phase)[:, None] * gain
        ant1.append(np.full(times.size, min(refant, MAPPING)))
        ant2.append(np.full(times.size, max(refant, MAPPING)))
        vis.append(np.conj(baseline) if refant < MAPPING else baseline)
    vis = np.concatenate(vis)[:, None, :] * np.ones((1, 2, 1))
    return vis, np.concatenate(ant1), np.concatenate(ant2), np.tile(times, 2)


@pytest.mark.parametrize("hand_phase", [0.0, 150.0, 180.0])
@pytest.mark.parametrize("one_state", [False, True])
def test_drift_is_removed(monkeypatch, one_state, hand_phase):
    """The phase between the hands must stay, whether each dwell has its own STATE_ID or not"""
    vis, ant1, ant2, times = _simulate(DWELL_TIME, np.ones(DWELL_TIME.size), hand_phase)
    state = np.zeros(times.size, dtype=int)
    if not one_state:
        state += np.floor(times / 60).astype(int)
    dwells = _Table(
        DATA=vis,
        ANTENNA1=ant1,
        ANTENNA2=ant2,
        TIME=times,
        WEIGHT=np.ones((times.size, len(POL))),
        FLAG_ROW=np.zeros(times.size, dtype=bool),
        FLAG=np.zeros(vis.shape, dtype=bool),
        STATE_ID=state,
    )
    monkeypatch.setattr(extract_holog.ctables, "taql", lambda query: dwells)

    response = np.exp(-(((MAP_TIME - 150) / 60) ** 2))
    vis, ant1, ant2, times = _simulate(MAP_TIME, response, hand_phase)
    calibrated = extract_holog._apply_boresight_calibration(
        None,
        "DATA",
        0,
        [1],
        [0],
        vis,
        ant1,
        ant2,
        times,
        (MAPPING,),
        (REFERENCES,),
        POL,
        ["A", "B", "C"],
    )

    # Mean amplitude of the parallel hands 2.5, phase of the first hand 0
    expected = AMPLITUDE / 2.5 * np.exp(1j * np.radians([0, 40, -70, hand_phase]))
    expected = np.tile(response, 2)[:, None] * expected
    conjugate = ant2 == MAPPING
    expected[conjugate] = np.conj(expected[conjugate])
    # The drift within a dwell lowers its mean by up to 3e-4
    np.testing.assert_allclose(
        calibrated, expected[:, None, :] * np.ones((1, 2, 1)), rtol=0, atol=5e-4
    )
