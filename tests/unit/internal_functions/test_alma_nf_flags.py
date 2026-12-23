"""Flags of an ALMA near-field ASDM, applied to the pointing and the total power data."""

import numpy as np
import pytest
import xarray as xr

from astrohack.core.extract_alma_nf_holog import _match_pnt_to_time, _match_tp_to_time

TIME = np.arange(12.0)
TIME_AXES = np.array([TIME - 0.25, TIME + 0.75]).T
EARLY, LATE = [2.0, 3.0], [8.0, 9.5]


@pytest.mark.parametrize("flags", [[EARLY, LATE], [LATE, EARLY], [EARLY], []])
def test_flags_apply_in_any_order(flags):
    """Test that each flag is applied, also when they are not in time order, and that a set without flags works"""
    flagged = np.zeros(TIME.size, dtype=bool)
    for start, stop in flags:
        flagged |= (TIME >= start) & (TIME <= stop)
    meta_dict = {"flagged_times": np.array(flags).reshape(-1, 2)}

    pointing = _match_pnt_to_time(
        {
            "nsamp": TIME.size,
            "time": TIME,
            "direction": np.stack([TIME, -TIME], axis=1),
            "offset": np.stack([TIME, TIME], axis=1),
            "l": TIME,
            "m": 2 * TIME,
        },
        TIME_AXES,
        meta_dict,
    )
    total_power = _match_tp_to_time(
        xr.Dataset(
            {
                "AMPLITUDE": ("time", TIME),
                "PHASE": ("time", TIME / 12),
                "REFERENCE": ("time", np.ones(TIME.size)),
            },
            coords={"time": TIME},
            attrs={"amplitude_cal": False, "phase_cal": False},
        ),
        TIME_AXES,
        meta_dict,
    )
    np.testing.assert_array_equal(pointing["weight"] == 0, flagged)
    np.testing.assert_array_equal(total_power["weight"] == 0, flagged)
    np.testing.assert_allclose(pointing["lm"][~flagged, 1], 2 * TIME[~flagged])
    np.testing.assert_allclose(total_power["amp"][~flagged], TIME[~flagged])
