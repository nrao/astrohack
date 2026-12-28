"""Samples, channels and antennas that holog must leave out."""

import numpy as np
import pytest
import xarray as xr

from astrohack.antenna.telescope import get_proper_telescope
from astrohack.core import holog
from astrohack.utils.constants import clight
from astrohack.utils.gridding import grid_beam

FREQ = np.array([14.0e9, 14.1e9, 14.2e9])
POL = ["RR", "RL", "LR", "LL"]
CELL = 0.5 * clight / FREQ[0] / 25.0
AXIS = CELL * (np.arange(21) - 10)
LM = np.stack(np.meshgrid(AXIS, AXIS, indexing="ij"), axis=-1).reshape(-1, 2)
SUMMARY = {
    "general": {"telescope name": "EVLA", "antenna name": "ea01"},
    "beam": {"grid size": [21, 21], "cell size": CELL},
    "spectral": {"channel width": 1.0e8, "number of channels": 3},
}


def _simulate(lm=LM):
    """One map of a Gaussian beam with three channels, the cross hands get a tenth of it"""
    beam = np.exp(-np.sum(lm**2, axis=1) / (2 * CELL) ** 2)
    vis = beam[:, None, None] * np.array([1.0, 0.1, 0.1j, 1.0]) * np.ones((3, 1))
    return xr.Dataset(
        {
            "VIS": (("time", "chan", "pol"), vis),
            "WEIGHT": (("time", "chan", "pol"), np.ones(vis.shape)),
            "DIRECTIONAL_COSINES": (("time", "lm"), lm),
        },
        coords={"time": np.arange(len(lm), dtype=float), "chan": FREQ, "pol": POL},
        attrs={"parallactic_samples": [0.0, 0.0, 0.0], "summary": SUMMARY},
    )


def _remove_weight(map_xds, *index):
    for name in ("VIS", "WEIGHT"):
        map_xds[name].values[index] = 0


@pytest.mark.parametrize("avg_chan", [True, False])
@pytest.mark.parametrize("mode", ["linear", "nearest", "cubic"])
def test_samples_without_weight(mode, avg_chan):
    """Test that a sample without weight is not gridded as a zero"""

    def _grid(map_xds):
        # The cells lie between the samples
        return grid_beam(
            ant_ddi_xdt=xr.DataTree.from_dict({"map_0": map_xds}),
            grid_size=np.array([20, 20]),
            sky_cell_size=np.array([-0.8 * CELL, 0.8 * CELL]),
            avg_chan=avg_chan,
            chan_tol_fac=0.005,
            telescope=get_proper_telescope("EVLA", "ea01"),
            grid_interpolation_mode=mode,
            observation_summary=xr.Dataset(attrs=SUMMARY).copy(deep=True).attrs,
            label="test",
        )[0]

    # Two samples away from the peak, one of them in the cross hand RL only
    everywhere, only_rl = 21 * 7 + 9, 21 * 12 + 12
    flagged = _simulate()
    _remove_weight(flagged, everywhere)
    _remove_weight(flagged, only_rl, slice(None), 1)
    beam = _grid(flagged)

    expected = _grid(_simulate(np.delete(LM, everywhere, axis=0)))
    expected_rl = _grid(_simulate(np.delete(LM, [everywhere, only_rl], axis=0)))
    np.testing.assert_allclose(beam[:, :, [0, 2, 3]], expected[:, :, [0, 2, 3]])
    np.testing.assert_allclose(beam[:, :, 1], expected_rl[:, :, 1])


class _ImageFile:
    """Keeps the dataset that holog would write to the image file"""

    def add_node(self, xds, _):
        self.xds = xds


def test_channel_without_weight():
    """Test that holog images the other channels when it does not average them"""
    map_xds = _simulate()
    _remove_weight(map_xds, slice(None), 0)
    image_file = _ImageFile()
    holog.process_holog_chunk(
        {
            "this_ant": "ant_ea01",
            "this_ddi": "ddi_0",
            "xdt_data": xr.DataTree.from_dict({"map_0": map_xds}),
            "to_stokes": True,
            "grid_size": None,
            "cell_size": None,
            "chan_average": False,
            "chan_tolerance_factor": 0.005,
            "grid_interpolation_mode": "gaussian",
            "scan_average": True,
            "transform": "fft",
            "padding_factor": 10,
            "zernike_n_order": 4,
            "phase_fit_engine": "none",
            "phase_fit_control": [True, False, False, False, False],
        },
        image_file,
    )
    np.testing.assert_array_equal(image_file.xds.chan, FREQ[1:])
    assert np.all(np.abs(image_file.xds.BEAM.sel(pol="I")).max(["l", "m"]) > 0.5)


@pytest.mark.parametrize(
    "lm, is_valid",
    [
        (LM[::-1] * [1, -1], True),
        (np.full(LM.shape, 2 * CELL), False),
        (LM * [1, 0], False),
    ],
    ids=["l + m = 0 at the start", "no motion", "motion in l only"],
)
def test_motion_of_the_antenna(lm, is_valid):
    """Test that a map is valid when the antenna moves in both directions, wherever it starts"""
    data = xr.DataTree.from_dict({"map_0": _simulate(lm)})
    assert holog.test_xdt_for_valid_data(data, "test") == is_valid
