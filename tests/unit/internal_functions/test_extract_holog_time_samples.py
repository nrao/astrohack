from types import SimpleNamespace

import astropy.units as u
import numpy as np
import pytest
import xarray as xr
from astropy.coordinates import EarthLocation
from astropy.time import Time
from astropy.utils import iers

from astrohack.core import extract_holog
from astrohack.core.beamcut import _extract_cuts_from_visibilities
from astrohack.core.extract_holog import _drop_moving_time_samples

START = 5.0e9
N_INTEGRATIONS = 13
RATE = 1.0e-5  # [rad/s], far below lambda/D per integration
SOURCE = (1.5, 0.87)  # right ascension and declination [rad]
POSITION = (-1.6e6, -5.04e6, 3.55e6)  # of the antennas [m]


class _Table:
    """The columns of a measurement set table."""

    def __init__(self, **columns):
        self.columns = columns

    def getcol(self, name):
        return self.columns[name]

    def close(self):
        pass


class _HologFile:
    """Keeps the dataset that extract_holog would write to the holog file."""

    def add_node(self, xds, _):
        self.xds = xds


def _extract_three_scans(monkeypatch, time_smoothing_interval=None):
    """Extract three scans of 13 integrations of 1 s, whose visibilities and pointing hold their own TIME.

    The visibilities are TIME - START and the directional cosines RATE * (TIME - START). Between the scans the antenna
    slews to (0, 0) and back. The pointing is sampled at the edges of the integrations, where the rounding of TIME
    must not decide which integration a pointing sample belongs to.
    """
    first_times = START + np.array([0.5, 20.7, 40.9])
    times = (first_times[:, None] + np.arange(N_INTEGRATIONS)).ravel()
    n_row, n_chan, n_pol = times.size, 9, 4
    tables = {
        "main": _Table(
            DATA=np.broadcast_to(
                (times - START + 0j)[:, None, None], (n_row, n_chan, n_pol)
            ),
            WEIGHT=np.ones((n_row, n_pol)),
            ANTENNA1=np.zeros(n_row, dtype=int),
            ANTENNA2=np.ones(n_row, dtype=int),
            TIME=times,
            FLAG=np.zeros((n_row, n_chan, n_pol), dtype=bool),
            FLAG_ROW=np.zeros(n_row, dtype=bool),
            SCAN_NUMBER=np.repeat([1, 2, 3], N_INTEGRATIONS),
            FIELD_ID=np.zeros(n_row, dtype=int),
        ),
        "FIELD": _Table(NAME=np.array(["source"]), PHASE_DIR=np.array([[SOURCE]])),
        "OBSERVATION": _Table(
            TIME_RANGE=np.array([[START, START + 60]]), TELESCOPE_NAME=["EVLA"]
        ),
        "ANTENNA": _Table(POSITION=np.array([POSITION] * 2)),
    }
    monkeypatch.setattr(
        extract_holog,
        "ctables",
        SimpleNamespace(
            table=lambda name, **_: tables[name.replace("::", "/").split("/")[-1]],
            taql=lambda _: tables["main"],
        ),
    )

    pnt_time = START - 5 + 0.1 * np.arange(650)
    scan_starts = first_times - 0.5
    scan_ends = scan_starts + N_INTEGRATIONS
    knots = np.stack([scan_starts - 1, scan_starts, scan_ends, scan_ends + 1], axis=1)
    on_scan = np.array([0, 1, 1, 0])
    position = np.interp(
        pnt_time, knots.ravel(), (RATE * (knots - START) * on_scan).ravel()
    )
    pnt_xds = xr.Dataset(
        {
            key: (("time", "az_el"), np.stack([position, position], axis=1))
            for key in (
                "DIRECTION",
                "DIRECTIONAL_COSINES",
                "ENCODER",
                "POINTING_OFFSET",
                "TARGET",
            )
        },
        coords={"time": pnt_time},
        attrs={"antenna_info": {"name": "ea01", "station": "N01"}},
    )

    holog_file = _HologFile()
    extract_holog.process_extract_holog_chunk(
        {
            "ms_name": "main",
            "data_column": "DATA",
            "time_smoothing_interval": time_smoothing_interval,
            "pointing_interpolation_method": "linear",
            "on_axis_normalization": False,
            "settling_time": 3.0,
            "boresight_calibration": False,
            "holog_name": "test.holog.zarr",
            "pnt_mds": {"ant_ea01": pnt_xds},
            "this_ddi": "ddi_0",
            "this_map": "map_0",
            "dic_data": {
                "scans": [1, 2, 3],
                "ant_names": ["ea01", "ea02"],
                "ant_stations": ["N01", "N02"],
                "map_ant_tuple": (0,),
                "map_ant_name_tuple": ("ea01",),
                "ref_ant_per_map_ant_tuple": ((1,),),
                "sel_state_ids": [],
                "boresight_state_ids": [],
                "chan_setup": {
                    "chan_freq": 14.0e9 + 2.0e6 * np.arange(n_chan),
                    "chan_width": np.full(n_chan, 2.0e6),
                },
                "pol_setup": {"pol": ["RR", "RL", "LR", "LL"]},
            },
        },
        holog_file,
    )
    return holog_file.xds


@pytest.mark.parametrize("n_per_sample", [None, 2, 4])
def test_visibilities_and_pointing_have_the_time_of_their_sample(
    monkeypatch, n_per_sample
):
    """A time sample holds the integrations of one scan, its time and its pointing are their means, and its motion is
    the change of the pointing in its integrations of 1 s"""
    xds = _extract_three_scans(monkeypatch, n_per_sample)
    time = xds.time.values - START
    np.testing.assert_allclose(xds.VIS[:, 0, 0], time, rtol=0, atol=1e-5)
    np.testing.assert_allclose(
        xds.DIRECTIONAL_COSINES[:, 0] / RATE, time, rtol=0, atol=1e-5
    )
    assert time.size == 3 * np.ceil(N_INTEGRATIONS / (n_per_sample or 1))
    assert np.all(xds.WEIGHT.sum("time") == 3 * N_INTEGRATIONS)
    np.testing.assert_allclose(
        xds.BEAM_MOTION[:, 0] / RATE, xds.WEIGHT[:, 0, 0], rtol=0, atol=1e-5
    )


def test_parallactic_angles_are_those_of_the_source(monkeypatch):
    """The first, middle and last parallactic angle agree with the hour angle of the source."""
    monkeypatch.setattr(iers.conf, "auto_download", False)
    xds = _extract_three_scans(monkeypatch)
    site = EarthLocation.from_geocentric(*POSITION, unit=u.m)
    times = Time(xds.time.values[[0, xds.sizes["time"] // 2, -1]] / 86400, format="mjd")
    hour_angle = times.sidereal_time("mean", site.lon).rad - SOURCE[0]
    expected = np.arctan2(
        np.sin(hour_angle),
        np.tan(site.lat.rad) * np.cos(SOURCE[1])
        - np.sin(SOURCE[1]) * np.cos(hour_angle),
    )
    difference = np.exp(1j * (xds.attrs["parallactic_samples"] - expected))
    # The precession since J2000 changes the angles by less than a degree
    np.testing.assert_allclose(np.angle(difference), 0, atol=0.02)


def test_central_azimuth_and_elevation():
    """The centre of a map is the sample closest to the source."""
    lm = np.full((9, 2), 0.02)
    lm[4] = [1e-5, 1e-4]
    lm[5] = [1e-2, -1e-4]
    encoder = np.stack([np.linspace(1.0, 1.4, 9), np.linspace(0.6, 0.8, 9)], axis=1)
    pnt_xds = xr.Dataset(
        {
            "ENCODER": (("time", "az_el"), encoder),
            "DIRECTIONAL_COSINES": (("time", "lm"), lm),
        }
    )
    info = extract_holog._get_az_el_characteristics(pnt_xds, np.full(9, True))
    np.testing.assert_array_equal(info["center"], encoder[4])


def test_beamcut_keeps_all_time_samples_of_a_scan(monkeypatch):
    """The last time sample of a scan lies at the end of its time range."""
    xds = _extract_three_scans(monkeypatch)
    cuts, n_cut = _extract_cuts_from_visibilities(
        xds, xr.DataTree(), 0, "ant_ea01", "ddi_0"
    )
    assert n_cut == 3
    for cut in cuts.values():
        assert cut.sizes["time"] == N_INTEGRATIONS


def test_drop_moving_time_samples():
    """Time samples whose pointing moves by more than lambda/D are dropped: a jump in the pointing and a slew."""
    pnt_time = np.round(np.arange(0.0, 10.0, 0.05), 2)
    l_axis = (
        1.0e-4 * pnt_time
    )  # a slow scan, 1e-5 rad per time sample against lambda/D = 2.5e-4 rad
    l_axis[pnt_time >= 6.0] = 0.0  # the slew back to the source
    m_axis = np.zeros_like(l_axis)
    m_axis[pnt_time == 3.0] = 1.0e-3  # one pointing sample off the scan
    pnt_mds = {
        "ant_DA41": xr.Dataset(
            {
                "DIRECTIONAL_COSINES": (
                    ("time", "lm"),
                    np.stack([l_axis, m_axis], axis=1),
                )
            },
            coords={"time": pnt_time},
        )
    }
    time_vis = np.round(np.arange(0.05, 9.0, 0.1), 2)
    used_samples_dict = {0: np.full(time_vis.size, True)}
    _drop_moving_time_samples(
        used_samples_dict,
        (0,),
        ["ant_DA41"],
        time_vis,
        0.1,
        pnt_mds,
        "ALMA",
        np.array([100.0e9]),
    )
    np.testing.assert_allclose(time_vis[~used_samples_dict[0]], [2.95, 3.05, 5.95])
