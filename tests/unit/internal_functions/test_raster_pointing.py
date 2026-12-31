from types import SimpleNamespace

import numpy as np

from astrohack.core import extract_holog, extract_pointing

ARCMIN = np.pi / 180 / 60
PHASE_CENTER = (1.4948845339, 0.8700817014)  # 3C147 [rad]
POSITION = (-1601614.0922, -5042001.6519, 3554652.5098)  # VLA pad W08 [m]
N_POINTS = 5
HOLD = 10.0  # time at each raster point [s]
INTEGRATION = 2.0  # [s]
START = 4907337600.0  # [s]


class _Table:
    """The columns of a measurement set table."""

    def __init__(self, **columns):
        self.columns = columns

    def getcol(self, name):
        return self.columns[name]

    def close(self):
        pass


class _OutputFile:
    """Keeps the dataset that would be written to disk."""

    def add_node(self, xds, _):
        self.xds = xds


def _use_tables(monkeypatch, module, tables):
    monkeypatch.setattr(
        module,
        "ctables",
        SimpleNamespace(
            table=lambda name, **_: tables[name.replace("::", "/").split("/")[-1]],
            taql=lambda _: tables["query"],
        ),
    )


def _extract_pointing(monkeypatch, time, offset, scan=None, **columns):
    offset = np.asarray(offset, dtype=float)[:, None, :]
    query = _Table(
        **{
            "DIRECTION": offset,
            "TARGET": np.zeros_like(offset),
            "ENCODER": np.zeros((len(time), 2)),
            "POINTING_OFFSET": offset,
            "TIME": time,
            "INTERVAL": np.full(len(time), HOLD),
            **columns,
        }
    )
    _use_tables(monkeypatch, extract_pointing, {"POINTING": _Table(), "query": query})
    output = _OutputFile()
    extract_pointing.extract_pointing_chunk(
        {
            "dic_data": {
                "id": 0,
                "name": "ea05",
                "position": list(POSITION),
                "station": "W08",
            },
            "ms_name": "raster.ms",
            "scan_time_dict": {0: {1: time[[0, -1]] if scan is None else scan}},
            "this_ant": "ant_ea05",
            "phase_centers": np.array([PHASE_CENTER]),
            "integration_time": INTEGRATION,
        },
        output,
    )
    return output.xds


def test_offsets_without_source_position_give_a_square_raster(monkeypatch):
    """The corners of a square raster of 3C147 with 37 x 37 points, as the VLA recorded them on 2014 May 20."""
    time = [4907337635.5, 4907338001.5, 4907352719.5, 4907353085.5]
    offset = [
        [0.013663401145881686, 0.013980169934181639],
        [-0.013663192338605433, 0.013973423227258523],
        [0.013658665101098722, -0.013584323394978167],
        [-0.013658644845249703, -0.01358713011002455],
    ]
    xds = _extract_pointing(monkeypatch, np.array(time), offset)
    np.testing.assert_allclose(
        xds["DIRECTIONAL_COSINES"] / ARCMIN,
        46.952 * np.array([[-1, -1], [1, -1], [-1, 1], [1, 1]]),
        rtol=0,
        atol=0.01,
    )
    np.testing.assert_array_equal(xds["POINTING_OFFSET"], offset)
    np.testing.assert_array_equal(xds["ENCODER"], xds["DIRECTION"])
    np.testing.assert_array_equal(xds["INTERVAL"], HOLD)


def test_encoders_show_which_antennas_move(monkeypatch):
    """The offsets of the raster can be in the table of a tracking antenna, and DIRECTION can have an error."""
    x, y = np.meshgrid(*[np.linspace(-59, 59, 9) * ARCMIN] * 2)
    offset = np.stack([x.ravel(), y.ravel()], axis=1)
    time = START + HOLD * np.arange(len(offset))
    expected = _extract_pointing(monkeypatch, time, offset)
    for encoder, raster in (
        (expected["DIRECTION"].values, offset),
        (expected["TARGET"].values, 0 * offset),
    ):
        xds = _extract_pointing(
            monkeypatch,
            time,
            offset,
            DIRECTION=(offset + [5 * ARCMIN, 0])[:, None, :],
            ENCODER=encoder + 10 * ARCMIN,
        )
        np.testing.assert_array_equal(xds["POINTING_OFFSET"], raster)
        np.testing.assert_allclose(
            xds["DIRECTIONAL_COSINES"],
            expected["DIRECTIONAL_COSINES"] if raster.any() else raster,
            rtol=0,
            atol=1e-12,
        )


def test_samples_off_the_raster_are_dropped(monkeypatch):
    """An antenna can stop during a scan. The encoders show it, after the pointing model is removed."""
    x, y = np.meshgrid(*[np.linspace(-59, 59, 15) * ARCMIN] * 2)
    offset = np.stack([x.ravel(), y.ravel()], axis=1)
    time = START + HOLD * np.arange(len(offset))
    encoder = _extract_pointing(monkeypatch, time, offset)["DIRECTION"].values
    encoder += np.stack([10 + 3 * np.linspace(-1, 1, len(time)) ** 2] * 2, 1) * ARCMIN
    stopped = np.zeros(len(time), dtype=bool)
    stopped[64:73] = True
    encoder[stopped, 0] = encoder[60, 0]
    xds = _extract_pointing(monkeypatch, time, offset, ENCODER=encoder)
    used = {0: np.ones(len(time), dtype=bool)}
    extract_holog._drop_off_raster_time_samples(
        used, (0,), ["ant_ea05"], time, {"ant_ea05": xds}, "EVLA", np.array([3e9])
    )
    np.testing.assert_array_equal(used[0], ~stopped)


def test_online_pointing_data_without_source_position_in_the_raster(monkeypatch):
    """DIRECTION has the measured offsets in the raster, and the direction of the antenna in the other scans."""
    time = START + 0.1 * np.arange(12)
    commanded = np.stack([np.full(12, 30), np.linspace(-90, 90, 12)], axis=1) * ARCMIN
    measured = commanded + [0, -0.3 * ARCMIN]
    expected = _extract_pointing(monkeypatch, time, measured)
    direction, target = measured.copy(), np.zeros((12, 2))
    direction[:3] = target[:3] = [1.0, 0.8]
    xds = _extract_pointing(
        monkeypatch,
        time,
        commanded,
        scan=time[[3, -1]],
        DIRECTION=direction[:, None],
        TARGET=target[:, None],
        ENCODER=expected["DIRECTION"].values,
        INTERVAL=np.zeros(12),
    )
    np.testing.assert_allclose(
        xds["DIRECTIONAL_COSINES"][3:],
        expected["DIRECTIONAL_COSINES"][3:],
        rtol=0,
        atol=1e-15,
    )
    np.testing.assert_array_equal(xds["DIRECTIONAL_COSINES"][:3], 0)
    np.testing.assert_array_equal(xds["POINTING_OFFSET"], commanded)
    assert "INTERVAL" not in xds


def test_online_pointing_data_are_not_changed(monkeypatch):
    """Pointing data that have the source position are used as they are."""
    time = START + 0.1 * np.arange(4)
    target = np.tile([1.0, 0.8], (4, 1))
    direction = target + 1e-3 * np.arange(8).reshape(4, 2)
    xds = _extract_pointing(
        monkeypatch,
        time,
        direction - target,
        DIRECTION=direction[:, None, :],
        TARGET=target[:, None, :],
        ENCODER=direction,
    )
    np.testing.assert_array_equal(xds["DIRECTION"], direction)
    np.testing.assert_array_equal(xds["TARGET"], target)
    assert "INTERVAL" not in xds


def test_visibilities_have_the_position_of_their_raster_point(monkeypatch):
    """Each integration gets the offset of its raster point, and those of the first settling_time are dropped."""
    settling_time = 3
    offset = 2.6 * ARCMIN * np.stack([np.arange(N_POINTS)] * 2, axis=1)
    pnt_xds = _extract_pointing(
        monkeypatch, START + HOLD * (np.arange(N_POINTS) + 0.5), offset
    )

    n_per_point = int(HOLD / INTEGRATION)
    n_time, n_chan, n_pol = N_POINTS * n_per_point, 9, 4
    time = START + INTEGRATION * (np.arange(n_time) + 0.5)
    shape = (n_time, n_chan, n_pol)
    query = _Table(
        DATA=np.broadcast_to((time - START + 0j)[:, None, None], shape),
        WEIGHT=np.ones((n_time, n_pol)),
        ANTENNA1=np.zeros(n_time, dtype=int),
        ANTENNA2=np.ones(n_time, dtype=int),
        TIME=time,
        FLAG=np.zeros(shape, dtype=bool),
        FLAG_ROW=np.zeros(n_time, dtype=bool),
        SCAN_NUMBER=np.ones(n_time, dtype=int),
        FIELD_ID=np.zeros(n_time, dtype=int),
    )
    tables = {
        "query": query,
        "raster.ms": _Table(),
        "FIELD": _Table(NAME=np.array(["3C147"]), PHASE_DIR=np.array([[PHASE_CENTER]])),
        "OBSERVATION": _Table(
            TIME_RANGE=np.array([[START, START + 60]]), TELESCOPE_NAME=["EVLA"]
        ),
        "ANTENNA": _Table(POSITION=np.array([POSITION] * 2)),
    }
    _use_tables(monkeypatch, extract_holog, tables)
    output = _OutputFile()
    extract_holog.process_extract_holog_chunk(
        {
            "ms_name": "raster.ms",
            "data_column": "DATA",
            "time_smoothing_interval": None,
            "pointing_interpolation_method": "linear",
            "on_axis_normalization": False,
            "settling_time": settling_time,
            "boresight_calibration": False,
            "holog_name": "test.holog.zarr",
            "pnt_mds": {"ant_ea05": pnt_xds},
            "this_ddi": "ddi_0",
            "this_map": "map_0",
            "dic_data": {
                "scans": [1],
                "ant_names": ["ea05", "ea04"],
                "ant_stations": ["W08", "E24"],
                "map_ant_tuple": (0,),
                "map_ant_name_tuple": ("ea05",),
                "ref_ant_per_map_ant_tuple": ((1,),),
                "sel_state_ids": [],
                "boresight_state_ids": [],
                "chan_setup": {
                    "chan_freq": 3.0e9 + 2.0e6 * np.arange(n_chan),
                    "chan_width": np.full(n_chan, 2.0e6),
                },
                "pol_setup": {"pol": ["RR", "RL", "LR", "LL"]},
            },
        },
        output,
    )
    xds = output.xds
    # The visibilities hold their own time
    since_start = xds.VIS.values[:, 0, 0].real
    point = (since_start // HOLD).astype(int)
    np.testing.assert_array_equal(np.bincount(point), [3] * N_POINTS)
    assert np.all(since_start % HOLD >= settling_time + INTEGRATION / 2)
    np.testing.assert_allclose(
        xds.DIRECTIONAL_COSINES,
        pnt_xds.DIRECTIONAL_COSINES.values[point],
        rtol=0,
        atol=1e-15,
    )
