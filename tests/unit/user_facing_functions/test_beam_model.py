import numpy as np
import pytest
import xarray as xr
import zarr

from astrohack import __version__
from astrohack.beam_model import beam_model
from astrohack.utils.constants import clight
from astrohack.utils.zernike_beam import (
    n_zernike_terms,
    parallel_hand_centres,
    zernike_beam_terms,
)

pytest.importorskip("xradio.antenna_response_model")

DIAMETER = 25.0
FREQUENCIES = {"ddi_0": 2.05e9, "ddi_1": 3.05e9}
OFFSETS = {"ant_ea01": [2.0e-4, -1.0e-4], "ant_ea02": [-1.5e-4, 3.0e-4]}
POL = ["RR", "RL", "LR", "LL"]
ORDER = 6


def _true_beam():
    """Coefficients [4, term] with the identity on the axis, whose parallel hands have their mean centre at zero"""
    rng = np.random.default_rng(1)
    beam = np.zeros((4, n_zernike_terms(ORDER)), dtype=complex)
    beam[[0, 3], 0] = 1 / np.pi
    beam[0, 1:3] = [0.004j, 0.009j]
    beam[3, 1:3] = [-0.004j, -0.009j]
    beam[[0, 3], 4] = -0.06
    beam[[0, 3], 12] = 0.02
    beam[1:3, 3:] = 0.002 * (
        rng.normal(size=(2, beam.shape[1] - 3))
        + 1j * rng.normal(size=(2, beam.shape[1] - 3))
    )
    return beam


def _write_holog(path, beam, noise, reach, half_raster=()):
    """Raster of samples of the beam, multiplied from the left with an on-axis Jones matrix of each antenna"""
    rng = np.random.default_rng(2)
    axis = np.linspace(-reach, reach, 33)
    lm = np.stack([a.ravel() for a in np.meshgrid(axis, axis)], axis=1)
    on_axis = np.array([[1.3 * np.exp(0.4j), 0.05], [0.03j, 0.8 * np.exp(-1.1j)]])
    nodes = {}
    raster = lm
    for ant, offset in OFFSETS.items():
        lm = raster[raster[:, 1] > -reach / 10] if ant in half_raster else raster
        for ddi, frequency in FREQUENCIES.items():
            chan = frequency + 2.0e6 * np.arange(4)
            vis = np.empty((lm.shape[0], chan.size, 4), dtype=complex)
            for i_chan, freq in enumerate(chan):
                directions = (lm - offset) * freq * DIAMETER / clight
                jones = zernike_beam_terms(beam.shape[1], *directions.T) @ beam.T
                vis[:, i_chan] = (on_axis @ jones.reshape(-1, 2, 2)).reshape(-1, 4)
            vis += noise * (
                rng.normal(size=vis.shape) + 1j * rng.normal(size=vis.shape)
            )
            general = {
                "telescope name": "EVLA",
                "antenna name": ant.removeprefix("ant_"),
                "start time": 57287.0,
                "source": "3C147",
            }
            nodes[f"/{ant}/{ddi}/map_0"] = xr.Dataset(
                {
                    "VIS": (("time", "chan", "pol"), vis),
                    "WEIGHT": (("time", "chan", "pol"), np.ones(vis.shape)),
                    "DIRECTIONAL_COSINES": (("time", "lm"), lm),
                },
                coords={"time": np.arange(len(lm)), "chan": chan, "pol": POL},
                attrs={"summary": {"general": general}},
            )
    holog_xdt = xr.DataTree.from_dict(nodes)
    holog_xdt.attrs["origin_info"] = {
        "origin": "astrohack",
        "version": __version__,
        "creator_function": "extract_holog",
    }
    holog_xdt.to_zarr(path, zarr_format=3)


def _beam_error(model_xds, beam, i_freq):
    """Largest difference of the Jones matrices within the reach of the data"""
    axis = np.linspace(-3, 3, 25)
    directions = [a.ravel() for a in np.meshgrid(axis, axis)]
    fitted = model_xds.ZERNIKE_POLYNOMIAL_COEFFICIENTS.values[i_freq]
    difference = (
        zernike_beam_terms(fitted.shape[1], *directions) @ fitted.T
        - zernike_beam_terms(beam.shape[1], *directions) @ beam.T
    )
    return np.abs(difference).max()


def test_beam_model_returns_the_input_beam(tmp_path):
    beam = _true_beam()
    holog, arm = str(tmp_path / "sim.holog.zarr"), str(tmp_path / "sim.arm.zarr")
    _write_holog(holog, beam, noise=1.0e-3, reach=0.022)

    arm_xdt = beam_model(holog, max_radial_order=ORDER, band="S", label="2015")

    assert arm_xdt.attrs["default_node"] == "evla_s_holography_2015_mean"
    assert set(arm_xdt.children) == {
        f"evla_s_holography_2015_{name}" for name in ("mean", "ea01", "ea02")
    }
    assert (tmp_path / "sim.arm.zarr").is_dir()
    for name in ("mean", "ea01"):
        model_xds = arm_xdt[f"evla_s_holography_2015_{name}"].dataset
        assert list(model_xds.polarization.values) == POL
        np.testing.assert_allclose(
            model_xds.frequency, [f + 3.0e6 for f in FREQUENCIES.values()]
        )
        for i_freq in range(2):
            assert _beam_error(model_xds, beam, i_freq) < 2.0e-3
    provenance = arm_xdt["evla_s_holography_2015_mean"].attrs["provenance"]
    centres = provenance["holographies"][0]["pointing_offset_arcmin"]
    for ant, offset in OFFSETS.items():
        found = np.radians(np.array(centres[ant.removeprefix("ant_")]) / 60)
        np.testing.assert_allclose(found, offset, atol=1.0e-5)

    with pytest.raises(ValueError, match="already has"):
        beam_model(
            holog, arm, max_radial_order=ORDER, band="S", label="2015", append=True
        )
    both = beam_model(
        holog,
        arm,
        max_radial_order=ORDER,
        band="S",
        label="new",
        antenna_models=False,
        append=True,
    )
    assert len(both.children) == 4
    assert both.attrs["default_node"] == "evla_s_holography_2015_mean"


def test_high_order_beam_is_centred(tmp_path):
    """Coma of radial order 7 in both parallel hands moves their maxima"""
    beam = np.pad(_true_beam(), ((0, 0), (0, n_zernike_terms(8) - n_zernike_terms(6))))
    beam[[0, 3], 32] = 0.01j
    holog = str(tmp_path / "coma.holog.zarr")
    _write_holog(holog, beam, noise=1.0e-4, reach=0.022)

    arm_xdt = beam_model(holog, ddi=1, max_radial_order=8, label="coma")

    for name in ("ea01", "ea02"):
        model_xds = arm_xdt[f"evla_holography_coma_{name}"].dataset
        coefficients = model_xds.ZERNIKE_POLYNOMIAL_COEFFICIENTS.values[0]
        centres = parallel_hand_centres(coefficients.reshape(2, 2, -1))
        np.testing.assert_allclose(centres.mean(axis=0), 0.0, atol=1.0e-3)


def test_small_map_gets_a_lower_order(tmp_path):
    holog = str(tmp_path / "small.holog.zarr")
    _write_holog(holog, _true_beam(), noise=1.0e-3, reach=0.012)
    arm_xdt = beam_model(holog, max_radial_order=10, antenna_models=False)
    orders = next(iter(arm_xdt.children.values())).attrs["provenance"]["radial_order"]
    assert orders[0] < orders[1] <= 10


def test_frequency_rows(tmp_path):
    """Rows of 4 MHz in DDIs of four channels of 2 MHz, with the first channel flagged"""
    holog = str(tmp_path / "rows.holog.zarr")
    beam = _true_beam()
    _write_holog(holog, beam, noise=1.0e-3, reach=0.022)
    for ant in OFFSETS:
        for ddi in FREQUENCIES:
            group = zarr.open_group(f"{holog}/{ant}/{ddi}/map_0", mode="r+")
            group["WEIGHT"][:, 0] = 0.0

    arm_xdt = beam_model(
        holog, max_radial_order=ORDER, chan_group=1, row_width=4.0e6, label="rows"
    )

    model_xds = arm_xdt["evla_holography_rows_mean"].dataset
    expected = [f + step for f in FREQUENCIES.values() for step in (2.0e6, 5.0e6)]
    np.testing.assert_allclose(model_xds.frequency, expected)
    for i_freq in range(4):
        assert _beam_error(model_xds, beam, i_freq) < 3.0e-3


def test_noisy_antenna_is_left_out(tmp_path, monkeypatch):
    """Interference in one DDI of one of three antennas"""
    monkeypatch.setitem(OFFSETS, "ant_ea03", [1.0e-4, 1.0e-4])
    holog = str(tmp_path / "noisy.holog.zarr")
    beam = _true_beam()
    _write_holog(holog, beam, noise=1.0e-3, reach=0.022)
    vis = zarr.open_group(f"{holog}/ant_ea03/ddi_1/map_0", mode="r+")["VIS"]
    rng = np.random.default_rng(3)
    vis[:] = vis[:] + rng.normal(scale=0.05, size=vis.shape)

    arm_xdt = beam_model(holog, max_radial_order=ORDER, label="noisy")

    model_xds = arm_xdt["evla_holography_noisy_mean"].dataset
    assert model_xds.attrs["provenance"]["antennas_of_each_frequency"] == [
        ["ea01", "ea02", "ea03"],
        ["ea01", "ea02"],
    ]
    assert arm_xdt["evla_holography_noisy_ea03"].sizes["frequency"] == 1
    for i_freq in range(2):
        assert _beam_error(model_xds, beam, i_freq) < 2.0e-3


def test_noisy_frequency_is_left_out(tmp_path):
    """Interference in all antennas gives a row with large errors in the mean model as well"""
    holog = str(tmp_path / "interference.holog.zarr")
    _write_holog(holog, _true_beam(), noise=1.0e-3, reach=0.022)
    rng = np.random.default_rng(3)
    for ant in OFFSETS:
        vis = zarr.open(f"{holog}/{ant}/ddi_0/map_0/VIS")
        vis[:, :2] += 0.1 * rng.normal(size=(vis.shape[0], 2, 4))
    arm_xdt = beam_model(
        holog, max_radial_order=ORDER, chan_group=1, row_width=4e6, label="bad"
    )
    for name in ("mean", "ea01", "ea02"):
        np.testing.assert_allclose(
            arm_xdt[f"evla_holography_bad_{name}"].frequency,
            [2.055e9, 3.051e9, 3.055e9],
        )


def test_frequency_with_lost_samples_is_left_out(tmp_path):
    """Samples near the centre only give a low order, whose small errors do not show the missing terms"""
    holog = str(tmp_path / "lost.holog.zarr")
    _write_holog(holog, _true_beam(), noise=1.0e-3, reach=0.022)
    for ant in OFFSETS:
        group = zarr.open(f"{holog}/{ant}/ddi_1/map_0")
        lost = np.hypot(*group["DIRECTIONAL_COSINES"][:].T) > 0.006
        weight = group["WEIGHT"][:]
        weight[lost, :2] = 0
        group["WEIGHT"][:] = weight
    arm_xdt = beam_model(
        holog, max_radial_order=10, chan_group=1, row_width=4e6, label="lost"
    )
    for name in ("mean", "ea01", "ea02"):
        np.testing.assert_allclose(
            arm_xdt[f"evla_holography_lost_{name}"].frequency,
            [2.051e9, 2.055e9, 3.055e9],
        )


def test_mean_of_two_holographies(tmp_path, monkeypatch):
    """The second holography has other pointing offsets, a frequency and an antenna of its own, and one with half a raster"""
    beam, change = _true_beam(), np.zeros((4, n_zernike_terms(ORDER)))
    change[[0, 3], 12] = 4.0e-3
    names = [str(tmp_path / f"{name}.holog.zarr") for name in ("first", "second")]
    _write_holog(names[0], beam - change, noise=1.0e-3, reach=0.022)
    monkeypatch.setitem(FREQUENCIES, "ddi_1", 3.35e9)
    monkeypatch.setitem(OFFSETS, "ant_ea01", [-3.0e-4, 1.0e-4])
    monkeypatch.setitem(OFFSETS, "ant_ea03", [1.0e-4, 1.0e-4])
    _write_holog(
        names[1], beam + change, noise=1.0e-3, reach=0.022, half_raster=["ant_ea02"]
    )

    arm_xdt = beam_model(names, max_radial_order=ORDER, label="two")

    assert (tmp_path / "first.arm.zarr").is_dir()
    model_xds = arm_xdt["evla_holography_two_ea01"].dataset
    np.testing.assert_allclose(model_xds.frequency, [2.053e9, 3.053e9, 3.353e9])
    for i_freq, expected in enumerate((beam, beam - change, beam + change)):
        assert _beam_error(model_xds, expected, i_freq) < 2.0e-3
    mean_xds = arm_xdt["evla_holography_two_mean"].dataset
    provenance = mean_xds.attrs["provenance"]
    assert provenance["antennas_of_each_frequency"] == [
        ["ea01", "ea02", "ea03"],
        ["ea01", "ea02"],
        ["ea01", "ea03"],
    ]
    assert mean_xds.attrs["max_radius_1ghz"]["data"] > 0.04
    offsets = [h["pointing_offset_arcmin"]["ea01"] for h in provenance["holographies"]]
    np.testing.assert_allclose(
        np.radians(np.array(offsets) / 60),
        [[2.0e-4, -1.0e-4], [-3.0e-4, 1.0e-4]],
        atol=1.0e-5,
    )
