import numpy as np
import xarray as xr
from scipy.special import j1

from astrohack.core.holog import process_holog_chunk
from astrohack.utils.constants import clight


class _ImageFile:
    """Keeps the dataset that holog would write to the image file."""

    def add_node(self, xds, _):
        self.xds = xds


def test_phase_fit_of_a_cropped_aperture():
    """The phase fit recovers and removes a pointing offset when holog crops the aperture image."""
    diameter, frequency, n_cells = 25.0, 14.0e9, 31
    lambda_over_d = clight / frequency / diameter
    # Cells of lambda/2D give an aperture image of twice the diameter, which holog crops to 1.5 times the diameter
    cell_size = 0.5 * lambda_over_d
    axis = cell_size * (np.arange(n_cells) - n_cells // 2)
    l_axis, m_axis = (grid.ravel() for grid in np.meshgrid(axis, axis, indexing="ij"))

    # Beam of a uniformly illuminated dish, centred on an offset position; the cross hands get a tenth of it
    l_offset, m_offset = 0.14 * lambda_over_d, -0.084 * lambda_over_d
    radius = np.pi * np.hypot(l_axis - l_offset, m_axis - m_offset) / lambda_over_d
    visibilities = (2 * j1(radius) / radius)[:, None, None] * np.array(
        [1.0, 0.1, 0.1, 1.0 + 0j]
    )
    map_xds = xr.Dataset(
        {
            "VIS": (("time", "chan", "pol"), visibilities),
            "WEIGHT": (("time", "chan", "pol"), np.ones(visibilities.shape)),
            "DIRECTIONAL_COSINES": (("time", "lm"), np.stack([l_axis, m_axis], axis=1)),
        },
        coords={
            "time": np.arange(l_axis.size, dtype=float),
            "chan": [frequency],
            "pol": ["RR", "RL", "LR", "LL"],
        },
        attrs={
            "parallactic_samples": [0.0, 0.0, 0.0],
            "summary": {
                "general": {"telescope name": "EVLA", "antenna name": "ea01"},
                "beam": {"grid size": [n_cells, n_cells], "cell size": cell_size},
                "spectral": {"channel width": 1.0e6, "number of channels": 1},
            },
        },
    )

    image_file = _ImageFile()
    process_holog_chunk(
        {
            "this_ant": "ant_ea01",
            "this_ddi": "ddi_0",
            "xdt_data": xr.DataTree.from_dict({"map_0": map_xds}),
            "to_stokes": True,
            "grid_size": None,
            "cell_size": None,
            "chan_average": True,
            "chan_tolerance_factor": 0.005,
            "grid_interpolation_mode": "gaussian",
            "scan_average": True,
            "transform": "fft",
            "padding_factor": 10,
            "zernike_n_order": 4,
            "phase_fit_engine": "perturbations",
            "phase_fit_control": [True, False, False, False, False],
            "phase_fit_sigma_clip": None,
        },
        image_file,
    )
    image = image_file.xds.squeeze(["time", "chan"])
    assert image.sizes["u_prime"] < image.sizes["u"]

    # The u axis is +y and the v axis is -x: a beam centred on (l, m) gives the pointing offsets (-m, l)
    fit = image.attrs["phase_fitting"]["map_0"][frequency]["I"]
    np.testing.assert_allclose(
        [fit["x_point_offset"]["value"], fit["y_point_offset"]["value"]],
        np.degrees([-m_offset, l_offset]),
        rtol=0,
        atol=1e-5,
    )
    on_dish = np.hypot(image.u_prime, image.v_prime) < diameter / 2
    corrected_phase = image.CORRECTED_PHASE.sel(pol="I").where(on_dish)
    assert np.degrees(np.sqrt((corrected_phase**2).mean())) < 1.0

    # Only Stokes I is fitted, the phase of the other Stokes parameters stays that of the aperture
    aperture_q = image.APERTURE.sel(
        pol="Q", u=image.u_prime.values, v=image.v_prime.values
    )
    np.testing.assert_array_equal(
        image.CORRECTED_PHASE.sel(pol="Q").values, np.angle(aperture_q.values)
    )
