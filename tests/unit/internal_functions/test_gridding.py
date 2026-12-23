import shutil

import numpy as np
import pytest
import toolviper

from astrohack import get_proper_telescope, open_holog
from astrohack.utils.algorithms import find_peak_beam_value
from astrohack.utils.constants import clight, sig_2_fwhm
from astrohack.utils.gridding import (
    _compute_beam_size,
    grid_1d_data,
    grid_beam,
    gridding_correction,
)
from astrohack.utils.verification_tools import (
    add_data_folder_to_names_in_class,
    are_dicts_close,
)


class TestGridAlgorithms:
    chan_tolerance_factor = 0.005
    vla = get_proper_telescope("vla")
    data_dir = "grid_data"

    hlg_name = "ea25_cal_small_before_reference.holog.zarr"

    ant_id = "ea25"
    ant_key = f"ant_{ant_id}"
    ddi_id = 0
    ddi_key = f"ddi_{ddi_id}"
    map_key = "map_0"

    beam_avg_shape = [1, 1, 4, 28, 28]
    beam_no_avg_shape = [1, 64, 4, 28, 28]

    fill_value = 2.0

    orig_x_axis = np.arange(0, 1000, 0.05)
    dest_x_under = np.arange(0, 1000, 0.1)
    dest_x_over = np.arange(0, 1000, 0.025)

    orig_y_data = [np.full([orig_x_axis.shape[0], 1], fill_value)]

    def resample_nan_count(self, method, fallback, exp_n_nan):
        local_orig_x_axis = np.arange(0, 1000, 0.05)
        local_orig_x_axis[5000:] += 0.34
        resamp_under = grid_1d_data(
            self.dest_x_under,
            local_orig_x_axis,
            self.orig_y_data,
            method,
            "test origin",
            "test under",
            gaussian_fallback=fallback,
            return_weights=False,
            second_dim_len=1,
        )

        n_nan = np.sum(np.isnan(resamp_under))
        assert n_nan == exp_n_nan, (
            "Number of NaNs is not what is expected when introducing an irregularity in the origin axis"
        )

    def resample_weight_test(self, method, is_over, ref_weights):
        if is_over:
            dest_x_axis = self.dest_x_over
            dest_label = f"test over {method}"
            mode = "over"

        else:
            dest_x_axis = self.dest_x_under
            dest_label = f"test under {method}"
            mode = "under"

        resamp_y, weights = grid_1d_data(
            dest_x_axis,
            self.orig_x_axis,
            self.orig_y_data,
            method,
            f"test origin {method}",
            dest_label,
            gaussian_fallback=False,
            return_weights=True,
            second_dim_len=1,
        )

        assert np.allclose(resamp_y, self.fill_value), (
            f"{method.capitalize()} {mode} resampled data does not have the expected values"
        )

        assert np.allclose(np.unique(weights), ref_weights), (
            f"{method.capitalize()} {mode} weights are different from what is expected"
        )

    def beam_grid_assertions(
        self,
        expected_shape,
        ref_center_values,
        ref_freq_axis,
        mode,
        grid_beam_tuple_return,
    ):
        (
            beam_grid,
            time_centroid,
            output_freq_axis,
            pol_axis,
            l_axis,
            m_axis,
            grid_corr,
            obs_sum,
            _,
        ) = grid_beam_tuple_return

        n_chan = expected_shape[1]
        i_chan = n_chan // 2
        i_x_cen = expected_shape[3] // 2
        i_y_cen = expected_shape[4] // 2

        assert np.all(np.isclose(expected_shape, beam_grid.shape)), (
            f"{mode.capitalize()} beam grid does not have the expected shape"
        )

        for i_pol, pol in enumerate(pol_axis):
            assert np.isclose(
                beam_grid[0, i_chan, i_pol, i_x_cen, i_y_cen], ref_center_values[i_pol]
            ), f"{mode.capitalize()} center pixel for {pol} does not match reference"

        assert np.isclose(time_centroid[0], self.expected_time_centroid), (
            f"{mode.capitalize()} time centroid is different from the expected"
        )

        assert l_axis.shape[0] == self.grid_size[0], (
            f"{mode.capitalize()} grid size and l axis size are not equal"
        )

        assert m_axis.shape[0] == self.grid_size[1], (
            f"{mode.capitalize()} grid size and m axis size are not equal"
        )

        assert np.all(np.isclose(ref_freq_axis, output_freq_axis)), (
            f"{mode.capitalize()} output frequency axis is not equal to the reference"
        )

        if "linear" in mode:
            assert not grid_corr, (
                f"{mode.capitalize()} beam grid does not warrants a gridding correction in aperture plane"
            )
        elif "gaussian" in mode:
            assert grid_corr, (
                f"{mode.capitalize()} beam grid warrants a gridding correction in aperture plane"
            )
        else:
            raise RuntimeError(f"Unrecognized mode {mode}")

        assert are_dicts_close(obs_sum, self.obs_sum, tol=1e-6), (
            f"{mode.capitalize()} observation summary differs from the expected"
        )

    @classmethod
    def setup_class(cls):
        toolviper.utils.data.download(cls.hlg_name, cls.data_dir)

        add_data_folder_to_names_in_class(cls)

        cls.holog_mds = open_holog(cls.hlg_name)

        cls.ant_ddi_xdt = cls.holog_mds[cls.ant_key][cls.ddi_key]

        cls.obs_sum = cls.ant_ddi_xdt["map_0"].attrs["summary"]
        cls.cell_size = np.array(
            [-cls.obs_sum["beam"]["cell size"], cls.obs_sum["beam"]["cell size"]]
        )
        cls.grid_size = np.array(cls.obs_sum["beam"]["grid size"])
        cls.expected_time_centroid = 5.16975892e09

    @classmethod
    def teardown_class(cls):
        """teardown any state that was previously setup with a call to setup_class
        such as deleting test data"""
        shutil.rmtree(cls.data_dir)

    def test_grid_linear_beam_no_chan_average(self):
        mode = "linear no average"
        return_tuple = grid_beam(
            ant_ddi_xdt=self.ant_ddi_xdt,
            grid_size=self.grid_size,
            sky_cell_size=self.cell_size,
            avg_chan=False,
            telescope=self.vla,
            chan_tol_fac=self.chan_tolerance_factor,
            grid_interpolation_mode="linear",
            observation_summary=self.obs_sum,
            label=f"Test {mode}",
        )

        ref_freq_axis = self.ant_ddi_xdt[self.map_key].chan.values
        ref_center_values = [
            0.9870603238544596 + 0.08490061918271373j,
            0.01177858242392608 + 0.059430902896834246j,
            0.016156418682145953 + 0.013601381700241347j,
            1.0043289731609018 + 0.09999956693742647j,
        ]
        self.beam_grid_assertions(
            self.beam_no_avg_shape, ref_center_values, ref_freq_axis, mode, return_tuple
        )

    def test_grid_linear_beam_chan_average(self):
        mode = "linear average"
        return_tuple = grid_beam(
            ant_ddi_xdt=self.ant_ddi_xdt,
            grid_size=self.grid_size,
            sky_cell_size=self.cell_size,
            avg_chan=True,
            telescope=self.vla,
            chan_tol_fac=self.chan_tolerance_factor,
            grid_interpolation_mode="linear",
            observation_summary=self.obs_sum,
            label=f"Test {mode}",
        )

        ref_freq_axis = np.average(self.ant_ddi_xdt[self.map_key].chan.values)
        ref_center_values = [
            0.9928994415407426 + 0.10238129847889901j,
            0.0002631914105488678 + 0.03410979777868608j,
            0.011139202939681956 + 0.0007261924187713235j,
            0.9963165072141907 + 0.10503111488879109j,
        ]
        self.beam_grid_assertions(
            self.beam_avg_shape, ref_center_values, ref_freq_axis, mode, return_tuple
        )

    def test_grid_gaussian_beam_no_chan_average(self):
        mode = "gaussian no average"
        return_tuple = grid_beam(
            ant_ddi_xdt=self.ant_ddi_xdt,
            grid_size=self.grid_size,
            sky_cell_size=self.cell_size,
            avg_chan=False,
            telescope=self.vla,
            chan_tol_fac=self.chan_tolerance_factor,
            grid_interpolation_mode="gaussian",
            observation_summary=self.obs_sum,
            label=f"Test {mode}",
        )

        ref_freq_axis = self.ant_ddi_xdt[self.map_key].chan.values
        ref_center_values = [
            0.992047058827335 + 0.06589682057869428j,
            -0.0025836235667720006 + 0.04638493375726271j,
            0.021930680895368093 + 0.022291077290549573j,
            1.0035879301269095 + 0.06616752306330287j,
        ]
        self.beam_grid_assertions(
            self.beam_no_avg_shape,
            ref_center_values,
            ref_freq_axis,
            mode,
            return_tuple,
        )

    def test_grid_gaussian_beam_chan_average(self):
        mode = "gaussian average"
        return_tuple = grid_beam(
            ant_ddi_xdt=self.ant_ddi_xdt,
            grid_size=self.grid_size,
            sky_cell_size=self.cell_size,
            avg_chan=True,
            telescope=self.vla,
            chan_tol_fac=self.chan_tolerance_factor,
            grid_interpolation_mode="gaussian",
            observation_summary=self.obs_sum,
            label=f"Test {mode}",
        )

        ref_freq_axis = np.average(self.ant_ddi_xdt[self.map_key].chan.values)
        ref_center_values = [
            0.9964494886939387 + 0.0715591363951358j,
            0.0012253972775365838 + 0.036807113047007164j,
            0.012474653196933961 + 0.0017866436709559695j,
            0.9981079635550084 + 0.0758877003908355j,
        ]
        self.beam_grid_assertions(
            self.beam_avg_shape,
            ref_center_values,
            ref_freq_axis,
            mode,
            return_tuple,
        )

    def test_grid_beam_normalization(self):
        beam_grid, _, _, pol_axis, *_ = grid_beam(
            ant_ddi_xdt=self.ant_ddi_xdt,
            grid_size=self.grid_size,
            sky_cell_size=self.cell_size,
            avg_chan=False,
            telescope=self.vla,
            chan_tol_fac=self.chan_tolerance_factor,
            grid_interpolation_mode="gaussian",
            observation_summary=self.obs_sum,
            label="Test normalization",
        )

        i_rr = list(pol_axis).index("RR")
        i_ll = list(pol_axis).index("LL")
        for i_chan in range(beam_grid.shape[1]):
            rr_peak = find_peak_beam_value(beam_grid[0, i_chan, i_rr], scaling=0.25)
            ll_peak = find_peak_beam_value(beam_grid[0, i_chan, i_ll], scaling=0.25)
            assert np.isclose((np.abs(rr_peak) + np.abs(ll_peak)) / 2, 1.0), (
                f"Mean parallel hand peak of channel {i_chan} is not 1"
            )

    @pytest.mark.parametrize("n_pix", [512, 511])
    def test_gaussian_convolution_grid_correction(self, n_pix):
        """The correction is the inverse of the kernel's Fourier transform, centred on index N // 2 of the aperture."""
        vla = get_proper_telescope("vla")
        reference_lambda = 0.03
        freq = clight / reference_lambda
        cell_size = 0.85 * reference_lambda / vla.diameter
        axis = np.arange(n_pix)
        corr_aperture = gridding_correction(
            np.ones([1, 1, 1, n_pix, n_pix], dtype=complex),
            freq,
            vla.diameter,
            np.array([-cell_size, cell_size]),
            axis,
            axis,
        )

        # The kernel exp(-(x / width)**2) has the transform exp(-(pi * width * u)**2)
        width = _compute_beam_size(vla.diameter, freq) / sig_2_fwhm / cell_size
        transform = np.exp(-((np.pi * width * (axis - n_pix // 2) / n_pix) ** 2))
        np.testing.assert_allclose(
            corr_aperture[0, 0, 0] * np.outer(transform, transform), 1.0, rtol=1e-9
        )

    @pytest.mark.parametrize("dest_delta", [0.1, 0.05, 0.025, 0.07])
    def test_1d_linear_gridding(self, dest_delta):
        """The mean of a steady motion over an interval is its value in the middle, wherever the samples lie."""
        dest_x_axis = np.arange(1, 999, dest_delta)
        # One sample occurs twice
        orig_x_axis = np.insert(self.orig_x_axis, 5000, self.orig_x_axis[5000])
        resamp_y = grid_1d_data(
            dest_x_axis,
            orig_x_axis,
            [np.stack([orig_x_axis, -2 * orig_x_axis], axis=1)],
            "linear",
            "test origin",
            "test linear",
            gaussian_fallback=False,
        )
        np.testing.assert_allclose(
            resamp_y[0], np.stack([dest_x_axis, -2 * dest_x_axis], axis=1), atol=1e-9
        )

        # An irregular axis leaves no NaN
        self.resample_nan_count("linear", False, 0)

    def test_1d_linear_gridding_gaussian_fallback(self):
        """Test that the Gaussian fallback of linear resampling returns normalized values"""
        orig_x_axis = np.arange(0, 1000, 0.05)
        orig_x_axis[5000:] += 0.34
        resampled = grid_1d_data(
            self.dest_x_under,
            orig_x_axis,
            self.orig_y_data,
            "linear",
            "test origin",
            "test under",
            gaussian_fallback=True,
            return_weights=False,
            second_dim_len=1,
        )
        assert np.allclose(resampled, self.fill_value), (
            "Gaussian fallback does not preserve a constant"
        )

    def test_1d_gaussian_gridding(self):
        method = "gaussian"
        ref_weights = [0.00390625, 0.0078125, 1.0, 1.0]
        self.resample_weight_test(method, True, ref_weights)

        ref_weights = [
            1.25391006,
            1.50391006,
            1.50781631,
            1.50782013,
            1.50782013,
            1.50782013,
        ]
        self.resample_weight_test(method, False, ref_weights)
