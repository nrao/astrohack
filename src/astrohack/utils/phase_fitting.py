import numpy as np
import toolviper.utils.logger as logger
from numba import njit

from astrohack.utils.algorithms import (
    phase_wrapping,
    solve_normal_equations,
)
from astrohack.utils.constants import clight, njit_caching
from astrohack.utils.conversion import convert_unit
from astrohack.utils.tools import get_str_idx_in_list

aips_par_names = [
    "phase_offset",
    "x_point_offset",
    "y_point_offset",
    "x_focus_offset",
    "y_focus_offset",
    "z_focus_offset",
    "x_subreflector_tilt",
    "y_subreflector_tilt",
    "x_cassegrain_offset",
    "y_cassegrain_offset",
]
NPAR = 10


def skip_phase_fitting(label, phase):
    logger.info(f"{label}: Skipping phase correction")
    return phase.copy(), None


def aips_like_phase_fitting(
    amplitude,
    phase,
    pol_axis,
    freq_axis,
    telescope,
    u_axis,
    v_axis,
    user_phase_fit_control,
    label,
    samples_per_pixel=1.0,
    sigma_clip=None,
):
    """
    Fit the perturbations of a Cassegrain antenna to the phase of the aperture and remove them
    Args:
        amplitude: Amplitude of the aperture
        phase: Phase of the aperture
        pol_axis: Polarization axis of the aperture
        freq_axis: Frequency axis of the aperture
        telescope: Telescope object containing the optics parameters
        u_axis: Aperture's U axis
        v_axis: Aperture's V axis
        user_phase_fit_control: Which perturbations to fit, see holog
        label: Data label for messages
        samples_per_pixel: Number of independent samples for each pixel of the aperture, below 1 for a padded beam
        sigma_clip: Leave out pixels that deviate from the fit by more than this number of standard deviations, None to
            fit all pixels

    Returns:
        The corrected phase, and the fitted parameters with their errors
    """
    do_fit, phase_fit_control = _solve_phase_fitting_controls(
        user_phase_fit_control, telescope.name
    )
    if do_fit:
        if "I" in pol_axis:
            i_i = get_str_idx_in_list("I", pol_axis)
            pol_indexes = (i_i,)
        elif "RR" in pol_axis:
            i_rr = get_str_idx_in_list("RR", pol_axis)
            i_ll = get_str_idx_in_list("LL", pol_axis)
            pol_indexes = (i_rr, i_ll)
        elif "XX" in pol_axis:
            i_xx = get_str_idx_in_list("XX", pol_axis)
            i_yy = get_str_idx_in_list("YY", pol_axis)
            pol_indexes = (i_xx, i_yy)
        else:
            msg = f"Unknown polarization scheme: {pol_axis}"
            logger.error(msg)
            raise ValueError(msg)

        min_wavelength = clight / freq_axis[0]
        results, errors, phase_corrected_angle, _, in_rms, out_rms, left_out = (
            _aips_phase_fitting_block(
                pol_indexes=pol_indexes,
                wavelength=min_wavelength,
                telescope=telescope,
                u_axis=u_axis,
                v_axis=v_axis,
                amplitude_image=amplitude,
                phase_image=phase,
                samples_per_pixel=samples_per_pixel,
                sigma_clip=sigma_clip,
                pointing_offset=phase_fit_control[0],
                focus_xy_offsets=phase_fit_control[1],
                focus_z_offset=phase_fit_control[2],
                subreflector_tilt=phase_fit_control[3],
                cassegrain_offset=phase_fit_control[4],
            )
        )

        if sigma_clip is not None:
            logger.info(
                f"{label}: The phase fit leaves out {100 * left_out:.1f} % of the pixels on the dish"
            )

        not_separate = np.any(np.isnan(errors), axis=(0, 1, 2)) & ~_build_ignored_array(
            *phase_fit_control
        )
        if np.any(not_separate):
            names = ", ".join(np.array(aips_par_names)[not_separate])
            logger.warning(
                f"{label}: The aperture phase cannot separate {names}. Their values are the smallest that fit and have "
                f"no errors. Turn some of them off in phase_fit_control to separate them."
            )

        phase_fit_results = _unpack_results(
            results, errors, pol_axis, freq_axis, pol_indexes
        )
    else:
        return skip_phase_fitting(label, phase)
    return phase_corrected_angle, phase_fit_results


def _unpack_results(results, errors, pol_axis, freq_axis, pol_indexes):
    """
    Unpack phase fitting results onto a neat dictionary
    Args:
        results: phase fit results
        errors: phase fit errors
        pol_axis: polarization axis of the dataset
        freq_axis: frequency axis of the dataset
        pol_indexes: polarization indexes used

    Returns:
    A dictionary containing the phase fit results
    """

    par_unit = ["deg", "deg", "deg", "mm", "mm", "mm", "deg", "deg", "mm", "mm"]

    res_dict = {}
    for i_time in range(len(results)):
        time_dict = {}
        for i_freq in range(len(results[i_time])):
            freq_dict = {}
            for i_pol in range(len(results[i_time][i_freq])):
                par_val = results[i_time][i_freq][i_pol]
                par_err = errors[i_time][i_freq][i_pol]
                pol_dict = {}
                for i_par in range(NPAR):
                    par_dict = {
                        "value": par_val[i_par],
                        "error": par_err[i_par],
                        "unit": par_unit[i_par],
                    }
                    pol_dict[aips_par_names[i_par]] = par_dict
                freq_dict[pol_axis[pol_indexes[i_pol]]] = pol_dict
            time_dict[freq_axis[i_freq]] = freq_dict
        res_dict[f"map_{i_time}"] = time_dict

    return res_dict


def _solve_phase_fitting_controls(phase_fit_par, tel_name):
    """
    Solve user interface inputs onto the actual phase fitting controls
    Args:
        phase_fit_par: user defined phase fitting paramters
        tel_name: name of the telescope being used

    Returns:
    Whether to perform phase fitting, phasefitting controls
    """

    if isinstance(phase_fit_par, (np.ndarray, list, tuple)):
        if len(phase_fit_par) != 5:
            raise ValueError("Phase fit parameter must have 5 elements")

        else:
            if np.sum(phase_fit_par) == 0:
                do_phase_fit = False
                do_pnt_off, do_xy_foc_off, do_z_foc_off, do_sub_til, do_cass_off = (
                    False,
                    False,
                    False,
                    False,
                    False,
                )
            else:
                do_phase_fit = True
                do_pnt_off, do_xy_foc_off, do_z_foc_off, do_sub_til, do_cass_off = (
                    phase_fit_par
                )
                if tel_name not in ["VLA", "VLBA"]:
                    do_sub_til = False
                    logger.debug(
                        f"Telescope {tel_name} has no tilt in the subreflector, hence sub reflector "
                        f"tilt has been turned off"
                    )

    else:
        raise ValueError("Phase fit parameter is not an array of booleans.")
    return do_phase_fit, [
        do_pnt_off,
        do_xy_foc_off,
        do_z_foc_off,
        do_sub_til,
        do_cass_off,
    ]


def create_phase_model(parameters, wavelength, telescope, u_axis, v_axis):
    """
    Create a phase model with npix by npix size according to the given parameters
    Args:
        parameters: Parameters for the phase model in the units described in _phase_fitting
        wavelength: Observing wavelength, in meters
        telescope: Telescope object containing the optics parameters
        u_axis: Aperture's U axis
        v_axis: Aperture's V axis

    Returns:

    """
    internal_pars = _external_to_internal_parameters(parameters, wavelength, telescope)
    dummyphase = np.zeros((u_axis.shape[0], v_axis.shape[0]))

    _, model = _correct_phase(
        dummyphase,
        u_axis,
        v_axis,
        internal_pars,
        telescope.magnification,
        telescope.focus,
        telescope.surp_slope,
    )
    return model


def _aips_phase_fitting_block(
    pol_indexes,
    wavelength,
    telescope,
    u_axis,
    v_axis,
    amplitude_image,
    phase_image,
    samples_per_pixel,
    sigma_clip,
    pointing_offset,
    focus_xy_offsets,
    focus_z_offset,
    subreflector_tilt,
    cassegrain_offset,
):
    """
    Corrects the grading phase for pointing, focus, and feed offset errors using the least squares method, and a model
    incorporating sub-reflector position errors.  Includes reference pointing

    This is a revised version of the task, offering a two-reflector solution.  M. Kesteven, 6/12/1994

    The formulation is in terms of the Ruze expressions (the unpublished
    lecture notes : Small Displacements in Parabolic Antennas, 1969).

    Code ported from AIPS subroutine fltph3 of the HOLOG task

    results and error arrays contain 10 values:
    0        Constant phase offset, in degrees.
    1        X direction phase ramp, in degress per cell
    2        Y direction phase ramp, in degrees per cell
    3        X direction focus offset, in mm
    4        Y direction focus offset, in mm
    5        Z direction focus offset, in mm
    6        X direction Subreflector tilt, in degrees
    7        Y direction subreflector tilt, in degrees
    8        X direction cassegrain offset in mm
    9        Y direction cassegrain offset in mm

    Based on AIPS code by:
        Mark Calabretta, Australia Telescope.
        Origin; 1987/Nov.    Code last modified; 1989/Nov/01.
        mjk, 28/1/93
        RAP, 27/05/08

    Args:
        pol_indexes: Indices of the polarizations to be used for phase fitting
        wavelength: Observing wavelength, in meters
        telescope: Telescope object containing the optics parameters
        u_axis: Aperture's U axis
        v_axis: Aperture's V axis
        amplitude_image: Grading amplitude map
        phase_image: Grading phase map
        samples_per_pixel: Number of independent samples for each pixel of the maps
        sigma_clip: Largest deviation from the fit of a pixel used in it, in standard deviations, None to use all pixels
        pointing_offset: enable phase slope (pointing offset)
        focus_xy_offsets: enable subreflector offset model
        focus_z_offset: enable subreflector focus (z) model
        subreflector_tilt: Enable subreflector rotation model
        cassegrain_offset: enable Cassegrain offsets (X, Y, Z)

    Returns:
        results: Array containining the fit results in convenient units
        errors: Array containing the fit errors in convenient units, NaN if the parameter is not fitted, or not separate
            from the others. They contain the phase noise and the surface errors, taken as independent between samples.
        corrected_phase: Phase map corrected for fitted parameters
        phase_model: Phase model used for the correction
        in_rms: Phase RMS before fitting
        out_rms: Phase RMS after fitting
        left_out: Fraction of the pixels on the dish that the fit leaves out
    """
    ignored = _build_ignored_array(
        pointing_offset,
        focus_xy_offsets,
        focus_z_offset,
        subreflector_tilt,
        cassegrain_offset,
    )
    radius = np.sqrt(u_axis[:, None] ** 2 + v_axis**2)
    on_dish = (radius >= telescope.inner_radial_limit) & (
        radius <= telescope.diameter / 2
    )

    fitted_phase = phase_image
    while True:
        matrix, vector, sum_of_squares, n_pixels = _build_design_matrix_block(
            pol_indexes,
            telescope.inner_radial_limit,
            telescope.diameter / 2,
            u_axis,
            v_axis,
            fitted_phase,
            amplitude_image,
            telescope.magnification,
            telescope.surp_slope,
            telescope.focus,
        )
        matrix, vector = _ignore_non_fitted_block(ignored, matrix, vector)

        # #   compute the least squares solution.
        results, variances = solve_normal_equations(
            matrix, vector, sum_of_squares, n_pixels * samples_per_pixel
        )
        #
        # Reconstruct full output for ignored parameters
        results, variances = _reconstruct_full_results_block(
            results, variances, ignored
        )
        #
        # apply the correction.
        corrected_phase, phase_model = _correct_phase_block(
            pol_indexes,
            phase_image,
            u_axis,
            v_axis,
            results,
            telescope.magnification,
            telescope.focus,
            telescope.surp_slope,
        )
        if sigma_clip is None:
            break
        #
        # leave out the outliers and fit again, until there are no new ones. A pixel that is left out stays out, because
        # the selection of pixels can otherwise alternate for ever.
        deviation = np.abs(phase_image - phase_model)
        # standard deviation from the median, which outliers hardly change, with the factor of a normal distribution.
        sigma = 1.4826 * np.nanmedian(deviation[..., on_dish], axis=-1)
        outliers = on_dish & (deviation > sigma_clip * sigma[..., None, None])
        if np.all(np.isnan(fitted_phase[outliers])):
            break
        fitted_phase = np.where(outliers, np.nan, fitted_phase)
    #
    # get RMSes before and after the fit
    in_rms = _compute_phase_rms_block(phase_image)
    out_rms = _compute_phase_rms_block(corrected_phase)
    #
    # # Convert output to convenient units
    results = _internal_to_external_parameters_block(results, wavelength, telescope)
    errors = _internal_to_external_parameters_block(
        np.sqrt(variances), wavelength, telescope
    )
    left_out = 1 - np.mean(n_pixels) / np.sum(on_dish)
    #
    # return results, errors, corrected_phase, phase_model,
    return results, errors, corrected_phase, phase_model, in_rms, out_rms, left_out


def _internal_to_external_parameters(parameters, wavelength, telescope):
    """
    Convert internal parameter array to convenient external units
    Args:
        parameters: Array in internal units
        wavelength: Observing wavelength, in meters
        telescope: Telescope object containing the optics parameters

    Returns:
        Array in convenient units, see _phase_fitting for more details
    """
    results = parameters
    # Convert to mm
    scaling = wavelength / 0.54
    results[3:] *= scaling
    # Sub-reflector tilt to degrees
    rad2deg = convert_unit("rad", "deg", "trigonometric")
    results[6:8] *= rad2deg / (1000.0 * telescope.secondary_distance_to_focus)
    # rescale phase ramp to pointing offset
    results[1:3] *= wavelength * rad2deg / 360.0
    return results * rad2deg


def _external_to_internal_parameters(exparameters, wavelength, telescope):
    """
    Convert external parameter array to internal units
    Args:
        exparameters: Array in external units
        wavelength: Observing wavelength, in meters
        telescope: Telescope object containing the optics parameters

    Returns:
        Array in internal units, see _phase_fitting for more details
    """
    internal_pars = exparameters
    # convert from mm
    scaling = wavelength / 0.54
    internal_pars[3:] /= scaling
    # Sub-reflector tilt from degrees
    rad2deg = convert_unit("rad", "deg", "trigonometric")
    internal_pars[6:8] /= rad2deg / (1000.0 * telescope.secondary_distance_to_focus)
    # rescale phase ramp to pointing offset
    internal_pars[1:3] /= wavelength * rad2deg / 360.0
    internal_pars /= rad2deg

    return internal_pars


def _ignore_non_fitted(ignored, matrix, vector):
    """
    Disable the fitting of certain parameters by removing rows and columns from the design matrix and its associated
    vector
    Args:
        ignored: Array description of parameters to be ignored
        matrix: The design matrix
        vector: the vector associated with the design matrix

    Returns:
        The design matrix and its associated vector minus the rows and columns disabled
    """
    ndeleted = 0
    for ipar in range(NPAR):
        if ignored[ipar]:
            vector = np.delete(vector, ipar - ndeleted, 0)
            for axis in range(2):
                matrix = np.delete(matrix, ipar - ndeleted, axis)
            ndeleted += 1

    return matrix, vector


def _correct_phase(
    phase_image, u_axis, v_axis, parameters, magnification, focal_length, phase_slope
):
    """
    Corrects a phase image by using the phase model with the given parameters
    Args:
        phase_image: Grading phase map
        u_axis: Aperture's U axis
        v_axis: Aperture's V axis
        parameters: Parameters to be used in model determination
        magnification: Telescope Magnification
        focal_length: Nominal focal length, in meters
        phase_slope: Slope to apply to Q factor

    Returns:
        Corrected phase image and corresponfing phase_model
    """
    npix = phase_image.shape[0]
    phase_model = np.zeros((npix, npix))
    corrected_phase = np.zeros((npix, npix))
    (
        phase_offset,
        x_pnt_off,
        y_pnt_off,
        x_focus_off,
        y_focus_off,
        z_focus_off,
        x_subref_tilt,
        y_subref_tilt,
        x_cass_off,
        y_cass_off,
    ) = parameters

    for i_u, u_val in enumerate(u_axis):
        for i_v, v_val in enumerate(v_axis):
            if not np.isnan(phase_image[i_u, i_v]):
                x_focus, y_focus, z_focus, x_tilt, y_tilt, x_cass, y_cass = (
                    _matrix_coeffs(
                        u_val,
                        v_val,
                        magnification,
                        focal_length,
                        phase_slope,
                    )
                )
                corr = (
                    phase_offset
                    + x_pnt_off * u_val
                    + y_pnt_off * v_val
                    + x_focus_off * x_focus
                )
                corr += (
                    y_focus_off * y_focus
                    + z_focus_off * z_focus
                    + x_subref_tilt * x_tilt
                    + y_subref_tilt * y_tilt
                )
                corr += x_cass_off * x_cass + y_cass_off * y_cass
                corrected_phase[i_u, i_v] = phase_image[i_u, i_v] - corr
                phase_model[i_u, i_v] = corr

    return corrected_phase, phase_model


@njit(cache=njit_caching, nogil=True)
def _matrix_coeffs(u_val, v_val, magnification, focal_length, phase_slope):
    """
    Computes the matrix coefficients used when building the design matrix and correcting the phase image
    Args:
        u_val: U value
        v_val: V value
        magnification: Telescope Magnification
        focal_length: Nominal focal length
        phase_slope: Slope to apply to Q factor

    Returns:
        z_focus: Focus coefficient in Z direction
        x_foucs: Focus coefficient in X direction
        y_focus: Focus coefficient in Y direction
        x_tilt: Subreflector tilt coefficient in X direction
        y_tilt: Subreflector tilt coefficient in y direction
        x_cass: Cassegrain coefficient in x direction
        y_cass: Cassegrain coefficient in y direction
    """
    rad = np.sqrt(u_val**2 + v_val**2)
    ang = np.arctan2(v_val, u_val)
    q_factor = rad / (2.0 * focal_length)
    q_factor_scaled = q_factor / magnification
    denominator = 1.0 + q_factor * q_factor
    denominator_scaled = 1.0 + q_factor_scaled * q_factor_scaled

    z_focus = (1.0 - q_factor * q_factor) / denominator + (
        1.0 - q_factor_scaled * q_factor_scaled
    ) / denominator_scaled
    x_focus = (
        -2.0
        * np.cos(ang)
        * (
            q_factor / denominator
            - phase_slope * q_factor
            - q_factor_scaled / denominator_scaled
        )
    )
    y_focus = (
        -2.0
        * np.sin(ang)
        * (
            q_factor / denominator
            - phase_slope * q_factor
            - q_factor_scaled / denominator_scaled
        )
    )
    x_tilt = (
        2.0 * np.cos(ang) * (q_factor / denominator + q_factor / denominator_scaled)
    )
    y_tilt = (
        2.0 * np.sin(ang) * (q_factor / denominator + q_factor / denominator_scaled)
    )
    x_cass = -2.0 * np.cos(ang) * q_factor_scaled / denominator_scaled
    y_cass = -2.0 * np.sin(ang) * q_factor_scaled / denominator_scaled

    return x_focus, y_focus, z_focus, x_tilt, y_tilt, x_cass, y_cass


@njit(cache=njit_caching, nogil=True)
def _build_design_matrix_block(
    pols,
    inrad,
    ourad,
    u_axis,
    v_axis,
    phase_image,
    amplitude_image,
    magnification,
    phase_slope,
    focal_length,
):
    """
    Builds the design matrix to be used on the least squares fitting
    Args:
        pols: Indices of the polarizations to be used for phase fitting
        inrad: minimum radius to be considered in fit
        ourad: maximum radius to be considered in fit
        u_axis: Aperture's U axis
        v_axis: Aperture's V axis
        phase_image: Grading phase map
        amplitude_image: Grading amplitude map
        magnification: Telescope Magnification
        phase_slope: Slope to apply to Q factor
        focal_length: Nominal focal length, in meters

    Returns:
        Upper triangle of the normal matrix and associated vector, weighted sum of the squared phases and number of pixels
    """

    #   focal length in cellular units
    ntime = amplitude_image.shape[0]
    nchan = amplitude_image.shape[1]
    npols = len(pols)

    matrix = np.zeros((ntime, nchan, npols, NPAR, NPAR))
    vector = np.zeros((ntime, nchan, npols, NPAR))
    sum_of_squares = np.zeros((ntime, nchan, npols))
    n_pixels = np.zeros((ntime, nchan, npols))

    for time in range(ntime):
        for chan in range(nchan):
            for ipol, pol in enumerate(pols):
                for i_u, u_val in enumerate(u_axis):
                    for i_v, v_val in enumerate(v_axis):
                        if np.sqrt(u_val**2 + v_val**2) > ourad:
                            continue
                        if np.sqrt(u_val**2 + v_val**2) < inrad:
                            continue
                        #   ignore blanked pixels.
                        phase = phase_image[time, chan, pol, i_u, i_v]
                        if np.isnan(phase):
                            continue
                        #   check for inclusion.

                        #   evaluate variables (in cells)
                        weight = amplitude_image[time, chan, pol, i_u, i_v]

                        x_focus, y_focus, z_focus, x_tilt, y_tilt, x_cass, y_cass = (
                            _matrix_coeffs(
                                u_val,
                                v_val,
                                magnification,
                                focal_length,
                                phase_slope,
                            )
                        )

                        sum_of_squares[time, chan, ipol] += phase**2 * weight
                        n_pixels[time, chan, ipol] += 1

                        #  build the design matrix.
                        vector[time, chan, ipol, 0] += phase * weight
                        vector[time, chan, ipol, 1] += phase * u_val * weight
                        vector[time, chan, ipol, 2] += phase * v_val * weight
                        vector[time, chan, ipol, 3] += phase * x_focus * weight
                        vector[time, chan, ipol, 4] += phase * y_focus * weight
                        vector[time, chan, ipol, 5] += phase * z_focus * weight
                        vector[time, chan, ipol, 6] += phase * x_tilt * weight
                        vector[time, chan, ipol, 7] += phase * y_tilt * weight
                        vector[time, chan, ipol, 8] += phase * x_cass * weight
                        vector[time, chan, ipol, 9] += phase * y_cass * weight
                        matrix[time, chan, ipol, 0, 0] += weight
                        matrix[time, chan, ipol, 0, 1] += u_val * weight
                        matrix[time, chan, ipol, 0, 2] += v_val * weight
                        matrix[time, chan, ipol, 0, 3] += x_focus * weight
                        matrix[time, chan, ipol, 0, 4] += y_focus * weight
                        matrix[time, chan, ipol, 0, 5] += z_focus * weight
                        matrix[time, chan, ipol, 0, 6] += x_tilt * weight
                        matrix[time, chan, ipol, 0, 7] += y_tilt * weight
                        matrix[time, chan, ipol, 0, 8] += x_cass * weight
                        matrix[time, chan, ipol, 0, 9] += y_cass * weight
                        matrix[time, chan, ipol, 1, 1] += u_val**2 * weight
                        matrix[time, chan, ipol, 1, 2] += u_val * v_val * weight
                        matrix[time, chan, ipol, 1, 3] += u_val * x_focus * weight
                        matrix[time, chan, ipol, 1, 4] += u_val * y_focus * weight
                        matrix[time, chan, ipol, 1, 5] += u_val * z_focus * weight
                        matrix[time, chan, ipol, 1, 6] += u_val * x_tilt * weight
                        matrix[time, chan, ipol, 1, 7] += u_val * y_tilt * weight
                        matrix[time, chan, ipol, 1, 8] += u_val * x_cass * weight
                        matrix[time, chan, ipol, 1, 9] += u_val * y_cass * weight
                        matrix[time, chan, ipol, 2, 2] += v_val**2 * weight
                        matrix[time, chan, ipol, 2, 3] += v_val * x_focus * weight
                        matrix[time, chan, ipol, 2, 4] += v_val * y_focus * weight
                        matrix[time, chan, ipol, 2, 5] += v_val * z_focus * weight
                        matrix[time, chan, ipol, 2, 6] += v_val * x_tilt * weight
                        matrix[time, chan, ipol, 2, 7] += v_val * y_tilt * weight
                        matrix[time, chan, ipol, 2, 8] += v_val * x_cass * weight
                        matrix[time, chan, ipol, 2, 9] += v_val * y_cass * weight
                        matrix[time, chan, ipol, 3, 3] += x_focus * x_focus * weight
                        matrix[time, chan, ipol, 3, 4] += x_focus * y_focus * weight
                        matrix[time, chan, ipol, 3, 5] += x_focus * z_focus * weight
                        matrix[time, chan, ipol, 3, 6] += x_focus * x_tilt * weight
                        matrix[time, chan, ipol, 3, 7] += x_focus * y_tilt * weight
                        matrix[time, chan, ipol, 3, 8] += x_focus * x_cass * weight
                        matrix[time, chan, ipol, 3, 9] += x_focus * y_cass * weight
                        matrix[time, chan, ipol, 4, 4] += y_focus * y_focus * weight
                        matrix[time, chan, ipol, 4, 5] += y_focus * z_focus * weight
                        matrix[time, chan, ipol, 4, 6] += y_focus * x_tilt * weight
                        matrix[time, chan, ipol, 4, 7] += y_focus * y_tilt * weight
                        matrix[time, chan, ipol, 4, 8] += y_focus * x_cass * weight
                        matrix[time, chan, ipol, 4, 9] += y_focus * y_cass * weight
                        matrix[time, chan, ipol, 5, 5] += z_focus * z_focus * weight
                        matrix[time, chan, ipol, 5, 6] += z_focus * x_tilt * weight
                        matrix[time, chan, ipol, 5, 7] += z_focus * y_tilt * weight
                        matrix[time, chan, ipol, 5, 8] += z_focus * x_cass * weight
                        matrix[time, chan, ipol, 5, 9] += z_focus * y_cass * weight
                        matrix[time, chan, ipol, 6, 6] += x_tilt * x_tilt * weight
                        matrix[time, chan, ipol, 6, 7] += x_tilt * y_tilt * weight
                        matrix[time, chan, ipol, 6, 8] += x_tilt * x_cass * weight
                        matrix[time, chan, ipol, 6, 9] += x_tilt * y_cass * weight
                        matrix[time, chan, ipol, 7, 7] += y_tilt * y_tilt * weight
                        matrix[time, chan, ipol, 7, 8] += y_tilt * x_cass * weight
                        matrix[time, chan, ipol, 7, 9] += y_tilt * y_cass * weight
                        matrix[time, chan, ipol, 8, 8] += x_cass * x_cass * weight
                        matrix[time, chan, ipol, 8, 9] += x_cass * y_cass * weight
                        matrix[time, chan, ipol, 9, 9] += y_cass * y_cass * weight

    return matrix, vector, sum_of_squares, n_pixels


def _reconstruct_full_results_block(results, variances, ignored):
    """
    Reconstruct the complete results and variances vectors from the ignored parameters
    Args:
        results: The output results from the least squares fit
        variances: The output variances from the least squares fit
        ignored: The array containing the information on which parameters were ignored

    Returns:
        reconstructed_results: full length result array, non-fitted parameters replaced by zero
        reconstructed_variances: full length variance array, nan means unfitted parameter
    """
    ntime, nchan, npol = results.shape[0:3]
    reconstructed_results = np.zeros((ntime, nchan, npol, NPAR))
    reconstructed_variances = np.full((ntime, nchan, npol, NPAR), np.nan)
    for time in range(ntime):
        for chan in range(nchan):
            for pol in range(npol):
                jpar = 0
                for ipar in range(NPAR):
                    if not ignored[ipar]:
                        reconstructed_results[time, chan, pol, ipar] = results[
                            time, chan, pol, jpar
                        ]
                        reconstructed_variances[time, chan, pol, ipar] = variances[
                            time, chan, pol, jpar
                        ]
                        jpar += 1
    return reconstructed_results, reconstructed_variances


def _internal_to_external_parameters_block(parameters, wavelength, telescope):
    """
    Convert internal parameter array to convenient external units
    Args:
        parameters: Array in internal units
        wavelength: Observing wavelength, in meters
        telescope: Telescope object containing the optics parameters

    Returns:
        Array in convenient units, see _phase_fitting for more details
    """
    ntime, nchan, npol = parameters.shape[:3]
    results = np.empty_like(parameters)
    for time in range(ntime):
        for chan in range(nchan):
            for pol in range(npol):
                results[time, chan, pol] = _internal_to_external_parameters(
                    parameters[time, chan, pol], wavelength, telescope
                )
    return results


def _ignore_non_fitted_block(ignored, matrix, vector):
    """
    Disable the fitting of certain parameters by removing rows and columns from the design matrix and its associated
    vector
    Args:
        ignored: Array description of parameters to be ignored
        matrix: The design matrix
        vector: the vector associated with the design matrix

    Returns:
        The design matrix and its associated vector minus the rows and columns disabled
    """

    newnpar = NPAR - int(round(np.sum(ignored)))
    if newnpar == NPAR:
        return matrix, vector

    else:
        ntime, nchan, npol = matrix.shape[:3]
        newmatrix = np.zeros((ntime, nchan, npol, newnpar, newnpar))
        newvector = np.zeros((ntime, nchan, npol, newnpar))
        for time in range(ntime):
            for chan in range(nchan):
                for pol in range(npol):
                    newmatrix[time, chan, pol], newvector[time, chan, pol] = (
                        _ignore_non_fitted(
                            ignored, matrix[time, chan, pol], vector[time, chan, pol]
                        )
                    )
    return newmatrix, newvector


# Change is needed here
@njit(cache=njit_caching, nogil=True)
def _correct_phase_block(
    pols,
    phase_image,
    u_axis,
    v_axis,
    parameters,
    magnification,
    focal_length,
    phase_slope,
):
    """
    Corrects a phase image by using the phase model with the given parameters
    Args:
        phase_image: Grading phase map
        u_axis: Aperture's U axis
        v_axis: Aperture's V axis
        parameters: Parameters to be used in model determination
        magnification: Telescope Magnification
        focal_length: Nominal focal length, in meters
        phase_slope: Slope to apply to Q factor

    Returns:
        Corrected phase image and corresponfing phase_model
    """
    ntime = phase_image.shape[0]
    nchan = phase_image.shape[1]
    phase_model = np.zeros_like(phase_image)
    corrected_phase = phase_image.copy()

    for time in range(ntime):
        for chan in range(nchan):
            for ipol, pol in enumerate(pols):
                (
                    phase_offset,
                    x_pnt_off,
                    y_pnt_off,
                    x_focus_off,
                    y_focus_off,
                    z_focus_off,
                    x_subref_tilt,
                    y_subref_tilt,
                    x_cass_off,
                    y_cass_off,
                ) = parameters[time, chan, ipol]
                for i_u, u_val in enumerate(u_axis):
                    for i_v, v_val in enumerate(v_axis):
                        phase = phase_image[time, chan, pol, i_u, i_v]
                        if not np.isnan(phase):
                            (
                                x_focus,
                                y_focus,
                                z_focus,
                                x_tilt,
                                y_tilt,
                                x_cass,
                                y_cass,
                            ) = _matrix_coeffs(
                                u_val,
                                v_val,
                                magnification,
                                focal_length,
                                phase_slope,
                            )
                            corr = phase_offset + x_pnt_off * u_val + y_pnt_off * v_val
                            corr += (
                                x_focus_off * x_focus
                                + y_focus_off * y_focus
                                + z_focus_off * z_focus
                            )
                            corr += (
                                x_subref_tilt * x_tilt
                                + y_subref_tilt * y_tilt
                                + x_cass_off * x_cass
                            )
                            corr += y_cass_off * y_cass
                            corrected_phase[time, chan, pol, i_u, i_v] = (
                                phase_wrapping_jit(phase - corr)
                            )
                            phase_model[time, chan, pol, i_u, i_v] = corr
    return corrected_phase, phase_model


def _build_ignored_array(
    pointing_offset,
    focus_xy_offsets,
    focus_z_offset,
    subreflector_tilt,
    cassegrain_offset,
):
    """

    Args:
        pointing_offset: Remove rows and columns related to pointing offsets
        focus_xy_offsets: Remove rows and columns related to XY focus offsets
        focus_z_offset: Remove the row and column related to Z focus offsets
        subreflector_tilt: Remove the rows and columns related to subreflector tilt
        cassegrain_offset: Remove the rows and columns related to cassegrain offsets

    Returns:
        Bool array contaning with True for the parameters to fitted and False for the rest
    """
    relevant = np.array(
        [
            True,
            pointing_offset,
            pointing_offset,
            focus_xy_offsets,
            focus_xy_offsets,
            focus_z_offset,
            subreflector_tilt,
            subreflector_tilt,
            cassegrain_offset,
            cassegrain_offset,
        ]
    )
    return ~relevant


def _compute_phase_rms_block(phase_image):
    """
    Computes the RMS of the phase_image in a simple way
    Args:
        phase_image: Phase image to be analysed

    Returns:
        RMS of the phase_image
    """
    ntime, nchan, npol = phase_image.shape[:3]
    rms = np.zeros((ntime, nchan, npol))
    for time in range(ntime):
        for chan in range(nchan):
            for pol in range(npol):
                rms[time, chan, pol] = np.sqrt(
                    np.nanmean(phase_image[time, chan, pol] ** 2)
                )
    return rms


def _build_astigmatism_matrix(
    phase, uaxis, vaxis, focus, defocus, diameter, blockage, npar, astangle
):
    cz = 1.0 / 2.0 / focus**2
    defocus_ratio = defocus / focus
    u_mesh, v_mesh = np.meshgrid(uaxis, vaxis, indexing="ij")
    u_mesh2 = u_mesh**2
    v_mesh2 = v_mesh**2
    radius2 = u_mesh2 + v_mesh2
    radius = np.sqrt(radius2)
    sel = np.where(radius < diameter / 2, True, False)
    sel = np.where(radius < blockage, False, sel)

    matrix_shape = (phase.shape[0], phase.shape[1], npar)

    matrix = np.zeros(matrix_shape)
    vector = phase.copy()

    radfocus2 = radius2 / focus**2
    focus2def_coeff = 1 - radfocus2 / 4 + defocus_ratio

    matrix[:, :, 0] = 1.0
    matrix[:, :, 1] = u_mesh
    matrix[:, :, 2] = v_mesh
    # include defocus
    matrix[:, :, 3] = 1 - focus2def_coeff / np.sqrt(radfocus2 + focus2def_coeff**2)
    matrix[:, :, 4] = (
        u_mesh
        / focus
        * (1.0 / (1.0 + defocus_ratio) - 1.0 / np.sqrt(radfocus2 + focus2def_coeff**2))
    )
    matrix[:, :, 5] = (
        v_mesh
        / focus
        * (1.0 / (1.0 + defocus_ratio) - 1.0 / np.sqrt(radfocus2 + focus2def_coeff**2))
    )
    #
    if npar == 7:
        matrix[:, :, 6] = (
            (u_mesh2 - v_mesh2) * np.cos(2 * astangle)
            + 2 * u_mesh * v_mesh * np.sin(2 * astangle)
        ) * cz
    elif npar > 7:
        matrix[:, :, 6] = (u_mesh2 - v_mesh2) * cz
        matrix[:, :, 7] = 2 * u_mesh * v_mesh * cz

    return matrix, vector, sel


@njit(cache=njit_caching, nogil=True)
def _perturbed_fit_jit(matrix, inverse, vector, fit_offset):
    """
    Fit the phase that is left when the model of a starting point is removed, wrapped to -pi to pi
    Args:
        matrix: Design matrix, with one row for each pixel
        inverse: Inverse of the normal matrix, the same for all starting points
        vector: Phase of each pixel
        fit_offset: Parameters of the starting point

    Returns:
    The fitted parameters and the rms of the phase left by the fit
    """
    n_pix, npar = matrix.shape
    projection = np.zeros(npar)
    sum_of_squares = 0.0
    for i_pix in range(n_pix):
        perturbed = vector[i_pix]
        for i_par in range(npar):
            perturbed -= matrix[i_pix, i_par] * fit_offset[i_par]
        perturbed = np.mod(perturbed + 21 * np.pi, 2 * np.pi) - np.pi
        sum_of_squares += perturbed**2
        for i_par in range(npar):
            projection[i_par] += matrix[i_pix, i_par] * perturbed

    result = np.dot(inverse, projection)
    # Rounding can make the residual of a perfect fit slightly negative
    residual = max(sum_of_squares - np.dot(projection, result), 0.0)
    sigma = np.sqrt(residual / n_pix)
    return result + fit_offset, sigma


@njit(cache=njit_caching, nogil=True)
def _fit_perturbation_loop_jit(
    start, radius, wave_number, solving_matrix, solving_vector, npar, step=1e-3
):
    sigmin = 1e10
    fit_offset = np.zeros(npar)
    best_fit = np.full(npar, np.nan)
    range3 = [-1, 0, 1]
    range0 = [0]
    if npar > 3:
        zrange = range3
    else:
        zrange = range0
    if npar > 4:
        xrange = range3
        yrange = range3
    else:
        xrange = range0
        yrange = range0

    inverse = np.linalg.inv(np.dot(solving_matrix.T, solving_matrix))
    sigma, result = None, None
    for ix in xrange:
        fit_offset[4] = (start[0] + ix * step) * wave_number
        for iy in yrange:
            fit_offset[5] = (start[1] + iy * step) * wave_number
            for iz in zrange:
                fit_offset[3] = (start[2] + iz * step) * wave_number
                for ia in range3:
                    fit_offset[1] = ia * step / radius * wave_number
                    for ib in range3:
                        fit_offset[2] = ib * step / radius * wave_number
                        result, sigma = _perturbed_fit_jit(
                            solving_matrix, inverse, solving_vector, fit_offset
                        )
                        if sigma < sigmin:
                            sigmin = sigma
                            best_fit = result
    return sigmin, best_fit


def _clic_full_phase_fitting(
    npar, frequency, diameter, blockage, focus, defocus, phase, uaxis, vaxis
):
    # Astigmatism angle is fitted if npar = 8
    astangle = np.pi
    wave_number = frequency * 2.0 * np.pi / clight
    radius = diameter / 2
    start = np.zeros(3)

    full_matrix, full_vector, sel = _build_astigmatism_matrix(
        phase, uaxis, vaxis, focus, defocus, diameter, blockage, npar, astangle
    )
    solving_matrix = full_matrix[sel, :]
    solving_vector = full_vector[sel]

    # for zvar in np.linspace(-2e-3, 2e-3, 10):
    #     phase_pars = [zvar, 0, 0, 0, 0, 0, 0, 0]
    #     phase_model = _clic_phase_model(full_matrix, phase_pars)
    #     plt.imshow(phase_model)
    #     plt.title(f'zvar = {zvar}')
    #     plt.show()

    sigmin, best_fit = _fit_perturbation_loop_jit(
        start, radius, wave_number, solving_matrix, solving_vector, npar
    )
    phase_model = _clic_phase_model(full_matrix, best_fit)

    if npar < 4:
        best_fit[3] = start[2] * wave_number
    if npar < 5:
        best_fit[4] = start[0] * wave_number
        best_fit[5] = start[1] * wave_number
    if npar < 7:
        best_fit[6] = 0
        best_fit[7] = 0
    if npar == 7:
        best_fit[7] = np.sin(2 * astangle) * best_fit[6]
        best_fit[6] = np.cos(2 * astangle) * best_fit[6]
    return best_fit, phase_model


def _clic_phase_model(matrix, best_fit):
    flat_shape = (matrix.shape[0] * matrix.shape[1], matrix.shape[2])
    flat_matrix = np.reshape(matrix, flat_shape)
    flat_phase_model = np.dot(flat_matrix, best_fit)
    phase_model = np.reshape(flat_phase_model, (matrix.shape[0], matrix.shape[1]))
    return phase_model


def clic_like_phase_fitting(
    phase, freq_axis, telescope, focus_offset, uaxis, vaxis, label
):
    logger.info(f"{label}: Going into CLIC code")
    phase_i = phase[0, 0, 0, ...]
    freq = freq_axis[0]

    best_fit, phase_model = _clic_full_phase_fitting(
        8,
        freq,
        telescope.diameter,
        telescope.inner_radial_limit,
        telescope.focus,
        focus_offset,
        phase_i,
        uaxis,
        vaxis,
    )
    phase[0, 0, 0, ...] = phase_wrapping(phase[0, 0, 0, ...] - phase_model)

    # fig, axes = create_figure_and_axes(None, [1, 2])
    # plot_map_simple(phase[0, 0, 0, ...], fig, axes[0], 'observed', uaxis, vaxis)
    # plot_map_simple(phase_model, fig, axes[1], 'model', uaxis, vaxis)
    # plt.show()

    return phase, best_fit


@njit(cache=njit_caching, nogil=True)
def phase_wrapping_jit(phase):
    """
    Wraps phase to the -pi to pi interval
    Args:
        phase: phase to be wrapped

    Returns:
    Phase wrapped to the -pi to pi interval
    """
    return (phase + np.pi) % (2 * np.pi) - np.pi
