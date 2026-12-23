import numpy as np

from astrohack.antenna.telescope import get_proper_telescope
from astrohack.utils import phase_fitting
from astrohack.utils.constants import clight

POL_AXIS = ["RR", "RL", "LR", "LL"]


def test_fit_of_several_maps_and_channels(monkeypatch):
    """Two maps with two channels each: every parallel hand gets back its own phase and pointing offsets."""
    telescope = get_proper_telescope("EVLA", "ea01")
    freq_axis = np.array([14.0e9, 14.1e9])
    u_axis = np.linspace(-12.0, 12.0, 13)
    v_axis = -u_axis

    # Phase offset and pointing offsets [deg] of each map, channel and polarization
    truth = np.empty((2, 2, 4, 3))
    for i_map, i_chan, i_pol in np.ndindex(truth.shape[:3]):
        truth[i_map, i_chan, i_pol] = (
            5.0 * (i_map + 1) - i_pol,
            1.0e-3 * (i_chan + 1),
            -1.0e-3 * (i_map + 0.5 * i_pol),
        )
    phase = np.empty((2, 2, 4, u_axis.size, v_axis.size))
    for plane in np.ndindex(phase.shape[:3]):
        parameters = np.zeros(phase_fitting.NPAR)
        parameters[:3] = truth[plane]
        phase[plane] = phase_fitting.create_phase_model(
            parameters, clight / freq_axis[0], telescope, u_axis, v_axis
        )

    def fit():
        return phase_fitting.aips_like_phase_fitting(
            np.ones_like(phase),
            phase,
            POL_AXIS,
            freq_axis,
            telescope,
            u_axis,
            v_axis,
            [True, False, False, False, False],
            "test",
        )

    # numba does not check the bounds of an array. The functions run as Python first, where an index beyond the
    # polarizations raises an error, and compiled only after that.
    with monkeypatch.context() as patch:
        for name in ("_build_design_matrix_block", "_correct_phase_block"):
            patch.setattr(phase_fitting, name, getattr(phase_fitting, name).py_func)
        solutions = [fit()]
    solutions.append(fit())

    for corrected_phase, results in solutions:
        for i_map, i_chan, i_pol in np.ndindex(truth.shape[:3]):
            plane = corrected_phase[i_map, i_chan, i_pol]
            if POL_AXIS[i_pol] in ("RR", "LL"):
                fitted = results[f"map_{i_map}"][freq_axis[i_chan]][POL_AXIS[i_pol]]
                np.testing.assert_allclose(
                    [fitted[key]["value"] for key in phase_fitting.aips_par_names[:3]],
                    truth[i_map, i_chan, i_pol],
                    rtol=0,
                    atol=1e-10,
                )
                np.testing.assert_allclose(plane, 0, atol=1e-10)
            else:
                np.testing.assert_array_equal(plane, phase[i_map, i_chan, i_pol])
