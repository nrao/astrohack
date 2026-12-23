"""The perturbation phase fit of holog against its least squares solution."""

import numpy as np
import pytest

from astrohack.antenna.telescope import get_proper_telescope
from astrohack.utils.constants import clight
from astrohack.utils.phase_fitting import (
    aips_like_phase_fitting,
    aips_par_names,
    create_phase_model,
)

FREQ = np.array([14.0e9])
WAVELENGTH = clight / FREQ[0]
VLA = get_proper_telescope("EVLA", "ea01")
# A beam of 28 cells of 0.85 lambda/D, padded to 256 cells
N_BEAM, N_APERTURE = 28, 256
AXIS = (np.arange(N_APERTURE) - N_APERTURE // 2) * VLA.diameter / 0.85 / N_APERTURE
RADIUS = np.hypot(*np.meshgrid(AXIS, AXIS, indexing="ij"))
ON_DISH = (RADIUS >= VLA.inner_radial_limit) & (RADIUS <= VLA.diameter / 2)
AMPLITUDE = np.clip(1 - 0.6 * (RADIUS / VLA.diameter * 2) ** 2, 0.1, None)
# Phase offset [deg], pointing offsets [deg], focus offsets [mm], no subreflector tilt and no Cassegrain offset
TRUTH = np.array([10.0, 0.002, -0.001, 1.5, -2.0, 0.8, 0.0, 0.0, 0.0, 0.0])
PHASE = create_phase_model(TRUTH.copy(), WAVELENGTH, VLA, AXIS, AXIS)


def _fit(amplitude, phase, control, **kwargs):
    """Returns the values and the errors of the ten parameters, and the corrected phase on the dish"""
    corrected_phase, results = aips_like_phase_fitting(
        amplitude[None, None, None],
        phase[None, None, None],
        ["I"],
        FREQ,
        VLA,
        AXIS,
        AXIS,
        control,
        "test",
        **kwargs,
    )
    fit = results["map_0"][FREQ[0]]["I"]
    values, errors = (
        np.array([fit[name][key] for name in aips_par_names])
        for key in ("value", "error")
    )
    return values, errors, corrected_phase[0, 0, 0][ON_DISH]


def test_fit_without_noise():
    """Test that the fit gives back the parameters of the model and removes its phase"""
    values, _, corrected_phase = _fit(
        AMPLITUDE, PHASE, [True, True, True, False, False]
    )
    np.testing.assert_allclose(values, TRUTH, rtol=1e-9)
    np.testing.assert_allclose(corrected_phase, 0, atol=1e-9)


@pytest.mark.parametrize(
    "tilt, cassegrain, separate",
    [
        (True, True, ["phase_offset", "z_focus_offset"]),
        (True, False, ["phase_offset", "z_focus_offset"]),
        (
            False,
            True,
            ["phase_offset", "x_focus_offset", "y_focus_offset", "z_focus_offset"],
        ),
    ],
)
def test_parameters_that_cannot_be_separated(tilt, cassegrain, separate):
    """Test that a tilt or a Cassegrain offset in the fit changes neither the corrected phase nor the other parameters"""
    values, errors, corrected_phase = _fit(
        AMPLITUDE, PHASE, [True, True, True, tilt, cassegrain]
    )
    np.testing.assert_allclose(corrected_phase, 0, atol=1e-4)
    separate = np.isin(aips_par_names, separate)
    np.testing.assert_allclose(values[separate], TRUTH[separate], rtol=1e-3)
    np.testing.assert_array_equal(np.isfinite(errors), separate)


def test_errors_are_the_scatter_of_the_values():
    """Test the errors with noise on the cells of the beam, which correlates the pixels of the padded aperture"""
    rng = np.random.default_rng(1)
    first = (N_APERTURE - N_BEAM) // 2
    on_beam = slice(first, first + N_BEAM)
    fits = []
    for _ in range(300):
        beam = np.zeros(PHASE.shape, dtype=complex)
        beam[on_beam, on_beam] = rng.normal(size=(N_BEAM, N_BEAM, 2)) @ [1, 1j]
        noise = 2e-3 * np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(beam)))
        aperture = AMPLITUDE * np.exp(1j * PHASE) + noise
        fits.append(
            _fit(
                np.abs(aperture),
                np.angle(aperture),
                [True, True, True, False, False],
                samples_per_pixel=(N_BEAM / N_APERTURE) ** 2,
            )[:2]
        )
    values, errors = np.moveaxis(np.array(fits), 1, 0)[..., :6]
    np.testing.assert_allclose(errors.mean(axis=0), values.std(axis=0), rtol=0.2)
