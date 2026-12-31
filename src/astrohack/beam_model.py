import toolviper.utils.logger as logger
import toolviper.utils.parameter
import xarray as xr

from astrohack.core.beam_model import (
    create_beam_models,
    process_beam_model_chunk,
    write_antenna_response_models,
)
from astrohack.io.dio import open_holog
from astrohack.utils.file import overwrite_file
from astrohack.utils.graph import create_and_execute_graph_from_dict
from astrohack.utils.text import get_default_file_name


@toolviper.utils.parameter.validate()
def beam_model(
    holog_name: str | list[str],
    arm_name: str | None = None,
    ant: str | list[str] = "all",
    ddi: int | list[int] | str = "all",
    max_radial_order: int = 10,
    max_condition: float | int = 50.0,
    chan_group: int = 4,
    row_width: float | int | None = None,
    band: str | None = None,
    label: str | None = None,
    antenna_models: bool = True,
    elevation_coma: float | int | None = None,
    elevations: list[float] | tuple[float, ...] = (20, 35, 50, 65, 80),
    parallel: bool = False,
    overwrite: bool = False,
    append: bool = False,
) -> xr.DataTree | None:
    """Fit Zernike models of the full Jones beam to holography data and write them as antenna response models

    :param holog_name: Name of the input *<holog_name>.holog.zarr* file, or a list of files whose fits are averaged for \
    each antenna. All four correlations are needed.
    :type holog_name: str or list

    :param arm_name: Name of the output store, defaults to the base name of the first input with the extension *.arm.zarr*.
    :type arm_name: str, optional

    :param ant: Antennas to fit, defaults to all mapping antennas.
    :type ant: list or str, optional

    :param ddi: DDIs to fit, defaults to all DDIs.
    :type ddi: list or int, optional

    :param max_radial_order: Highest radial order of the Zernike polynomials. A DDI gets a lower order if its samples do \
    not reach far enough from the beam centre, see max_condition. Defaults to 10.
    :type max_radial_order: int, optional

    :param max_condition: Largest condition number of a fit, defaults to 50.
    :type max_condition: float, optional

    :param chan_group: Number of channels to average before the fit, defaults to 4.
    :type chan_group: int, optional

    :param row_width: Width in Hz of the frequency rows of the models, defaults to one row for each DDI. A row has at \
    least one group of channels, and its frequency is the weighted mean of its data.
    :type row_width: float, optional

    :param band: Receiver band, for example S, for the attributes and the names of the models.
    :type band: str, optional

    :param label: Label in the names of the models, defaults to the year of the observation.
    :type label: str, optional

    :param antenna_models: Write the model of each antenna besides the mean over the antennas, defaults to True.
    :type antenna_models: bool, optional

    :param elevation_coma: Change of the coma along elevation with the cosine of the elevation, as rms path over the \
    aperture in mm. With it the models have an elevation axis. Defaults to None, for models without this axis.
    :type elevation_coma: float, optional

    :param elevations: Elevations of the models in degrees, only used with elevation_coma. Defaults to 20, 35, 50, 65 \
    and 80.
    :type elevations: list, optional

    :param parallel: Run in parallel, defaults to False.
    :type parallel: bool, optional

    :param overwrite: Overwrite the output store, defaults to False.
    :type overwrite: bool, optional

    :param append: Add the models to an existing store and keep its models and its default model, defaults to False. \
    append and overwrite cannot both be True.
    :type append: bool, optional

    :return: The antenna response model store, or None if there is nothing to fit
    :rtype: xarray.DataTree

    .. _Description:
    **beam_model**

    The coefficients of the illumination of the aperture are fitted to the samples of the holography on the sky, with \
    the exact Fourier transform of each polynomial. No grid and no aperture mask are used, so the model gives the \
    measured beam with the shadows of the subreflector and its legs. The frame, the basis and the normalization \
    J(0)^-1 J(l, m) are those of XRADIO's antenna response models, which XRADIO must support.

    The first model of a new store is the mean over the antennas. COEFFICIENT_STANDARD_ERROR holds the errors of the \
    fit and COEFFICIENT_ANTENNA_SCATTER the standard deviation over the antennas.

    With elevation_coma the illumination of each antenna is moved from the elevation of its raster to each of the \
    elevations before the mean over the holographies. At S band the VLA has a coma of 1.29 mm times the cosine of the \
    elevation, from holographies at 24 to 69 degrees.

    **Example Usage**

    .. parsed-literal::
        from astrohack.beam_model import beam_model

        beam_model("vla_s_band.holog.zarr", band="S", label="2015", parallel=True)
    """
    if append and overwrite:
        raise RuntimeError("Append and overwrite cannot be both set to True.")

    holog_names = [holog_name] if isinstance(holog_name, str) else holog_name
    arm_name = get_default_file_name(holog_names[0], ".arm.zarr", arm_name)
    beam_model_params = locals()

    if not append:
        overwrite_file(arm_name, overwrite)

    holography_fits = []
    for name in holog_names:
        _, antenna_fits = create_and_execute_graph_from_dict(
            looping_dict=open_holog(name),
            chunk_function=process_beam_model_chunk,
            param_dict=beam_model_params,
            key_order=["ant"],
            fetch_returns=True,
        )
        holography_fits.append([fit for fit in antenna_fits or [] if fit is not None])
    holography_fits = [fits for fits in holography_fits if fits]
    if len(holography_fits) == 0:
        return None

    from astrohack import __version__

    creator = {"software_name": "astrohack", "version": __version__}
    models = create_beam_models(holography_fits, beam_model_params, creator)
    if len(models) == 0:
        logger.warning("No frequency has a usable beam, no store was written")
        return None
    return write_antenna_response_models(models, arm_name, append)
