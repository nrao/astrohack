from datetime import UTC, datetime

import numpy as np
import toolviper.utils.logger as logger
import xarray as xr
import zarr
from astropy.time import Time

from astrohack.antenna.telescope import get_proper_telescope
from astrohack.utils.constants import clight
from astrohack.utils.text import create_dataset_label
from astrohack.utils.zernike_beam import (
    ZernikeNormalEquations,
    add_aperture_phase,
    n_zernike_terms,
    parallel_hand_centres,
)

COEFFICIENTS = "ZERNIKE_POLYNOMIAL_COEFFICIENTS"
STANDARD_ERROR = "COEFFICIENT_STANDARD_ERROR"
ANTENNA_SCATTER = "COEFFICIENT_ANTENNA_SCATTER"

CENTRE_TOLERANCE = 1e-4  # lambda / diameter
MAX_ERROR_RATIO = 3
MAX_ROW_ERROR_RATIO = 4
COMA_ALONG_ELEVATION = 7  # OSA/ANSI index

METHOD = (
    "Weighted linear least squares fit to the raw samples of the holography, without a grid, with the exact transform "
    "of each term on the disc of radius dish_diameter / 2 at the wavelength of each group of channels, averaged over "
    "the motion of the beam during each time sample. The frequency is "
    "the weighted mean of the data. Each map of an antenna has one pointing offset for all windows, which puts the mean "
    "of the centres of the parallel hands at l = m = 0. "
    "Then C_j := (pi C_0)^-1 C_j."
)
ORDER_RULE = (
    "Highest radial order for which the condition number of the fit is at most {max_condition:g}, in the median over "
    "the antennas. Terms of a higher order are 0. An antenna whose samples do not support this order is left out at "
    "this frequency, and so is one whose standard error is more than {max_error_ratio:g} times the median over the "
    "antennas. A frequency is left out if the median error of its antennas is more than {max_row_error_ratio:g} times "
    "the median over the frequencies, or if its order is more than 1 below the order at a lower frequency. These rules "
    "apply to each holography, and the model of an antenna is the mean over the holographies."
)
ELEVATION_RULE = (
    "The illumination of each antenna at the elevation E0 of the centre of its raster is multiplied by "
    "exp(2 pi i / lambda s (cos E - cos E0) Z_7), with s = {elevation_coma:g} mm and the normalized coma Z_7, and "
    "fitted again with the same terms, with the mean of the centres of the parallel hands at l = m = 0. The standard "
    "errors are those of the fit at E0, without the error of s."
)
MAX_RADIUS_RULE = (
    "Smallest product of the radius and the frequency in GHz. The radius is the smallest of -P1(l), P99(l), -P1(m) "
    "and P99(m) over the samples of each antenna, with the percentiles P1 and P99."
)


def process_beam_model_chunk(beam_model_params):
    """
    Build the normal equations of the beam fits of all DDIs of one antenna
    Args:
        beam_model_params: Parameter dictionary of the chunk

    Returns:
        Dictionary with the name of the antenna, the pointing offset of each map, the radius of its samples and the frequency and
        normal equations of each frequency row, or None if no DDI has usable data
    """
    ant_key = beam_model_params["this_ant"]
    ant_xdt = beam_model_params["xdt_data"]
    user_ddi = beam_model_params["ddi"]
    max_condition = beam_model_params["max_condition"]
    if not isinstance(user_ddi, (list, np.ndarray)):
        user_ddi = [user_ddi]
    ddi_keys = [
        key for key in ant_xdt.children if "all" in user_ddi or int(key[4:]) in user_ddi
    ]
    if len(ddi_keys) == 0:
        return None

    general = next(iter(ant_xdt[ddi_keys[0]].children.values())).attrs["summary"][
        "general"
    ]
    telescope = get_proper_telescope(general["telescope name"], general["antenna name"])
    diameter = telescope.diameter
    chan_group = beam_model_params["chan_group"]
    order = beam_model_params["max_radial_order"]
    centres = {}
    for map_key in sorted({name for key in ddi_keys for name in ant_xdt[key].children}):
        centre = _find_centre(
            [
                _read_window(ant_xdt[key], chan_group, {map_key: 0.0})
                for key in ddi_keys
                if map_key in ant_xdt[key].children
            ],
            diameter,
            order,
            max_condition,
        )
        if centre is None:
            logger.warning(
                f"{create_dataset_label(ant_key, None)} has no usable beam in {map_key}, skipping it"
            )
        else:
            centres[map_key] = centre
    windows = {
        key: _read_window(ant_xdt[key], chan_group, centres)
        for key in ddi_keys
        if centres.keys() & ant_xdt[key].children.keys()
    }
    if len(windows) == 0:
        return None

    lm = np.concatenate([window["lm"] for window in windows.values()])
    low, high = np.percentile(lm, [1, 99], axis=0)
    return {
        "antenna": general["antenna name"],
        "telescope": general["telescope name"],
        "antenna type": telescope.name,
        "start time": general["start time"],
        "source": general["source"],
        "elevation": general["az el info"]["center"][1],
        "diameter": diameter,
        "pol": next(iter(windows.values()))["pol"],
        "centres": list(centres.values()),
        "radius": float(min(*-low, *high)),
        "row width": beam_model_params["row_width"]
        or max(window["width"] for window in windows.values()),
        "fits": {
            (key, i_row): (
                _mean_frequency(row["freq"], row["weight"]),
                _normal_equations(row, np.zeros(2), diameter, order),
            )
            for key, window in windows.items()
            for i_row, row in _frequency_rows(window, beam_model_params["row_width"])
        },
    }


def _read_window(ddi_xdt, chan_group, centres=None):
    """Samples of the maps of one DDI, averaged over groups of channels. With centres, the pointing offset of each map, the
    maps without one are left out"""
    if centres is None:
        centres = dict.fromkeys(ddi_xdt.children, 0.0)
    lm, motion, vis, weight, chan_weight = [], [], [], [], 0.0
    for map_key in sorted(centres.keys() & ddi_xdt.children.keys()):
        map_xdt = ddi_xdt[map_key]
        pol = (
            ["RR", "RL", "LR", "LL"]
            if "RR" in map_xdt.pol.values
            else ["XX", "XY", "YX", "YY"]
        )
        map_xds = map_xdt.dataset.sel(pol=pol)
        map_weight = np.where(
            np.isfinite(map_xds.VIS.values), map_xds.WEIGHT.values, 0.0
        )
        map_vis = np.where(map_weight > 0, map_xds.VIS.values, 0.0)
        first = np.arange(0, map_weight.shape[1], chan_group)
        group_weight = np.add.reduceat(map_weight, first, axis=1)
        group_vis = np.add.reduceat(map_weight * map_vis, first, axis=1)
        lm.append(map_xds.DIRECTIONAL_COSINES.values - centres[map_key])
        motion.append(
            map_xds.BEAM_MOTION.values
            if "BEAM_MOTION" in map_xds
            else np.zeros_like(lm[-1])
        )
        vis.append(group_vis / np.where(group_weight > 0, group_weight, 1.0))
        weight.append(group_weight)
        chan_weight += map_weight.sum(axis=(0, 2))
        chan = map_xds.chan.values
    return {
        "pol": pol,
        "lm": np.concatenate(lm),
        "motion": np.concatenate(motion),
        "vis": np.concatenate(vis),
        "weight": np.concatenate(weight),
        "freq": np.array(
            [
                _mean_frequency(
                    chan[i : i + chan_group], chan_weight[i : i + chan_group]
                )
                for i in first
            ]
        ),
        "offset": np.array([chan[i : i + chan_group].mean() for i in first])
        - chan.min(),
        "width": float(np.ptp(chan)),
    }


def _mean_frequency(freq, weight):
    """Mean frequency of the data, or of the channels if there are no data"""
    weight = weight if weight.ndim == 1 else weight.sum(axis=(0, 2))
    return float(np.average(freq, weights=weight if weight.any() else None))


def _frequency_rows(window, row_width):
    """Number and data of each frequency row of the models in a DDI"""
    if row_width is None:
        return [(0, window)]
    i_row = (window["offset"] // row_width).astype(int)
    return [
        (
            int(i),
            window
            | {key: window[key][:, i_row == i] for key in ("vis", "weight")}
            | {"freq": window["freq"][i_row == i]},
        )
        for i in np.unique(i_row)
    ]


def _normal_equations(window, centre, diameter, order):
    equations = ZernikeNormalEquations(order)
    for i_chan, freq in enumerate(window["freq"]):
        scale = freq * diameter / clight
        equations.add(
            *((window["lm"] - centre) * scale).T,
            window["vis"][:, i_chan],
            window["weight"][:, i_chan],
            window["motion"] * scale,
        )
    return equations


def _find_centre(windows, diameter, max_order, max_condition, max_iterations=10):
    """Pointing offset of a map in radians: the median over its DDIs of the mean centre of the parallel hands"""
    centre = np.zeros(2)
    for _ in range(max_iterations):
        steps = []
        for window in windows:
            equations = _normal_equations(window, centre, diameter, max_order)
            order = equations.usable_order(max_condition)
            if order >= 2:
                hands = parallel_hand_centres(equations.solve(order)[0])
                steps.append(hands.mean(axis=0) * clight / window["freq"].mean())
        if len(steps) == 0:
            return None
        step = np.median(steps, axis=0) / diameter
        centre = centre + step
        max_freq = max(window["freq"].mean() for window in windows)
        if np.hypot(*step) * max_freq * diameter / clight < CENTRE_TOLERANCE:
            return centre
    return None


def _solve_rows(antenna_fits, max_condition, n_term):
    """Coefficients of the antennas of one holography, with a common radial order for each frequency row"""
    rows, frequency_rows = [], {}
    for fit in antenna_fits:
        for row, (freq, equation) in fit["fits"].items():
            frequency_rows.setdefault(row, {})[fit["antenna"]] = freq, equation
    for antenna_equations in sorted(
        frequency_rows.values(), key=lambda row: min(freq for freq, _ in row.values())
    ):
        equations = {ant: eq for ant, (_, eq) in antenna_equations.items()}
        orders = {ant: eq.usable_order(max_condition) for ant, eq in equations.items()}
        with_data = [order for order in orders.values() if order >= 0]
        order = int(np.median(with_data)) if with_data else -1
        used = [ant for ant, ant_order in orders.items() if ant_order >= order]
        freq = np.median([antenna_equations[ant][0] for ant in used])
        if order < 2:
            logger.warning(f"No usable beam at {freq / 1e6:.0f} MHz, leaving it out")
            continue
        if len(used) < len(orders):
            logger.warning(
                f"{freq / 1e6:.0f} MHz: leaving out {', '.join(sorted(set(orders) - set(used)))}, the samples do not "
                f"support radial order {order}"
            )
        values, errors = (
            np.array(
                [
                    np.pad(part.reshape(4, -1), ((0, 0), (0, n_term - part.shape[-1])))
                    for part in parts
                ]
            )
            for parts in zip(
                *[equations[ant].solve(order) for ant in used], strict=True
            )
        )
        total_error = np.linalg.norm(errors, axis=(1, 2))
        good = total_error <= MAX_ERROR_RATIO * np.median(total_error)
        if not good.all():
            noisy = [
                ant for ant, is_good in zip(used, good, strict=True) if not is_good
            ]
            logger.warning(
                f"{freq / 1e6:.0f} MHz: leaving out {', '.join(sorted(noisy))}, the errors are more than "
                f"{MAX_ERROR_RATIO} times the median"
            )
            used = [ant for ant in used if ant not in noisy]
            values, errors = values[good], errors[good]
            freq = np.median([antenna_equations[ant][0] for ant in used])
        rows.append((freq, order, used, values, errors, np.median(total_error[good])))

    max_error = MAX_ROW_ERROR_RATIO * np.median([row[-1] for row in rows] or [0])
    good_rows = []
    highest_order = 0
    for freq, order, used, values, errors, row_error in rows:
        if row_error > max_error:
            logger.warning(
                f"Leaving out {freq / 1e6:.0f} MHz, the errors are more than {MAX_ROW_ERROR_RATIO} times the median over "
                "the frequencies"
            )
            continue
        # A map covers more wavelengths per diameter at a higher frequency, so a lower order means lost samples
        if order < highest_order - 1:
            logger.warning(
                f"Leaving out {freq / 1e6:.0f} MHz, the samples support only radial order {order}, but order "
                f"{highest_order} at a lower frequency"
            )
            continue
        highest_order = max(highest_order, order)
        good_rows.append(
            {
                "frequency": freq,
                "order": order,
                "antennas": {
                    ant: (value, error)
                    for ant, value, error in zip(used, values, errors, strict=True)
                },
            }
        )
    return good_rows


def _merge_rows(holography_rows, row_width):
    """Mean of each antenna over the holographies, for the rows that are less than half a row apart"""
    groups = []
    for i_holog, row in sorted(
        ((i, row) for i, rows in enumerate(holography_rows) for row in rows),
        key=lambda item: item[1]["frequency"],
    ):
        if (
            len(groups) == 0
            or i_holog in groups[-1]
            or row["frequency"] - next(iter(groups[-1].values()))["frequency"]
            > row_width / 2
        ):
            groups.append({})
        groups[-1][i_holog] = row

    merged = []
    for group in groups:
        fits = {}
        for row in group.values():
            for ant, fit in row["antennas"].items():
                fits.setdefault(ant, []).append(fit)
        antennas = {}
        for ant in sorted(fits):
            values, errors = (np.array(part) for part in zip(*fits[ant], strict=True))
            antennas[ant] = (
                values.mean(axis=0),
                np.sqrt(np.sum(errors**2, axis=0)) / len(errors),
            )
        merged.append(
            {
                "frequency": np.mean([row["frequency"] for row in group.values()]),
                "order": max(row["order"] for row in group.values()),
                "antennas": antennas,
            }
        )
    return merged


def create_beam_models(holography_fits, beam_model_params, creator):
    """
    Solve the fits of each holography, and average them over the holographies and then over the antennas
    Args:
        holography_fits: Results of process_beam_model_chunk, a list for each holography
        beam_model_params: Parameters of beam_model
        creator: Name and version of the software

    Returns:
        Dictionary of antenna response model datasets by node name, first the mean model of each type of antenna
    """
    max_condition = beam_model_params["max_condition"]
    n_term = n_zernike_terms(beam_model_params["max_radial_order"])
    holography_rows = [
        _solve_rows(fits, max_condition, n_term) for fits in holography_fits
    ]
    elevations = None
    if beam_model_params["elevation_coma"] is not None:
        elevations = np.radians(sorted(beam_model_params["elevations"]))
        for fits, rows in zip(holography_fits, holography_rows, strict=True):
            _add_elevations(rows, fits, elevations, beam_model_params["elevation_coma"])
    row_width = min(fit["row width"] for fits in holography_fits for fit in fits)
    first = holography_fits[0][0]
    holography_fits = [
        [fit for fit in fits if any(fit["antenna"] in row["antennas"] for row in rows)]
        for fits, rows in zip(holography_fits, holography_rows, strict=True)
    ]
    antenna_types = {
        fit["antenna"]: fit["antenna type"] for fits in holography_fits for fit in fits
    }
    mean_rows, antenna_rows = {}, {}
    for row in _merge_rows(holography_rows, row_width):
        common = {"frequency": row["frequency"], "order": row["order"]}
        for antenna_type in sorted(set(antenna_types.values())):
            of_type = {
                ant: fit
                for ant, fit in row["antennas"].items()
                if antenna_types[ant] == antenna_type
            }
            if not of_type:
                continue
            values, errors = (
                np.array(part) for part in zip(*of_type.values(), strict=True)
            )
            n_ant = len(values)
            deviation = np.abs(values - values.mean(axis=0)) ** 2
            mean_rows.setdefault(antenna_type, []).append(
                common
                | {
                    "antennas": list(of_type),
                    COEFFICIENTS: values.mean(axis=0),
                    STANDARD_ERROR: np.sqrt(np.sum(errors**2, axis=0)) / n_ant,
                    ANTENNA_SCATTER: np.sqrt(deviation.sum(axis=0) / max(n_ant - 1, 1)),
                }
            )
        for ant, (value, error) in row["antennas"].items():
            antenna_rows.setdefault(ant, []).append(
                common | {COEFFICIENTS: value, STANDARD_ERROR: error}
            )
    if len(mean_rows) == 0:
        return {}

    label = beam_model_params["label"]
    if label is None:
        label = str(Time(first["start time"], format="mjd").datetime.year)
    band = beam_model_params["band"]
    prefix = "_".join(
        part.lower() for part in (first["telescope"], band, "holography", label) if part
    )
    arguments = (holography_fits, band, label, elevations, beam_model_params, creator)
    antennas = sorted(antenna_rows)
    models = {}
    for antenna_type, rows in mean_rows.items():
        name, kind = f"{prefix}_mean", ""
        if len(mean_rows) > 1:
            kind = antenna_type.split()[-1] + " "
            name = f"{prefix}_{kind.strip().lower()}_mean"
        of_type = [ant for ant in antennas if antenna_types[ant] == antenna_type]
        models[name] = _create_dataset(
            rows, of_type, f"Mean over {len(of_type)} {kind}antennas", *arguments
        )
    if beam_model_params["antenna_models"]:
        for ant in antennas:
            models[f"{prefix}_{ant}"] = _create_dataset(
                antenna_rows[ant], [ant], f"Antenna {ant}", *arguments
            )
    return models


def _add_elevations(rows, fits, elevations, elevation_coma):
    """Replace the coefficients of each antenna by those at each elevation [elevation, 4, term]"""
    raster_elevation = {fit["antenna"]: fit["elevation"] for fit in fits}
    for row in rows:
        phase = 2 * np.pi * row["frequency"] / clight * elevation_coma * 1e-3
        for ant, (value, error) in row["antennas"].items():
            jones = value.reshape(2, 2, -1)
            change = np.cos(elevations) - np.cos(raster_elevation[ant])
            values = [
                add_aperture_phase(jones, COMA_ALONG_ELEVATION, phase * step)
                for step in change
            ]
            row["antennas"][ant] = (
                np.reshape(values, (len(elevations), *value.shape)),
                np.repeat(error[None], len(elevations), axis=0),
            )


def _create_dataset(
    rows,
    antennas,
    description,
    holography_fits,
    band,
    label,
    elevations,
    beam_model_params,
    creator,
):
    """Antenna response model dataset of the rows, one for each frequency"""
    from xradio.antenna_response_model import ZernikePolynomialCoefficientsXds
    from xradio.antenna_response_model.schema import ZPC_SCHEMA_VERSION

    holographies = [
        [fit for fit in fits if fit["antenna"] in antennas] for fits in holography_fits
    ]
    holographies = [fits for fits in holographies if fits]
    first = holographies[0][0]
    sources = dict.fromkeys(fits[0]["source"] for fits in holographies)
    frequency = np.array([row["frequency"] for row in rows])
    max_radius = (
        min(fit["radius"] for fits in holographies for fit in fits) * frequency[0] / 1e9
    )
    provenance = {
        "source": f"Holography of {' and '.join(sources)}, {label}",
        "method": METHOD,
        "radial_order": [row["order"] for row in rows],
        "radial_order_rule": ORDER_RULE.format(
            max_condition=beam_model_params["max_condition"],
            max_error_ratio=MAX_ERROR_RATIO,
            max_row_error_ratio=MAX_ROW_ERROR_RATIO,
        ),
        "max_radius_rule": MAX_RADIUS_RULE,
        "holographies": [
            {
                "source": fits[0]["source"],
                "start_time_mjd": float(fits[0]["start time"]),
                "elevation_deg": float(np.degrees(fits[0]["elevation"])),
                "pointing_offset_arcmin": {
                    fit["antenna"]: np.degrees(60 * np.array(fit["centres"])).tolist()
                    for fit in fits
                },
            }
            for fits in holographies
        ],
    }
    if "antennas" in rows[0]:
        provenance["antennas_of_each_frequency"] = [row["antennas"] for row in rows]
    coefficients, *deviations = (
        np.array([row[name] for row in rows])
        for name in (COEFFICIENTS, STANDARD_ERROR, ANTENNA_SCATTER)
        if name in rows[0]
    )
    radius = np.full(frequency.size, first["diameter"] / 2)
    if elevations is not None:
        provenance["elevation_rule"] = ELEVATION_RULE.format(
            elevation_coma=beam_model_params["elevation_coma"]
        )
        coefficients = np.moveaxis(coefficients, 1, 0)
        deviations = [np.moveaxis(values, 1, 0) for values in deviations]
        radius = np.tile(radius, (len(elevations), 1))
    model_xds = ZernikePolynomialCoefficientsXds(
        frequency=frequency,
        polarization=first["pol"],
        coefficient=np.arange(coefficients.shape[-1]),
        ZERNIKE_POLYNOMIAL_COEFFICIENTS=coefficients,
        ZERNIKE_RADIUS=radius,
        elevation=elevations,
        schema_version=ZPC_SCHEMA_VERSION,
        telescope_name=first["telescope"],
        creator=creator,
        data_groups={
            "base": {
                "coefficients": COEFFICIENTS,
                "zernike_radius": "ZERNIKE_RADIUS",
                "description": f"{description}, Zernike fit to holography",
                "date": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3],
            }
        },
        normalization="jones_beam_center",
        dish_diameter=_quantity(first["diameter"], "m"),
        max_radius_1ghz=_quantity(max_radius, "rad"),
        antenna_names=antennas,
        band=band,
        model_method="holography",
        provenance=provenance,
    )
    for name, values in zip(
        (STANDARD_ERROR, ANTENNA_SCATTER)[: len(deviations)], deviations, strict=True
    ):
        model_xds[name] = (model_xds[COEFFICIENTS].dims, values)
    return model_xds


def _quantity(value, units):
    return {
        "data": float(value),
        "dims": [],
        "attrs": {"units": units, "type": "quantity"},
    }


def write_antenna_response_models(models, arm_name, append):
    """
    Check the models and write them to an antenna response model store
    Args:
        models: Dictionary of datasets by node name
        arm_name: Name of the .arm.zarr store
        append: Add the models to an existing store, whose models and default model are kept

    Returns:
        The store, opened lazily
    """
    from xradio.antenna_response_model import check_arm, open_antenna_response_model

    present, default_node = {}, next(iter(models))
    if append:
        arm_xdt = open_antenna_response_model(arm_name)
        present = {name: node.to_dataset() for name, node in arm_xdt.children.items()}
        default_node = arm_xdt.attrs["default_node"]
        repeated = sorted(set(present) & set(models))
        if repeated:
            raise ValueError(f"{arm_name} already has the models {', '.join(repeated)}")

    arm_xdt = xr.DataTree.from_dict(
        {f"/{name}": model for name, model in (present | models).items()}
    )
    arm_xdt.attrs["default_node"] = default_node
    check_arm(arm_xdt).expect()

    if not append:
        xr.DataTree(xr.Dataset(attrs=arm_xdt.attrs)).to_zarr(
            arm_name, mode="w-", zarr_format=3, consolidated=False
        )
    for name, model in models.items():
        encoding = {
            variable: {"chunks": model[variable].shape}
            | ({"_FillValue": None} if model[variable].dtype.kind == "f" else {})
            for variable in model.variables
        }
        model.to_zarr(
            arm_name,
            group=name,
            mode="w-",
            zarr_format=3,
            encoding=encoding,
            consolidated=False,
        )
    zarr.consolidate_metadata(arm_name)
    stored = open_antenna_response_model(arm_name)
    check_arm(stored).expect()
    return stored
