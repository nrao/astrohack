import os

import astropy
import numpy as np
import toolviper.utils.logger as logger
import xarray as xr
from numba import njit
from numba.core import types
from xradio._utils._casacore.backend import tables as ctables

from astrohack.antenna.telescope import get_proper_telescope
from astrohack.core.holog_obs_dict import HologObsDict
from astrohack.io.holog_mds import AstrohackHologFile
from astrohack.utils.algorithms import calculate_optimal_grid_parameters
from astrohack.utils.constants import clight, njit_caching, pol_str, twopi
from astrohack.utils.conversion import casa_time_to_mjd
from astrohack.utils.gridding import grid_1d_data
from astrohack.utils.imaging import calculate_parallactic_angle_chunk
from astrohack.utils.on_axis_normalization import (
    normalize_on_axis,
    read_on_axis_dwells,
)
from astrohack.utils.text import create_dataset_label, undscr
from astrohack.utils.tools import get_valid_state_ids


def extract_holog_preprocessing(extract_holog_params, pnt_mds):
    holog_obs_dict = extract_holog_params["holog_obs_dict"]

    # Get spectral windows
    ctb = ctables.table(
        os.path.join(extract_holog_params["ms_name"], "DATA_DESCRIPTION"),
        readonly=True,
        lockoptions={"option": "usernoread"},
        ack=False,
    )

    ddi_spw = ctb.getcol("SPECTRAL_WINDOW_ID")
    ddpol_indexol = ctb.getcol("POLARIZATION_ID")
    ctb.close()

    ant_names = pnt_mds.root.attrs["antenna_names"]
    ant_ids = pnt_mds.root.attrs["antenna_ids"]
    ant_stations = pnt_mds.root.attrs["antenna_stations"]

    # Create holog_obs_dict or modify user supplied holog_obs_dict.
    if holog_obs_dict is None:
        holog_obs_dict = HologObsDict.create_from_pointing_file(
            pnt_mds=pnt_mds,
            exclude_antennas=extract_holog_params["exclude_antennas"],
            baseline_average_distance=extract_holog_params["baseline_average_distance"],
            baseline_average_nearest=extract_holog_params["baseline_average_nearest"],
        )

    user_ddi_sel = extract_holog_params["ddi"]
    if isinstance(user_ddi_sel, int):
        user_ddi_sel = [user_ddi_sel]

    if user_ddi_sel != "all":
        holog_obs_dict.select("ddi", user_ddi_sel)

    user_ant_sel = extract_holog_params["ant"]
    if isinstance(user_ant_sel, int):
        user_ant_sel = [user_ant_sel]

    if user_ant_sel != "all":
        holog_obs_dict.select("antenna", user_ant_sel)

    ctb = ctables.table(
        os.path.join(extract_holog_params["ms_name"], "STATE"),
        readonly=True,
        lockoptions={"option": "usernoread"},
        ack=False,
    )
    # Scan intent (with subscan intent) is stored in the OBS_MODE column of the STATE sub-table.
    obs_modes = ctb.getcol("OBS_MODE").tolist()
    ctb.close()

    state_ids = get_valid_state_ids(obs_modes)
    boresight_state_ids = get_valid_state_ids(
        obs_modes, desired_intent="MAP_ANTENNA_SURFACE#REFERENCE", excluded_intents=()
    )

    spw_ctb = ctables.table(
        os.path.join(extract_holog_params["ms_name"], "SPECTRAL_WINDOW"),
        readonly=True,
        lockoptions={"option": "usernoread"},
        ack=False,
    )
    pol_ctb = ctables.table(
        os.path.join(extract_holog_params["ms_name"], "POLARIZATION"),
        readonly=True,
        lockoptions={"option": "usernoread"},
        ack=False,
    )

    # If we have an EVLA run from before 2023 the pointing table needs to be fixed.
    n_mapping = 0
    n_ref_ants = 0
    for ddi_key, ddi_dict in holog_obs_dict.items():
        n_map_ddi = 0
        for map_dict in ddi_dict.values():
            n_map_ddi += len(map_dict["ant"])
            for ant in map_dict["ant"].values():
                n_ref_ants += len(ant)
        n_mapping += n_map_ddi

    if n_mapping == 0:
        msg = "Data selection excludes all data, consider creating a customized holog_obs_dict with generate_holog_obs_dict"
        logger.error(msg)
        raise RuntimeError(msg)
    if n_ref_ants == 0:
        msg = "No reference antennas found for any of the DDIs"
        logger.error(msg)
        raise RuntimeError(msg)

    looping_dict = {}
    for ddi_key in holog_obs_dict.keys():
        ddi = int(ddi_key.replace("ddi_", ""))
        spw_setup_id = ddi_spw[ddi]
        pol_setup_id = ddpol_indexol[ddi]

        chan_freq = spw_ctb.getcol("CHAN_FREQ", startrow=spw_setup_id, nrow=1)[0, :]
        chan_width = spw_ctb.getcol("CHAN_WIDTH", startrow=spw_setup_id, nrow=1)[0, :]
        eff_bw = spw_ctb.getcol("EFFECTIVE_BW", startrow=spw_setup_id, nrow=1)[0, :]
        ref_freq = spw_ctb.getcol("REF_FREQUENCY", startrow=spw_setup_id, nrow=1)[0]
        total_bw = spw_ctb.getcol("TOTAL_BANDWIDTH", startrow=spw_setup_id, nrow=1)[0]
        chan_setup = {
            "chan_freq": chan_freq,
            "chan_width": chan_width,
            "eff_bw": eff_bw,
            "ref_freq": ref_freq,
            "total_bw": total_bw,
        }
        pol_setup = {
            "pol": pol_str[
                pol_ctb.getcol("CORR_TYPE", startrow=pol_setup_id, nrow=1)[0, :]
            ]
        }

        ddi_dict = {}
        for map_key, map_data in holog_obs_dict[ddi_key].items():
            scans = map_data["scans"]
            if len(scans) > 1:
                logger.info(
                    f"Pre-processing ddi: {ddi}, scans: [{scans[0]} ... {scans[-1]}]"
                )
            else:
                logger.info(f"Pre-processing ddi: {ddi}, scan: {scans}")

            if len(list(map_data["ant"].keys())) != 0:
                map_ant_list = []
                ref_ant_per_map_ant_list = []

                map_ant_name_list = []
                ref_ant_per_map_ant_name_list = []
                ref_ant_stations_list = []
                for map_ant_name, ref_ant_name_list in map_data["ant"].items():
                    ref_ant_ids = _convert_ant_name_to_id(
                        ref_ant_name_list,
                        ant_names,
                        ant_ids,
                    )

                    map_ant_id = _convert_ant_name_to_id(
                        map_ant_name, ant_names, ant_ids
                    )[0]

                    ref_ant_per_map_ant_list.append(ref_ant_ids)
                    map_ant_list.append(map_ant_id)

                    ref_ant_per_map_ant_name_list.append(
                        list(map_data["ant"][map_ant_name])
                    )
                    ref_ant_stations = _convert_ant_name_to_id(
                        ref_ant_name_list, ant_names, ant_stations
                    )
                    ref_ant_stations_list.append(ref_ant_stations)
                    map_ant_name_list.append(map_ant_name)

                map_dict = {
                    "ref_ant_per_map_ant_tuple": tuple(ref_ant_per_map_ant_list),
                    "map_ant_tuple": tuple(map_ant_list),
                    "ref_ant_per_map_ant_name_tuple": tuple(
                        ref_ant_per_map_ant_name_list
                    ),
                    "map_ant_name_tuple": tuple(map_ant_name_list),
                    "ant_stations": ant_stations,
                    "scans": scans,
                    "sel_state_ids": state_ids,
                    "boresight_state_ids": boresight_state_ids,
                    "ant_names": ant_names,
                    "chan_setup": chan_setup,
                    "pol_setup": pol_setup,
                }
                ddi_dict[map_key] = map_dict

            else:
                logger.warning(
                    f"{create_dataset_label(ddi_key, map_key)} has no holography data to extract."
                )
        looping_dict[ddi_key] = ddi_dict

    spw_ctb.close()
    pol_ctb.close()

    return looping_dict, holog_obs_dict


def process_extract_holog_chunk(
    extract_holog_params: dict, holog_mds: AstrohackHologFile
):
    """Perform data query on holography data chunk and get unique time and state_ids/

    Args:
        extract_holog_params (dict): parameters controlling work to be done on this chunk
        holog_mds (AstrohackHologFile): Output holog mds file
    """

    ms_name = extract_holog_params["ms_name"]
    data_column = extract_holog_params["data_column"]
    time_interval = extract_holog_params["time_smoothing_interval"]
    pointing_interpolation_method = extract_holog_params[
        "pointing_interpolation_method"
    ]
    settling_time = extract_holog_params["settling_time"]
    holog_name = extract_holog_params["holog_name"]

    pnt_mds = extract_holog_params["pnt_mds"]
    inp_data_dict = extract_holog_params["dic_data"]

    ddi_key = extract_holog_params["this_ddi"]
    map_key = extract_holog_params["this_map"]

    ddi_id = int(ddi_key.replace("ddi_", ""))

    scans = inp_data_dict["scans"]
    ant_names = inp_data_dict["ant_names"]
    ant_stations = inp_data_dict["ant_stations"]
    ref_ant_per_map_ant_tuple = inp_data_dict["ref_ant_per_map_ant_tuple"]
    map_ant_tuple = inp_data_dict["map_ant_tuple"]
    map_ant_name_tuple = inp_data_dict["map_ant_name_tuple"]
    sel_state_ids = inp_data_dict["sel_state_ids"]
    chan_setup = inp_data_dict["chan_setup"]
    pol = inp_data_dict["pol_setup"]["pol"]
    chan_freq = chan_setup["chan_freq"]

    # This piece of information is no longer used leaving them here commented out for completeness
    # ref_ant_per_map_ant_name_tuple = extract_holog_params["ref_ant_per_map_ant_name_tuple"]

    if len(ref_ant_per_map_ant_tuple) != len(map_ant_tuple):
        msg = "Reference antenna per mapping antenna list and mapping antenna list should have same length."
        logger.error(msg)
        raise RuntimeError(msg)

    table_obj = ctables.table(
        ms_name, readonly=True, lockoptions={"option": "usernoread"}, ack=False
    )
    scans = [int(scan) for scan in scans]
    if sel_state_ids:
        ctb = ctables.taql(
            "select %s, SCAN_NUMBER, ANTENNA1, ANTENNA2, TIME, TIME_CENTROID, WEIGHT, FLAG_ROW, FLAG, FIELD_ID from "
            "$table_obj WHERE DATA_DESC_ID == %s AND SCAN_NUMBER in %s AND STATE_ID in %s"
            % (data_column, ddi_id, scans, list(sel_state_ids))
        )
    else:
        ctb = ctables.taql(
            "select %s, SCAN_NUMBER, ANTENNA1, ANTENNA2, TIME, TIME_CENTROID, WEIGHT, FLAG_ROW, FLAG, FIELD_ID from "
            "$table_obj WHERE DATA_DESC_ID == %s AND SCAN_NUMBER in %s"
            % (data_column, ddi_id, scans)
        )
    vis_data = ctb.getcol(data_column)
    weight = ctb.getcol("WEIGHT")
    ant1 = ctb.getcol("ANTENNA1")
    ant2 = ctb.getcol("ANTENNA2")
    time_vis_row = ctb.getcol("TIME")
    # Centroid is never used, hence it is commented out to improve efficiency
    # time_vis_row_centroid = ctb.getcol("TIME_CENTROID")
    flag = ctb.getcol("FLAG")
    flag_row = ctb.getcol("FLAG_ROW")
    scan_list = ctb.getcol("SCAN_NUMBER")
    field_ids = ctb.getcol("FIELD_ID")

    gen_info = _get_general_summary(ms_name, field_ids)

    # Here we use the median of the differences between dumps as this is a good proxy for the integration time
    if time_interval is None:
        time_interval = np.median(np.diff(np.unique(time_vis_row)))

    ctb.close()
    boresight_state_ids = inp_data_dict["boresight_state_ids"]
    on_axis_normalization = extract_holog_params["on_axis_normalization"]
    if (
        extract_holog_params["boresight_calibration"]
        and boresight_state_ids
        and not on_axis_normalization
    ):
        vis_data = _apply_boresight_calibration(
            table_obj,
            data_column,
            ddi_id,
            scans,
            boresight_state_ids,
            vis_data,
            ant1,
            ant2,
            time_vis_row,
            map_ant_tuple,
            ref_ant_per_map_ant_tuple,
            pol,
            ant_names,
        )
    table_obj.close()

    if on_axis_normalization:
        dwells = read_on_axis_dwells(
            ms_name,
            data_column,
            ddi_id,
            field_ids[0],
            map_ant_tuple,
            sorted(set().union(*ref_ant_per_map_ant_tuple)),
            scans,
            boresight_state_ids,
        )
        vis_data, flag = normalize_on_axis(
            vis_data,
            flag,
            ant1,
            ant2,
            time_vis_row,
            dwells,
            map_ant_tuple,
            ref_ant_per_map_ant_tuple,
            pol,
        )

    map_ref_dict = _get_map_ref_dict(
        map_ant_tuple, ref_ant_per_map_ant_tuple, ant_names, ant_stations
    )

    # Index of each correlation's transpose (YX for XY), for the rows that are conjugated; -1 if it is not stored
    pol_names = list(pol)
    pol_transpose = np.array(
        [
            pol_names.index(name[::-1]) if name[::-1] in pol_names else -1
            for name in pol_names
        ]
    )

    (
        time_vis,
        vis_map_dict,
        weight_map_dict,
        flagged_mapping_antennas,
        used_samples_dict,
        scan_time_ranges,
        unq_scans,
    ) = _match_visibilities_to_time_bins(
        vis_data,
        weight,
        ant1,
        ant2,
        time_vis_row,
        flag,
        flag_row,
        ref_ant_per_map_ant_tuple,
        map_ant_tuple,
        time_interval,
        scan_list,
        pol_transpose,
    )
    del vis_data, weight, ant1, ant2, flag, flag_row, field_ids

    map_ant_name_list = list(map(str, map_ant_name_tuple))

    map_ant_name_list = [undscr.join(("ant", i)) for i in map_ant_name_list]

    pnt_map_dict = _extract_pointing_chunk(
        map_ant_name_list,
        time_vis_row,
        scan_list,
        time_interval,
        pnt_mds,
        pointing_interpolation_method,
    )
    _drop_moving_time_samples(
        used_samples_dict,
        map_ant_tuple,
        map_ant_name_list,
        time_vis,
        time_interval,
        pnt_mds,
        gen_info["telescope name"],
        chan_freq,
    )
    _drop_unsettled_time_samples(
        used_samples_dict,
        map_ant_tuple,
        map_ant_name_list,
        time_vis,
        time_interval,
        pnt_mds,
        settling_time,
    )
    _drop_off_raster_time_samples(
        used_samples_dict,
        map_ant_tuple,
        map_ant_name_list,
        time_vis,
        pnt_mds,
        gen_info["telescope name"],
        chan_freq,
    )

    grid_params = {}

    # The loop has been moved out of the function here making the gridding parameter auto-calculation
    # function more general use (hopefully). I honestly couldn't see a reason to keep it inside.
    for ant_index in vis_map_dict.keys():
        if ant_index in flagged_mapping_antennas:
            continue
        antenna_name = undscr.join(("ant", ant_names[ant_index]))
        telescope = get_proper_telescope(gen_info["telescope name"], antenna_name)
        n_pix, cell_size = calculate_optimal_grid_parameters(
            pnt_map_dict,
            antenna_name,
            telescope.diameter,
            chan_freq,
            ddi_id,
            used_samples_dict[ant_index],
        )
        grid_params[antenna_name] = {"n_pix": n_pix, "cell_size": cell_size}

    # ## To DO: ################## Average multiple repeated samples over_flow_protector_constant = float("%.5g" %
    # time_vis[0])  # For example 5076846059.4 -> 5076800000.0 time_vis = time_vis - over_flow_protector_constant
    # from astrohack.utils._algorithms import _average_repeated_pointings time_vis = _average_repeated_pointings(
    # vis_map_dict, weight_map_dict, flagged_mapping_antennas,time_vis,pnt_map_dict,ant_names) time_vis = time_vis +
    # over_flow_protector_constant

    _create_holog_file(
        holog_name,
        vis_map_dict,
        weight_map_dict,
        pnt_map_dict,
        time_vis,
        used_samples_dict,
        chan_freq,
        chan_setup["chan_width"],
        pol,
        flagged_mapping_antennas,
        map_key,
        ddi_key,
        ms_name,
        ant_names,
        grid_params,
        time_interval,
        gen_info,
        map_ref_dict,
        scan_time_ranges,
        unq_scans,
        holog_mds,
    )

    logger.info(f"Finished extracting holography chunk for DDI {ddi_id}, {map_key}.")


def _apply_boresight_calibration(
    table_obj,
    data_column,
    ddi_id,
    scans,
    boresight_state_ids,
    vis_data,
    ant1,
    ant2,
    time_vis_row,
    map_ant_tuple,
    ref_ant_per_map_ant_tuple,
    pol,
    ant_names,
):
    """Divide the visibilities of each mapping baseline by its complex gain on the boresight (REFERENCE) dwells.

    The gain of a dwell is the weighted mean of the unflagged parallel hands over its channels and integrations, in the
    orientation of the mapping antenna and with the phase of the first hand. It is interpolated in time, amplitude and
    unwrapped phase, to every integration of the baseline, and applied to all polarizations. Each baseline is
    calibrated on its own dwells before the baselines are averaged, since the drift differs between reference antennas.

    Args:
        table_obj: Open measurement set table
        data_column: Data column to read
        ddi_id: Data description id
        scans: Scans of the map
        boresight_state_ids: State ids of the boresight dwells
        vis_data: Visibilities of the map [row, chan, pol]
        ant1: ANTENNA1 of the rows of vis_data
        ant2: ANTENNA2 of the rows of vis_data
        time_vis_row: TIME of the rows of vis_data
        map_ant_tuple: Mapping antenna ids
        ref_ant_per_map_ant_tuple: Reference antenna ids of each mapping antenna
        pol: Polarization labels
        ant_names: Antenna names

    Returns:
        The calibrated visibilities, in vis_data itself unless it is read-only
    """
    if not vis_data.flags.writeable:
        vis_data = vis_data.copy()
    ctb = ctables.taql(
        "select %s, ANTENNA1, ANTENNA2, TIME, WEIGHT, FLAG_ROW, FLAG, STATE_ID from $table_obj "
        "WHERE DATA_DESC_ID == %s AND SCAN_NUMBER in %s AND STATE_ID in %s"
        % (data_column, ddi_id, scans, list(boresight_state_ids))
    )
    parallel_hands = [
        i_pol for i_pol, pol_label in enumerate(pol) if pol_label[0] == pol_label[1]
    ]
    dwell_vis = ctb.getcol(data_column)[:, :, parallel_hands]
    dwell_weight = ctb.getcol("WEIGHT")[:, None, parallel_hands] * ~(
        ctb.getcol("FLAG")[:, :, parallel_hands] | ctb.getcol("FLAG_ROW")[:, None, None]
    )
    dwell_ant1 = ctb.getcol("ANTENNA1")
    dwell_ant2 = ctb.getcol("ANTENNA2")
    dwell_time = ctb.getcol("TIME")
    dwell_state = ctb.getcol("STATE_ID")
    ctb.close()
    row_numerator = np.sum(dwell_weight * dwell_vis, axis=1)
    row_denominator = np.sum(dwell_weight, axis=(1, 2))

    for ant_id, refant_ids in zip(map_ant_tuple, ref_ant_per_map_ant_tuple):
        phase_ranges = []
        hand_phases = []
        for refant_id in refant_ids:
            dwell_rows = np.flatnonzero(
                ((dwell_ant1 == ant_id) & (dwell_ant2 == refant_id))
                | ((dwell_ant2 == ant_id) & (dwell_ant1 == refant_id))
            )
            map_rows = ((ant1 == ant_id) & (ant2 == refant_id)) | (
                (ant2 == ant_id) & (ant1 == refant_id)
            )
            if dwell_rows.size == 0 or not np.any(map_rows):
                continue
            dwell_rows = dwell_rows[np.argsort(dwell_time[dwell_rows], kind="stable")]
            hands = np.where(
                dwell_ant2[dwell_rows, None] == ant_id,
                np.conj(row_numerator[dwell_rows]),
                row_numerator[dwell_rows],
            )
            # The mean of two hands that differ in phase is too small, so they are aligned to the first one
            hand_phase = np.angle(np.sum(hands * np.conj(hands[:, :1]), axis=0))
            numerator = np.sum(hands * np.exp(-1j * hand_phase), axis=1)
            # A dwell ends where STATE_ID changes or the antenna maps, as all dwells can have the same STATE_ID
            n_mapped = np.searchsorted(
                np.sort(time_vis_row[map_rows]), dwell_time[dwell_rows]
            )
            is_new_dwell = (np.diff(dwell_state[dwell_rows]) != 0) | (
                np.diff(n_mapped) != 0
            )
            boundaries = np.r_[0, np.flatnonzero(is_new_dwell) + 1, dwell_rows.size]
            times, gains = [], []
            for start, stop in zip(boundaries[:-1], boundaries[1:]):
                denominator = np.sum(row_denominator[dwell_rows[start:stop]])
                if denominator > 0:
                    times.append(np.mean(dwell_time[dwell_rows[start:stop]]))
                    gains.append(np.sum(numerator[start:stop]) / denominator)
            if len(gains) == 0:
                continue
            phase = np.unwrap(np.angle(gains))
            row_gain = np.interp(time_vis_row[map_rows], times, np.abs(gains)) * np.exp(
                1j * np.interp(time_vis_row[map_rows], times, phase)
            )
            row_gain = np.where(ant2[map_rows] == ant_id, np.conj(row_gain), row_gain)
            vis_data[map_rows] /= row_gain[:, None, None]
            phase_ranges.append(np.degrees(np.ptp(phase)))
            hand_phases.append(np.degrees(np.max(np.abs(hand_phase))))
        if phase_ranges:
            logger.info(
                f"{create_dataset_label(ant_names[ant_id], ddi_id)}: Boresight calibration of {len(phase_ranges)} "
                f"baselines, median phase drift {np.median(phase_ranges):.0f} degrees, parallel hands up to "
                f"{np.max(hand_phases):.0f} degrees apart"
            )
    return vis_data


def _get_map_ref_dict(
    map_ant_tuple, ref_ant_per_map_ant_tuple, ant_names, ant_stations
):
    map_dict = {}
    for ii, map_id in enumerate(map_ant_tuple):
        map_name = ant_names[map_id]
        ref_list = []
        for ref_id in ref_ant_per_map_ant_tuple[ii]:
            ref_list.append(f"{ant_names[ref_id]} @ {ant_stations[ref_id]}")
        map_dict[map_name] = ref_list
    return map_dict


@njit(cache=njit_caching, nogil=True)
def _get_time_intervals(time_vis_row, scan_list, time_interval):
    """Group the integrations of each scan into time samples of time_interval.

    TIME is the middle of an integration. The time of a sample is the mean TIME of its integrations. No sample holds
    integrations of two scans, and the last sample of a scan can be shorter than the others.

    Args:
        time_vis_row (numpy.ndarray): TIME of each row
        scan_list (numpy.ndarray): scan number of each row
        time_interval (float): length of a time sample

    Returns:
        numpy.ndarray, numpy.ndarray, list, numpy.ndarray: time of each sample, TIME of its first integration, first
        and last TIME of each scan, scan numbers
    """
    unq_scans = np.unique(scan_list)
    scan_time_ranges = []
    for scan in unq_scans:
        selected_times = time_vis_row[scan_list == scan]
        min_time, max_time = np.min(selected_times), np.max(selected_times)
        scan_time_ranges.append([min_time, max_time])

    times = np.unique(time_vis_row)
    scan_of_time = np.empty(times.size, dtype=scan_list.dtype)
    scan_of_time[np.searchsorted(times, time_vis_row)] = scan_list
    half_integration = np.median(np.diff(times)) / 2 if times.size > 1 else 0.0

    time_samples = []
    sample_starts = []
    first = 0
    for stop in range(1, times.size + 1):
        if (
            stop == times.size
            or scan_of_time[stop] != scan_of_time[first]
            or times[stop] - times[first] > time_interval - half_integration
        ):
            time_samples.append(np.mean(times[first:stop]))
            sample_starts.append(times[first])
            first = stop
    return np.array(time_samples), np.array(sample_starts), scan_time_ranges, unq_scans


@njit(cache=njit_caching, nogil=True)
def _match_visibilities_to_time_bins(
    vis_data,
    weight,
    ant1,
    ant2,
    time_vis_row,
    flag,
    flag_row,
    ref_ant_per_map_ant_tuple,
    map_ant_tuple,
    time_interval,
    scan_list,
    pol_transpose,
):
    """function to extract relevant visibility data from chunk after flagging and applying weights.

    Args:
        vis_data (numpy.ndarray): Visibility data (row, channel, polarization)
        weight (numpy.ndarray): Data weight values (row, polarization)
        ant1 (numpy.ndarray): List of antenna_ids for antenna1
        ant2 (numpy.ndarray): List of antenna_ids for antenna2
        time_vis_row (numpy.ndarray): Array of full time values by row
        flag (numpy.ndarray): Array of data quality flags to apply to data
        flag_row (numpy.ndarray): Array indicating when a full row of data should be flagged
        ref_ant_per_map_ant_tuple(tuple): reference antenna per mapping antenna
        map_ant_tuple(tuple): mapping antennas?
        time_interval(float): time smoothing interval
        scan_list(list): list of valid holography scans
        pol_transpose (numpy.ndarray): index of each polarization's transpose (YX for XY), -1 if it is not stored;
        a row whose second antenna maps is conjugated, which transposes its correlation matrix

    Returns:
        dict: Antenna_id referenced (key) dictionary containing the visibility data selected by (time, channel,
        polarization)
    """
    time_samples, sample_starts, scan_time_ranges, unq_scans = _get_time_intervals(
        time_vis_row, scan_list, time_interval
    )
    n_time = len(time_samples)
    n_row, n_chan, n_pol = vis_data.shape

    flagged_mapping_antennas = []
    vis_map_dict = {}
    sum_weight_map_dict = {}
    used_samples_dict = {}
    vis_shape = (n_time, n_chan, n_pol)
    for ant_id in map_ant_tuple:
        refant_ids = ref_ant_per_map_ant_tuple[map_ant_tuple.index(ant_id)]

        # To be uncommented if trying to debug code when unjitted.
        # ant_vis_sum = np.zeros(vis_shape, dtype=np.complex128)
        # ant_wei_sum = np.zeros(vis_shape, dtype=np.float64)
        # ant_valid_data = np.full(n_time, False)
        # ant_select = np.full(n_row, False)

        # To be commented if trying to debug code when unjitted.
        ant_vis_sum = np.zeros(vis_shape, dtype=types.complex128)
        ant_wei_sum = np.zeros(vis_shape, dtype=types.float64)
        ant_valid_data = np.full(n_time, False, dtype=types.bool)
        ant_select = np.full(n_row, False, dtype=types.bool)

        for refant_id in refant_ids:
            ant_select = np.logical_or(
                ant_select,
                np.logical_or(
                    np.logical_and(ant1 == ant_id, ant2 == refant_id),
                    np.logical_and(ant2 == ant_id, ant1 == refant_id),
                ),
            )

        ant2_selected = ant2[ant_select]
        vis_selected = vis_data[ant_select, :, :]
        wei_selected = weight[ant_select, :]
        flag_selected = flag[ant_select, :, :]
        flag_row_selected = flag_row[ant_select]
        time_selected = time_vis_row[ant_select]

        time_indices = np.searchsorted(sample_starts, time_selected, side="right") - 1
        total_wei_sum = 0.0
        for row, row_flag in enumerate(flag_row_selected):
            if row_flag:
                continue
            time_index = time_indices[row]

            is_conjugate = ant2_selected[row] == ant_id
            for chan in range(n_chan):
                for pol in range(n_pol):
                    row_pol = pol_transpose[pol] if is_conjugate else pol
                    if row_pol < 0 or flag_selected[row, chan, row_pol]:
                        pass
                    else:
                        ant_valid_data[time_index] = True
                        if is_conjugate:
                            vis_val = np.conjugate(vis_selected[row, chan, row_pol])
                        else:
                            vis_val = vis_selected[row, chan, pol]
                        wei_val = wei_selected[row, row_pol]
                        ant_vis_sum[time_index, chan, pol] += vis_val * wei_val
                        ant_wei_sum[time_index, chan, pol] += wei_val
                        total_wei_sum += wei_val

        if total_wei_sum == 0:
            flagged_mapping_antennas.append(ant_id)
            ant_vis_sum[:, :, :] = 0.0 + 0j
        else:
            for row in range(vis_shape[0]):
                for chan in range(vis_shape[1]):
                    for pol in range(vis_shape[2]):
                        if ant_wei_sum[row, chan, pol] == 0:
                            ant_vis_sum[row, chan, pol] = 0
                        else:
                            ant_vis_sum[row, chan, pol] /= ant_wei_sum[row, chan, pol]
        vis_map_dict[ant_id] = ant_vis_sum
        sum_weight_map_dict[ant_id] = ant_wei_sum
        used_samples_dict[ant_id] = ant_valid_data

    return (
        time_samples,
        vis_map_dict,
        sum_weight_map_dict,
        flagged_mapping_antennas,
        used_samples_dict,
        scan_time_ranges,
        unq_scans,
    )


def _get_time_samples(time_vis):
    """Sample three values for time vis. Values are sampled as (first, middle, last)

    Args:
        time_vis (numpy.ndarray): a list of visibility times

    Returns:
        numpy.ndarray: a select subset of visibility times (first, middle, last)
    """

    n_time_vis = time_vis.shape[0]

    middle = int(n_time_vis // 2)
    indices = [0, middle, n_time_vis - 1]

    return np.take(time_vis, indices)


def _create_holog_file(
    holog_name,
    vis_map_dict,
    weight_map_dict,
    pnt_map_dict,
    time_vis,
    used_samples_dict,
    chan,
    chan_width,
    pol,
    flagged_mapping_antennas,
    map_key,
    ddi_key,
    ms_name,
    ant_names,
    grid_params,
    time_interval,
    gen_info,
    map_ref_dict,
    scan_time_ranges,
    unq_scans,
    holog_mds: AstrohackHologFile,
):
    """Create holog-structured, formatted output file and save to zarr.

    Args:
        holog_name (str): holog file name.
        vis_map_dict (dict): a nested dictionary/map of weighted visibilities indexed as [antenna][time, chan, pol]; \
        mainains time ordering.
        weight_map_dict (dict): weights dictionary/map for visibilites in vis_map_dict
        pnt_map_dict (dict): pointing table map dictionary
        time_vis (numpy.ndarray): time_vis values
        chan (numpy.ndarray): channel values
        chan_width (numpy.ndarray): channel widths
        pol (numpy.ndarray): polarization values
        flagged_mapping_antennas (numpy.ndarray): list of mapping antennas that have been flagged.
        map_key(string): holog map id string
        ddi_key (string): data description id; a combination of polarization and spectral window
    """

    ctb = ctables.table("/".join((ms_name, "ANTENNA")), ack=False)
    observing_location = ctb.getcol("POSITION")
    ctb.close()

    for map_ant_index in vis_map_dict.keys():
        dataset_label = create_dataset_label(
            ant_names[map_ant_index], ddi_key.split(undscr)[1]
        )
        if map_ant_index not in flagged_mapping_antennas:
            map_ant_key = f"ant_{ant_names[map_ant_index]}"
            pnt_xds = pnt_map_dict[map_ant_key]
            vis_data = vis_map_dict[map_ant_index]
            wei_data = weight_map_dict[map_ant_index]
            valid_data = used_samples_dict[map_ant_index]
            ant_time_vis = time_vis[valid_data]

            time_vis_days = ant_time_vis / (3600 * 24)
            astro_time_vis = astropy.time.Time(time_vis_days, format="mjd")
            time_samples = _get_time_samples(astro_time_vis)
            coords = {"time": ant_time_vis, "chan": chan, "pol": pol}

            parallactic_samples = calculate_parallactic_angle_chunk(
                time_samples=time_samples,
                observing_location=observing_location[map_ant_index],
                direction=np.tile(gen_info["phase center"], (len(time_samples), 1)),
            )

            xds = xr.Dataset()
            xds = xds.assign_coords(coords)
            xds["VIS"] = xr.DataArray(
                vis_data[valid_data, ...],
                dims=["time", "chan", "pol"],
            )

            xds["WEIGHT"] = xr.DataArray(
                wei_data[valid_data, ...],
                dims=["time", "chan", "pol"],
            )

            xds["DIRECTIONAL_COSINES"] = xr.DataArray(
                pnt_xds["DIRECTIONAL_COSINES"].values[valid_data, ...],
                dims=["time", "lm"],
            )

            xds["IDEAL_DIRECTIONAL_COSINES"] = xr.DataArray(
                pnt_xds["POINTING_OFFSET"].values[valid_data, ...],
                dims=["time", "lm"],
            )

            xds["BEAM_MOTION"] = xr.DataArray(
                pnt_xds["BEAM_MOTION"].values[valid_data, ...],
                dims=["time", "lm"],
            )

            xds.attrs["parallactic_samples"] = parallactic_samples
            xds.attrs["time_smoothing_interval"] = time_interval
            xds.attrs["scan_time_ranges"] = scan_time_ranges
            xds.attrs["scan_list"] = unq_scans

            xds.attrs["summary"] = _create_observation_summary(
                gen_info,
                grid_params,
                xds["DIRECTIONAL_COSINES"].values,
                chan,
                chan_width,
                pnt_xds,
                valid_data,
                map_ref_dict,
            )

            holog_filename = holog_name

            logger.debug(f"Writing {dataset_label} holog data to {holog_filename}")
            holog_mds.add_node(xds, [map_ant_key, ddi_key, map_key])
        else:
            logger.warning(f"All data flagged for {dataset_label}")


def _extract_pointing_chunk(
    map_ant_ids,
    time_vis_row,
    scan_list,
    time_interval,
    pnt_ant_dict,
    pointing_interpolation_method,
):
    """Averages pointing over the same integrations as the visibilities of each time sample

    Args:
        map_ant_ids (list): list of antenna ids
        time_vis_row (numpy.ndarray): visibility time of each row
        scan_list (numpy.ndarray): scan number of each row
        time_interval (float): time smoothing interval
        pnt_ant_dict (dict): map of pointing directional cosines with a map key based on the antenna id and indexed by
                             the MAIN table visibility time.

    Returns:
        dict:  Dictionary of directional cosine data mapped to nearest MAIN table sample times.
    """
    keys = ["DIRECTION", "DIRECTIONAL_COSINES", "ENCODER", "POINTING_OFFSET", "TARGET"]
    pnt_map_dict = {}
    _, sample_starts, _, _ = _get_time_intervals(time_vis_row, scan_list, time_interval)
    integration_times = np.unique(time_vis_row)
    first = np.searchsorted(integration_times, sample_starts)
    n_integrations = np.diff(first, append=integration_times.size)
    integration = (
        np.median(np.diff(integration_times)) if integration_times.size > 1 else 0.0
    )
    for antenna in map_ant_ids:
        pnt_xds = pnt_ant_dict[antenna]
        y_data = []
        for key in keys:
            y_data.append(pnt_xds[key].values)
        pnt_time = pnt_xds.time.values

        if "INTERVAL" in pnt_xds:
            nearest = _get_nearest(integration_times, pnt_time)
            resample_pnt = np.array(y_data)[:, nearest]
        else:
            resample_pnt = grid_1d_data(
                integration_times,
                pnt_time,
                y_data,
                pointing_interpolation_method,
                f"{antenna.split(undscr)[1]} pointing data",
                "visibility times",
            )

        resample_pnt = (
            np.add.reduceat(resample_pnt, first, axis=1) / n_integrations[:, None]
        )

        new_pnt_xds = xr.Dataset()
        for i_key, key in enumerate(keys):
            new_pnt_xds[key] = xr.DataArray(resample_pnt[i_key], dims=("time", "az_el"))

        new_pnt_xds["BEAM_MOTION"] = (
            ("time", "az_el"),
            np.zeros((first.size, 2))
            if "INTERVAL" in pnt_xds
            else _motion_during_samples(
                sample_starts - integration / 2,
                n_integrations * integration,
                pnt_time,
                pnt_xds["DIRECTIONAL_COSINES"].values,
            ),
        )

        new_pnt_xds.attrs = pnt_xds.attrs
        pnt_map_dict[antenna] = new_pnt_xds
    return pnt_map_dict


def _motion_during_samples(start, duration, pnt_time, lm):
    """Change of the directional cosines from the start to the end of each time sample

    Args:
        start (numpy.ndarray): start of each sample
        duration (numpy.ndarray): length of each sample
        pnt_time (numpy.ndarray): times of the pointing data
        lm (numpy.ndarray): directional cosines of the pointing data [time, lm]

    Returns:
        numpy.ndarray: change of the directional cosines [sample, lm]
    """
    return np.stack(
        [
            np.interp(start + duration, pnt_time, cosine)
            - np.interp(start, pnt_time, cosine)
            for cosine in lm.T
        ],
        axis=1,
    )


def _drop_moving_time_samples(
    used_samples_dict,
    map_ant_tuple,
    map_ant_name_list,
    time_vis,
    time_interval,
    pnt_mds,
    telescope_name,
    chan_freq,
):
    """Drop the time samples during which a mapping antenna's pointing moves by more than lambda/D

    The pointing at the start, the centre and the end of each time sample is interpolated from the pointing data, and
    a sample is dropped when two of these positions differ by more than lambda/D. Such a sample has no position the
    antenna held, as when it spans the end of a scan row and the slew that follows, or a jump in the pointing data.

    Args:
        used_samples_dict (dict): valid time samples per mapping antenna id, updated in place
        map_ant_tuple (tuple): mapping antenna ids
        map_ant_name_list (list): mapping antenna names, in the order of map_ant_tuple
        time_vis (numpy.ndarray): centres of the time samples
        time_interval (float): length of the time samples
        pnt_mds (dict): pointing datasets per antenna name
        telescope_name (str): telescope name
        chan_freq (numpy.ndarray): channel frequencies
    """
    half_int = time_interval / 2
    wavelength = clight / np.max(chan_freq)
    for ant_id, ant_name in zip(map_ant_tuple, map_ant_name_list):
        pnt_xds = pnt_mds[ant_name]
        pnt_time = pnt_xds.time.values
        lm = pnt_xds["DIRECTIONAL_COSINES"].values
        positions = [
            np.stack(
                [
                    np.interp(time_vis + offset, pnt_time, lm[:, axis])
                    for axis in range(2)
                ],
                axis=1,
            )
            for offset in (-half_int, 0.0, half_int)
        ]
        spread = np.max(
            [
                np.hypot(*(positions[i_pos] - positions[j_pos]).T)
                for i_pos, j_pos in ((0, 1), (1, 2), (0, 2))
            ],
            axis=0,
        )
        diameter = get_proper_telescope(telescope_name, ant_name).diameter
        moving = spread > wavelength / diameter
        n_dropped = np.sum(moving & used_samples_dict[ant_id])
        if n_dropped > 0:
            logger.info(
                f"{ant_name}: dropping {n_dropped} time samples during which the pointing moves by more than lambda/D"
            )
        used_samples_dict[ant_id] = used_samples_dict[ant_id] & ~moving


def _get_nearest(times, pnt_time):
    return np.searchsorted((pnt_time[1:] + pnt_time[:-1]) / 2, times)


def _drop_unsettled_time_samples(
    used_samples_dict,
    map_ant_tuple,
    map_ant_name_list,
    time_vis,
    time_interval,
    pnt_mds,
    settling_time,
):
    """Drop the time samples during which an antenna goes to a raster point or settles there

    This is only for antennas whose pointing data have the interval that each position is held. A sample is kept if it
    is inside one of these intervals, without the first settling_time of the interval.

    Args:
        used_samples_dict (dict): valid time samples per mapping antenna id, updated in place
        map_ant_tuple (tuple): mapping antenna ids
        map_ant_name_list (list): mapping antenna names, in the order of map_ant_tuple
        time_vis (numpy.ndarray): centers of the time samples [s]
        time_interval (float): length of the time samples [s]
        pnt_mds (dict): pointing datasets per antenna name
        settling_time (float): time that the antennas need to settle at a raster point [s]
    """
    rounding = 1e-3
    for ant_id, ant_name in zip(map_ant_tuple, map_ant_name_list):
        pnt_xds = pnt_mds[ant_name]
        if "INTERVAL" not in pnt_xds:
            continue
        nearest = _get_nearest(time_vis, pnt_xds.time.values)
        half_hold = pnt_xds["INTERVAL"].values[nearest] / 2
        start = time_vis - time_interval / 2 - pnt_xds.time.values[nearest]
        settled = (start > settling_time - half_hold - rounding) & (
            start + time_interval < half_hold + rounding
        )
        n_dropped = np.sum(used_samples_dict[ant_id] & ~settled)
        logger.info(
            f"{ant_name}: dropping {n_dropped} time samples during which the antenna moves or settles"
        )
        used_samples_dict[ant_id] = used_samples_dict[ant_id] & settled


def _drop_off_raster_time_samples(
    used_samples_dict,
    map_ant_tuple,
    map_ant_name_list,
    time_vis,
    pnt_mds,
    telescope_name,
    chan_freq,
):
    """Drop the time samples in which the encoders are more than half of lambda/D away from the raster

    This is only for antennas whose directions are from the pointing offsets.

    Args:
        used_samples_dict (dict): valid time samples per mapping antenna id, updated in place
        map_ant_tuple (tuple): mapping antenna ids
        map_ant_name_list (list): mapping antenna names, in the order of map_ant_tuple
        time_vis (numpy.ndarray): centers of the time samples [s]
        pnt_mds (dict): pointing datasets per antenna name
        telescope_name (str): telescope name
        chan_freq (numpy.ndarray): channel frequencies
    """
    wavelength = clight / np.max(chan_freq)
    for ant_id, ant_name in zip(map_ant_tuple, map_ant_name_list):
        pnt_xds = pnt_mds[ant_name]
        if "ENCODER_ERROR" not in pnt_xds:
            continue
        diameter = get_proper_telescope(telescope_name, ant_name).diameter
        nearest = _get_nearest(time_vis, pnt_xds.time.values)
        off_raster = (
            pnt_xds["ENCODER_ERROR"].values[nearest] > wavelength / diameter / 2
        )
        n_dropped = np.sum(used_samples_dict[ant_id] & off_raster)
        if n_dropped > 0:
            logger.info(
                f"{ant_name}: dropping {n_dropped} time samples in which the antenna does not follow the raster"
            )
        used_samples_dict[ant_id] = used_samples_dict[ant_id] & ~off_raster


def _get_general_summary(ms_name, field_ids):
    unq_ids = np.unique(field_ids)
    field_tbl = ctables.table(
        ms_name + "::FIELD",
        readonly=True,
        lockoptions={"option": "usernoread"},
        ack=False,
    )
    i_src = int(unq_ids[0])
    src_name = field_tbl.getcol("NAME").tolist()
    phase_center_fk5 = field_tbl.getcol("PHASE_DIR")[:, 0, :].copy()
    field_tbl.close()

    obs_table = ctables.table(
        ms_name + "::OBSERVATION",
        readonly=True,
        lockoptions={"option": "usernoread"},
        ack=False,
    )
    time_range = casa_time_to_mjd(obs_table.getcol("TIME_RANGE")[0])
    telescope_name = obs_table.getcol("TELESCOPE_NAME")[0]
    obs_table.close()

    phase_center_fk5[:, 0] = np.where(
        phase_center_fk5[:, 0] < 0,
        phase_center_fk5[:, 0] + twopi,
        phase_center_fk5[:, 0],
    )

    gen_info = {
        "source": src_name[i_src],
        "phase center": phase_center_fk5[i_src].tolist(),
        "telescope name": telescope_name,
        "start time": time_range[0],  # start time is in MJD in days
        "stop time": time_range[-1],  # stop time is in MJD in days
        "duration": (time_range[-1] - time_range[0])
        * 86400,  # Store it in seconds rather than days
    }
    return gen_info


def _get_az_el_characteristics(pnt_map_xds, valid_data):
    az_el = pnt_map_xds["ENCODER"].values[valid_data, ...]
    lm = pnt_map_xds["DIRECTIONAL_COSINES"].values[valid_data, ...]
    mean_az_el = np.mean(az_el, axis=0)
    median_az_el = np.median(az_el, axis=0)
    lmmid = lm.shape[0] // 2
    lmquart = lmmid // 2
    ilow = lmmid - lmquart
    iupper = lmmid + lmquart + 1
    ic = np.argmin(lm[ilow:iupper, 0] ** 2 + lm[ilow:iupper, 1] ** 2) + ilow
    center_az_el = az_el[ic]
    az_el_info = {
        "center": center_az_el.tolist(),
        "mean": mean_az_el.tolist(),
        "median": median_az_el.tolist(),
    }
    return az_el_info


def _get_freq_summary(chan_axis, chan_width):
    chan_width = np.abs(chan_width)
    rep_freq = chan_axis[chan_axis.shape[0] // 2]
    freq_info = {
        "channel width": np.median(chan_width),
        "number of channels": chan_axis.shape[0],
        "frequency range": [
            np.min(chan_axis - chan_width / 2),
            np.max(chan_axis + chan_width / 2),
        ],
        "rep. frequency": rep_freq,
        "rep. wavelength": clight / rep_freq,
    }

    return freq_info


def _create_observation_summary(
    obs_info,
    grid_params,
    lm,
    chan_axis,
    chan_width,
    pnt_map_xds,
    valid_data,
    map_ref_dict,
):
    antenna_info = pnt_map_xds.attrs["antenna_info"]
    antenna_name = antenna_info["name"]
    station = antenna_info["station"]
    spw_info = _get_freq_summary(chan_axis, chan_width)
    obs_info["az el info"] = _get_az_el_characteristics(pnt_map_xds, valid_data)
    obs_info["reference antennas"] = map_ref_dict[antenna_name]
    obs_info["antenna name"] = antenna_name
    obs_info["station"] = station

    l_max = np.max(lm[:, 0])
    l_min = np.min(lm[:, 0])
    m_max = np.max(lm[:, 1])
    m_min = np.min(lm[:, 1])

    beam_info = {
        "grid size": grid_params[f"ant_{antenna_name}"]["n_pix"],
        "cell size": grid_params[f"ant_{antenna_name}"]["cell_size"],
        "l extent": [l_min, l_max],
        "m extent": [m_min, m_max],
    }

    summary = {
        "spectral": spw_info,
        "beam": beam_info,
        "general": obs_info,
        "aperture": None,
    }
    return summary


def _convert_ant_name_to_id(
    ant_name_list,
    ref_ant_names,
    ref_ant_ids,
):
    """_summary_

    Args:
        ant_name_list (list): List of antennas for which to fetch ids
        ref_ant_names (list): Reference list of antenna names
        ref_ant_ids (list): Reference list of antenna ids

    Returns:
        list: List of antenna ids
    """
    if not isinstance(ant_name_list, list):
        ant_name_list = [ant_name_list]

    ant_ids_list = []
    for ant_name in ant_name_list:
        if ant_name in ref_ant_names:
            i_ids = ref_ant_names.index(ant_name)
            ant_ids_list.append(ref_ant_ids[i_ids])

    return ant_ids_list
