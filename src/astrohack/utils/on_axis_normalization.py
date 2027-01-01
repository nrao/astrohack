import numpy as np
import toolviper.utils.logger as logger
from xradio._utils._casacore.backend import tables as ctables

from astrohack.utils.tools import get_valid_state_ids

ON_AXIS_INTENT = "CALIBRATE_PHASE"
MAX_DIRECTION_DIFFERENCE = 1e-6  # rad
MIN_DWELL = 1.0  # s


def read_on_axis_dwells(
    ms_name,
    data_column,
    ddi,
    map_field,
    map_ants,
    ref_ants,
    scans=None,
    boresight_states=(),
):
    """Read the data that observe the source of a map on axis, averaged over the channels: the boresight dwells between
    the rows of the map if it has them (ALMA), or else the scans for the phase calibration

    Args:
        ms_name (str): measurement set
        data_column (str): data column to read
        ddi (int): data description id
        map_field (int): field of the map
        map_ants (list): ids of the mapping antennas
        ref_ants (list): ids of the reference antennas
        scans (list): scans of the map, for the boresight dwells
        boresight_states (list): state ids of the boresight dwells

    Returns:
        dict: weighted sums of the visibilities and sums of the weights [row, pol], antennas, time and dwell of each row
    """
    options = {
        "readonly": True,
        "lockoptions": {"option": "usernoread"},
        "ack": False,
    }
    ctb = ctables.table(f"{ms_name}::STATE", **options)
    states = list(boresight_states) or get_valid_state_ids(
        ctb.getcol("OBS_MODE").tolist(), ON_AXIS_INTENT, excluded_intents=()
    )
    ctb.close()
    in_map = f"SCAN_NUMBER in {scans} and " if boresight_states else ""
    ctb = ctables.table(f"{ms_name}::FIELD", **options)
    direction = ctb.getcol("PHASE_DIR")[:, 0]
    ctb.close()
    difference = np.angle(np.exp(1j * (direction - direction[map_field])))
    difference[:, 0] *= np.cos(direction[map_field, 1])
    fields = np.flatnonzero(np.hypot(*difference.T) < MAX_DIRECTION_DIFFERENCE)

    table_obj = ctables.table(ms_name, **options)  # noqa: F841, used by the query
    map_ants, ref_ants = ([int(ant) for ant in ants] for ants in (map_ants, ref_ants))
    ctb = ctables.taql(
        f"select {data_column}, WEIGHT, FLAG, FLAG_ROW, ANTENNA1, ANTENNA2, TIME, INTERVAL, SCAN_NUMBER from $table_obj "
        f"where DATA_DESC_ID == {ddi} and {in_map}STATE_ID in {states} and FIELD_ID in {fields.tolist()} and "
        f"((ANTENNA1 in {map_ants} and ANTENNA2 in {ref_ants}) or "
        f"(ANTENNA1 in {ref_ants} and ANTENNA2 in {map_ants}))"
    )
    if ctb.nrows() == 0:
        msg = f"No {ON_AXIS_INTENT} scans of the source of the map, cannot normalize on axis"
        logger.error(msg)
        raise RuntimeError(msg)
    weight = ctb.getcol("WEIGHT")[:, None, :] * ~(
        ctb.getcol("FLAG") | ctb.getcol("FLAG_ROW")[:, None, None]
    )
    dwells = {
        "vis": np.sum(
            np.where(weight > 0, ctb.getcol(data_column), 0) * weight, axis=1
        ),
        "weight": weight.sum(axis=1),
        "ant1": ctb.getcol("ANTENNA1"),
        "ant2": ctb.getcol("ANTENNA2"),
        "time": ctb.getcol("TIME"),
        "dwell": ctb.getcol("SCAN_NUMBER"),
    }
    if boresight_states:
        dwells["dwell"] = number_dwells(
            dwells["time"], np.median(ctb.getcol("INTERVAL"))
        )
        dwells["are_crossings"] = (
            dwell_length(dwells["time"], dwells["dwell"]) < MIN_DWELL
        )
    ctb.close()
    return dwells


def number_dwells(time, interval):
    """Number of the dwell of each row. A dwell ends where the next integration comes more than one interval later"""
    times, index = np.unique(time, return_inverse=True)
    is_new = np.diff(times) > 1.5 * interval
    return np.concatenate([[0], np.cumsum(is_new)])[index]


def dwell_length(time, dwell):
    """Median time [s] between the first and the last integration of a dwell"""
    numbers, index = np.unique(dwell, return_inverse=True)
    first, last = np.full(numbers.size, np.inf), np.full(numbers.size, -np.inf)
    np.minimum.at(first, index, time)
    np.maximum.at(last, index, time)
    return float(np.median(last - first))


def normalize_on_axis(
    vis_data, flag, ant1, ant2, time, dwells, map_ants, ref_ants_per_map_ant, pol
):
    """Normalize the visibilities of each baseline with its on-axis visibilities

    The visibility matrix of a mapping antenna m and a reference antenna r is V(s) = J_m(s) B J_r^H, with the source B
    in the frame of the feeds. With the on-axis matrix V0 and X = B J_r^H, X V0^-1 V(s) X^-1 = J_m(0)^-1 J_m(s). The
    median of V0 over the baselines gives X for each dwell, since the calibration makes J_m(0) and J_r the identity,
    in the mean over the antennas. X V0^-1 and X^-1 are interpolated in time between the dwells. The crossings of a star
    map are too short for the matrix of a baseline, and V0 X^-1 is the mean over the map.

    Args:
        vis_data (numpy.ndarray): visibilities [row, chan, pol]
        flag (numpy.ndarray): flags [row, chan, pol]
        ant1 (numpy.ndarray): first antenna of each row
        ant2 (numpy.ndarray): second antenna of each row
        time (numpy.ndarray): time of each row
        dwells (dict): on-axis visibilities from read_on_axis_dwells
        map_ants (tuple): ids of the mapping antennas
        ref_ants_per_map_ant (tuple): ids of the reference antennas of each mapping antenna
        pol (numpy.ndarray): names of the polarizations

    Returns:
        numpy.ndarray, numpy.ndarray: normalized visibilities and flags, a baseline without on-axis data is flagged
    """
    pol = list(pol)
    hands = "RL" if "RR" in pol else "XY"
    products = [first + second for first in hands for second in hands]
    if sorted(pol) != sorted(products):
        msg = f"The normalization on axis needs all four correlations, not only {', '.join(pol)}"
        logger.error(msg)
        raise RuntimeError(msg)
    order = [pol.index(product) for product in products]
    if not vis_data.flags.writeable:
        vis_data = vis_data.copy()
    # The matrix of a sample is not known if one of its correlations is flagged
    flag = np.repeat(flag.any(axis=2, keepdims=True), 4, axis=2)

    numbers, index = np.unique(dwells["dwell"], return_inverse=True)
    reference_time = dwells["time"].min()
    dwell_time = np.bincount(index, dwells["time"] - reference_time)
    dwell_time /= np.bincount(index)
    time = time - reference_time

    on_axis = {}
    for map_ant, ref_ants in zip(map_ants, ref_ants_per_map_ant, strict=True):
        for ref_ant in ref_ants:
            rows, is_reversed = _find_baseline(
                dwells["ant1"], dwells["ant2"], map_ant, ref_ant
            )
            total = np.zeros((numbers.size, 4), dtype=complex)
            weight = np.zeros((numbers.size, 4))
            np.add.at(total, index[rows], dwells["vis"][rows][:, order])
            np.add.at(weight, index[rows], dwells["weight"][rows][:, order])
            total[weight == 0] = np.nan
            matrix = (total / np.where(weight == 0, 1, weight)).reshape(-1, 2, 2)
            on_axis[map_ant, ref_ant] = _hermitian(matrix) if is_reversed else matrix
    # A dwell counts for a baseline if its matrix is complete
    for matrix in on_axis.values():
        matrix[~np.isfinite(matrix).all(axis=(1, 2)) | (np.linalg.det(matrix) == 0)] = (
            np.nan
        )
    source = _median(np.array(list(on_axis.values())))
    are_crossings = dwells.get("are_crossings", False)
    if are_crossings:
        # The antennas are not exactly on axis, which changes the amplitude
        source /= np.trace(source, axis1=1, axis2=2)[:, None, None] / 2

    n_flagged = 0
    for (map_ant, ref_ant), matrix in on_axis.items():
        rows, is_reversed = _find_baseline(ant1, ant2, map_ant, ref_ant)
        good = np.isfinite(matrix[:, 0, 0])
        if not good.any():
            flag[rows] = True
            n_flagged += 1
            continue
        left = source[good] @ np.linalg.inv(matrix[good])
        if are_crossings:
            left[:] = np.linalg.inv(
                np.mean(matrix[good] @ np.linalg.inv(source[good]), axis=0)
            )
        right = np.linalg.inv(source[good])
        left, right = (
            _interpolate(time[rows], dwell_time[good], part)[:, None]
            for part in (left, right)
        )
        block = vis_data[rows]
        vis = block[..., order].reshape(*block.shape[:2], 2, 2)
        if is_reversed:
            vis = _hermitian(vis)
        vis = left @ vis @ right
        if is_reversed:
            vis = _hermitian(vis)
        block[..., order] = vis.reshape(block.shape)
        vis_data[rows] = block
    logger.info(
        f"Normalized {len(on_axis) - n_flagged} of {len(on_axis)} baselines with {numbers.size} on-axis dwells"
    )
    return vis_data, flag


def _find_baseline(ant1, ant2, map_ant, ref_ant):
    """Rows of a baseline, and whether the reference antenna is the first one"""
    rows = np.flatnonzero((ant1 == map_ant) & (ant2 == ref_ant))
    if rows.size > 0:
        return rows, False
    return np.flatnonzero((ant1 == ref_ant) & (ant2 == map_ant)), True


def _hermitian(matrix):
    return np.conj(np.swapaxes(matrix, -1, -2))


def _median(matrices):
    """Median of the real and imaginary parts over the first axis, 1 where no matrix is valid"""
    valid = np.isfinite(matrices[:, :, 0, 0]).any(axis=0)
    median = np.tile(np.eye(2, dtype=complex), (matrices.shape[1], 1, 1))
    median[valid] = np.nanmedian(matrices[:, valid].real, axis=0) + 1j * np.nanmedian(
        matrices[:, valid].imag, axis=0
    )
    return median


def _interpolate(time, dwell_time, matrix):
    return np.stack(
        [np.interp(time, dwell_time, part) for part in matrix.reshape(-1, 4).T], axis=1
    ).reshape(-1, 2, 2)
