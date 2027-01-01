"""CASA calibration of the four correlations of ALMA holography observations.

A map has a boresight dwell before and after each of its rows, in which all antennas observe the source on axis. The cuts
of a star map cross the source instead, and the integrations of a crossing take the place of a dwell. All solutions come
from these dwells. The order of the steps is that of the CASA guide for the polarization calibration of
ALMA data (3C286_Band6Pol_Calibration) and of the stage hifa_polcal of the ALMA pipeline. The result is in the frame of
the feeds, in which the beam does not change with the parallactic angle.
"""

import pathlib
import re
import shutil
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context

import numpy as np

from astrohack.utils.constants import clight
from astrohack.utils.on_axis_normalization import (
    MIN_DWELL,
    dwell_length,
    number_dwells,
)
from astrohack.utils.pipeline_support import (
    MessageBoard,
    rank_reference_antennas,
    run_casatask,
)
from astrohack.utils.tools import get_valid_state_ids

# Largest distance from the source [lambda/D] of the integrations of a crossing
MAX_CROSSING_OFFSET = 0.15

DWELL_INTENTS = ("REFERENCE", "CALIBRATE_PHASE")

DISH_DIAMETER = 12.0  # m

# Step of the search for the delay between X and Y, as a fraction of the inverse of the width of a channel
DELAY_STEP = 2**-15

# Largest visibility of an integration over its median in time. More is a fault of the correlator
MAX_AMPLITUDE_RATIO = 1.5

# Antennas with a smaller part of the median gain do not observe the source
MIN_RELATIVE_GAIN = 0.1

# Two samples of the water vapour radiometers, to fill the flagged ones
WVR_SMOOTHING = "3s"

# Smallest range of the parallactic angle [deg] that separates the polarization of the source from the leakages
MIN_PARALLACTIC_RANGE = 30.0


def is_alma_asdm(asdm_name):
    """True for an ASDM of ALMA"""
    exec_block = pathlib.Path(asdm_name) / "ExecBlock.xml"
    return exec_block.exists() and bool(
        re.search(r"<telescopeName>\s*ALMA\s*<", exec_block.read_text())
    )


def has_dwells(asdm_name):
    """True if the map of an ASDM has boresight dwells between its rows, which a star map does not have"""
    return "REFERENCE" in (pathlib.Path(asdm_name) / "Subscan.xml").read_text()


def import_alma_executions(
    asdm_names: list,
    ms_name: str,
    quack_nchan: int,
    n_cores: int,
    msger: MessageBoard,
):
    """Import the executions of a holography session into one measurement set. It has the cross correlations of the
    windows of the maps without their edge channels, with the online flags and the phases of the water vapour radiometers

    Args:
        asdm_names (list): ASDMs of the executions
        ms_name (str): measurement set to make
        quack_nchan (int): number of channels to leave out at both edges of each window
        n_cores (int): number of executions to import at the same time
        msger (MessageBoard): for messages
    """
    from casatasks import concat

    names = [
        f"{pathlib.Path(ms_name).with_suffix('')}.{pathlib.Path(asdm).name}.ms"
        for asdm in asdm_names
    ]
    work = partial(_import_execution, quack_nchan=quack_nchan, msger=msger)
    with ProcessPoolExecutor(
        min(n_cores, len(names)), mp_context=get_context("spawn")
    ) as pool:
        list(pool.map(work, asdm_names, names))
    shutil.rmtree(ms_name, ignore_errors=True)
    if len(names) == 1:
        shutil.move(names[0], ms_name)
        return
    msger.one_liner("Running concat...")
    concat(vis=names, concatvis=ms_name)
    for name in names:
        shutil.rmtree(name)


def _import_execution(asdm_name, ms_name, quack_nchan, msger):
    import casatools

    raw_name, wvr_cal = f"{ms_name}.raw", f"{ms_name}.wvr"
    for name in (raw_name, f"{raw_name}.flagversions", wvr_cal, ms_name):
        shutil.rmtree(name, ignore_errors=True)
    run_casatask(
        "importasdm",
        {
            "asdm": asdm_name,
            "vis": raw_name,
            "ocorr_mode": "ca",  # with the data of the radiometers
            "asis": "Antenna Station Receiver CalWVR",
            "applyflags": True,
            # Antennas that are late at the start of a cut of a star map are not at the commanded position
            "with_pointing_correction": not has_dwells(asdm_name),
        },
        msger,
    )
    repaired = repair_receptor_angles(raw_name)
    if repaired:
        msger.one_liner(
            f"{asdm_name}: receptor angles that are not 90 degrees apart, replaced by those of the other antennas: "
            + ", ".join(repaired)
        )
    msmd = casatools.msmetadata()
    msmd.open(raw_name)
    windows, channel_windows = find_map_windows(msmd)
    in_map = set(msmd.spwsforintent("*MAP*"))
    radiometer = sorted(int(spw) for spw in in_map & set(msmd.almaspws(wvr=True)))
    n_chan = {spw: msmd.nchan(spw) for spw in windows}
    frequency = max(msmd.meanfreq(spw) for spw in windows)
    msmd.done()

    selection = ",".join(
        f"{spw}:{quack_nchan}~{n - quack_nchan - 1}" if n > 1 else str(spw)
        for spw, n in n_chan.items()
    )
    for average, window in zip(windows, channel_windows, strict=False):
        kept = correct_channel_average(raw_name, average, window)
        msger.one_liner(
            f"{asdm_name}: the mean over the channels of window {average} has {100 * kept:.0f} % of XY and YX, corrected"
        )
    mark_crossings(raw_name, MAX_CROSSING_OFFSET * clight / frequency / DISH_DIAMETER)
    _solve_radiometer_phases(raw_name, wvr_cal, windows, radiometer, 1.0, msger)
    scale = find_radiometer_scale(raw_name, wvr_cal, windows[-1])
    msger.one_liner(f"{asdm_name}: factor on the radiometer phases {scale:.2f}")
    _solve_radiometer_phases(raw_name, wvr_cal, windows, radiometer, scale, msger)
    _apply_phases(raw_name, ms_name, wvr_cal, selection, msger)
    run_casatask(
        "flagdata",
        {
            "vis": ms_name,
            "mode": "list",
            "inpfile": ["mode='shadow'", "mode='clip' clipzeros=True"],
            "flagbackup": False,
        },
        msger,
    )
    shutil.rmtree(raw_name)


def repair_receptor_angles(ms_name):
    """Replace the angles of receptors that are not 90 degrees apart by those of the other antennas in the same window

    Some antennas have 0 and 90 radians in the ASDM, for example PM01 in 2013 and most CM antennas in 2015.

    Args:
        ms_name (str): measurement set of one execution

    Returns:
        list: names of the antennas with new angles
    """
    import casatools

    table = casatools.table()
    table.open(f"{ms_name}/ANTENNA")
    names = table.getcol("NAME")
    table.close()
    table.open(f"{ms_name}/FEED", nomodify=False)
    angle, antenna, window = (
        table.getcol(name)
        for name in ("RECEPTOR_ANGLE", "ANTENNA_ID", "SPECTRAL_WINDOW_ID")
    )
    good = np.abs(np.cos(angle[1] - angle[0])) < 0.01
    repaired = []
    for row in np.flatnonzero(~good):
        others = good & (window == window[row])
        if others.any():
            angle[:, row] = np.median(angle[:, others], axis=1)
            repaired.append(str(names[antenna[row]]))
    if repaired:
        table.putcol("RECEPTOR_ANGLE", angle)
    table.close()
    return sorted(set(repaired))


def find_map_windows(msmd):
    """Spectral windows with the data of the maps

    The correlator can write each window two times, with all channels and as the mean over the channels. The mean is used if
    its integrations are shorter, since the scanning antennas move.

    Args:
        msmd (casatools.msmetadata): open tool of the measurement set

    Returns:
        list, list: numbers of the windows, and of the windows with all channels if the means are used
    """
    scan = int(msmd.scansforintent("*MAP*")[0])
    in_scan = set(msmd.spwsforscan(scan))
    channels, averages = (
        sorted(int(spw) for spw in in_scan & set(msmd.almaspws(**kind)))
        for kind in ({"tdm": True, "fdm": True}, {"chavg": True})
    )
    if not channels or not averages:
        return channels or averages, []
    slow, fast = (
        msmd.exposuretime(scan, spws[0])["value"] for spws in (channels, averages)
    )
    return (averages, channels) if slow > 1.5 * fast else (channels, [])


def correct_channel_average(ms_name, average, window):
    """Correct the amplitude that a window has lost in the mean over the channels, and flag its faulty integrations

    The correlator adds the products of the channels and divides the sum by the autocorrelations, without a correction of
    the delays. The difference of the delays of X and Y is often more than 100 ps, and XY and YX lose 20 % in 1.8 GHz. The
    loss of each baseline follows from the gains of the channels, which the same window with all channels gives in the scan
    before the map. Antennas without these gains are flagged.

    Args:
        ms_name (str): measurement set of one execution
        average (int): spectral window with the mean over the channels
        window (int): the same spectral window with all channels

    Returns:
        float: median over the baselines of the part of XY and YX that is in the mean
    """
    import casatools

    table = casatools.table()
    table.open(f"{ms_name}/STATE")
    states = [
        i for i, x in enumerate(table.getcol("OBS_MODE")) if "CALIBRATE_PHASE" in x
    ]
    table.close()
    table.open(f"{ms_name}/DATA_DESCRIPTION")
    data_desc = list(table.getcol("SPECTRAL_WINDOW_ID"))
    table.close()
    table.open(f"{ms_name}/SPECTRAL_WINDOW")
    width = [np.abs(table.getcell("CHAN_WIDTH", spw)) for spw in (average, window)]
    table.close()
    n_used = round(width[0].sum() / width[1][0])
    first = (width[1].size - n_used) // 2

    table.open(ms_name, nomodify=False)
    rows = table.query(
        f"DATA_DESC_ID == {data_desc.index(window)} && STATE_ID IN {states}"
    )
    vis = np.where(rows.getcol("FLAG"), 0, rows.getcol("DATA"))[:, first:][:, :n_used]
    antennas = rows.getcol("ANTENNA1"), rows.getcol("ANTENNA2")
    rows.close()
    n_ant = max(part.max() for part in antennas) + 1
    total = np.zeros((4, n_used, n_ant, n_ant), dtype=complex)
    np.add.at(total, (slice(None), slice(None), *antennas), vis)
    response = find_channel_response(total.reshape(2, 2, n_used, n_ant, n_ant))
    kept = np.einsum("pci,qcj->pqij", response, response.conj()).reshape(4, n_ant, -1)

    rows = table.query(f"DATA_DESC_ID == {data_desc.index(average)}")
    vis, flag, time = (rows.getcol(name) for name in ("DATA", "FLAG", "TIME"))
    antennas = rows.getcol("ANTENNA1"), rows.getcol("ANTENNA2")
    size = np.where(flag, 0, np.abs(vis))[[0, 3], 0].max(axis=0)
    size[antennas[0] == antennas[1]] = 0
    flag |= find_faulty_integrations(time, size)
    factor = kept[:, *antennas][:, None]
    known = np.isfinite(factor)
    rows.putcol("DATA", vis / np.where(known, factor, 1))
    rows.putcol("FLAG", flag | ~known)
    rows.close()
    table.close()
    return float(np.nanmedian(np.abs(kept[1:3])))


def find_faulty_integrations(time, size):
    """True for the rows of the integrations in which the largest visibility is too large. The baselines between the
    reference antennas always observe the source, so this visibility is the same in all good integrations"""
    _, index = np.unique(time, return_inverse=True)
    largest = np.zeros(index.max() + 1)
    np.maximum.at(largest, index, size)
    return (largest > MAX_AMPLITUDE_RATIO * np.median(largest))[index]


def find_channel_response(vis):
    """Gains of the channels of each antenna, as they count in the mean over the channels

    The gains of X and of Y come from XX and YY, relative to one antenna. The delay between X and Y of this antenna is the
    one that gives the largest sum over the channels of XY and YX.

    Args:
        vis (numpy.ndarray): sums of the visibilities in time [2, 2, chan, antenna, antenna], 0 where there are no data. The
            autocorrelations are on the diagonal

    Returns:
        numpy.ndarray: gains [2, chan, antenna], with a sum with the phase 0 and a sum of squares of 1, not finite for an
        antenna without data or without signal
    """
    n_chan, n_ant = vis.shape[2:4]
    diagonal = np.arange(n_ant)
    parallel = vis[[0, 1], [0, 1]]
    level = np.sqrt(np.abs(parallel[..., diagonal, diagonal]))
    parallel = parallel + np.conj(np.swapaxes(parallel, -1, -2))
    parallel[..., diagonal, diagonal] = 0
    reference = np.argmax(np.abs(parallel).sum(axis=(0, 1, 2)))
    gain = np.array(
        [[_solve_gains(chan, reference) for chan in hand] for hand in parallel]
    )
    strength = np.sqrt(np.mean(np.abs(gain) ** 2, axis=1)).min(axis=0)
    on_source = strength > MIN_RELATIVE_GAIN * np.median(strength[strength > 0])
    gain[:, :, ~on_source] = 0

    first, second = np.nonzero(
        (vis[[0, 1], [1, 0]] != 0).all(axis=(0, 1)) & ~np.eye(n_ant, dtype=bool)
    )
    cross = np.concatenate(
        [
            vis[0, 1][:, first, second]
            * (gain[0][:, first].conj() * gain[1][:, second]),
            np.conj(
                vis[1, 0][:, first, second]
                * (gain[1][:, first].conj() * gain[0][:, second])
            ),
        ],
        axis=1,
    )
    n_delay = round(1 / DELAY_STEP)
    power = np.sum(np.abs(np.fft.fft(cross, n_delay, axis=0)) ** 2, axis=1)
    gain[0] *= np.exp(2j * np.pi * np.argmax(power) * DELAY_STEP * np.arange(n_chan))[
        :, None
    ]
    response = np.where(on_source, gain * level, np.nan)
    total = response.sum(axis=1, keepdims=True)
    size = np.sqrt(np.sum(np.abs(response) ** 2, axis=1, keepdims=True))
    with np.errstate(invalid="ignore"):
        return response * np.conj(total) / np.abs(total) / size


def _solve_gains(vis, reference, n_iterations=100):
    """Gains of the antennas from a matrix of visibilities, with a phase of 0 for one antenna"""
    weight = vis != 0
    gain = vis[:, reference] / np.sqrt(np.median(np.abs(vis[weight])))
    gain[reference] = np.abs(gain).max()
    for _ in range(n_iterations):
        power = np.maximum(weight @ np.abs(gain) ** 2, np.finfo(float).tiny)
        gain = (gain + vis @ gain / power) / 2
    return gain * np.exp(-1j * np.angle(gain[reference]))


def mark_crossings(ms_name, max_offset):
    """Give the integrations of a star map in which all antennas point at the source the intent of a boresight dwell. An
    antenna that never points at the source does not count. The command can be missing and zero, for example in the first
    second of a map, so most of the moving antennas must also have measured positions near the source

    Args:
        ms_name (str): measurement set of one execution
        max_offset (float): largest distance from the source [rad]
    """
    import casatools

    table = casatools.table()
    table.open(f"{ms_name}/STATE")
    intents = list(table.getcol("OBS_MODE"))
    table.close()
    if any("MAP_ANTENNA_SURFACE#REFERENCE" in intent for intent in intents):
        return
    map_states = [i for i, intent in enumerate(intents) if "MAP_ANT" in intent]

    table.open(ms_name)
    time, state = table.getcol("TIME"), table.getcol("STATE_ID")
    table.close()
    in_map = np.isin(state, map_states)
    times, index = np.unique(time[in_map], return_inverse=True)

    table.open(f"{ms_name}/POINTING")
    antenna, pointing_time = table.getcol("ANTENNA_ID"), table.getcol("TIME")
    command = table.getcol("POINTING_OFFSET")[:, 0]
    direction, target = (table.getcol(name)[:, 0] for name in ("DIRECTION", "TARGET"))
    table.close()
    measured = np.angle(np.exp(1j * (direction - target)))
    measured[0] *= np.cos(direction[1])
    distance, moving = np.zeros(times.size), []
    for i_antenna in np.unique(antenna):
        rows = np.flatnonzero(antenna == i_antenna)
        rows = rows[np.argsort(pointing_time[rows])]
        commanded, real = (
            np.hypot(*(np.interp(times, pointing_time[rows], x[rows]) for x in offset))
            for offset in (command, measured)
        )
        if commanded.min() < max_offset:
            distance = np.maximum(distance, commanded)
            if commanded.max() > max_offset:
                moving.append(real)
    is_crossing = distance < max_offset
    if moving:
        is_crossing &= np.median(moving, axis=0) < 2 * max_offset
    is_crossing = is_crossing[index]

    table.open(f"{ms_name}/STATE", nomodify=False)
    for i_state in map_states:
        rows = np.flatnonzero(in_map)[is_crossing & (state[in_map] == i_state)]
        if rows.size == 0:
            continue
        new_state = table.nrows()
        table.addrows(1)
        for column in table.colnames():
            table.putcell(column, new_state, table.getcell(column, i_state))
        intent = re.sub(r"#\w+", "#REFERENCE", intents[i_state])
        table.putcell("OBS_MODE", new_state, intent)
        state[rows] = new_state
    table.close()
    table.open(ms_name, nomodify=False)
    table.putcol("STATE_ID", state)
    table.close()


def _solve_radiometer_phases(raw_name, caltable, windows, radiometer, scale, msger):
    """Phases of the atmosphere from the water vapour radiometers, times a factor"""
    import casatools

    table = casatools.table()
    table.open(f"{raw_name}/STATE", nomodify=False)
    intents = np.array(table.getcol("OBS_MODE"))
    # wvrgcal has no solutions for the rows of a map with their own intent
    table.putcol(
        "OBS_MODE", np.array([i.replace("#MIXED", "#ON_SOURCE") for i in intents])
    )
    table.close()
    shutil.rmtree(caltable, ignore_errors=True)
    try:
        run_casatask(
            "wvrgcal",
            {
                "vis": raw_name,
                "caltable": caltable,
                "spw": windows,
                "wvrspw": radiometer,
                "scale": scale,
                "smooth": WVR_SMOOTHING,
            },
            msger,
        )
    finally:
        table.open(f"{raw_name}/STATE", nomodify=False)
        table.putcol("OBS_MODE", intents)
        table.close()


def find_radiometer_scale(raw_name, caltable, window):
    """Factor on the radiometer phases with the smallest scatter of the visibility phases between the boresight dwells

    The radiometers see the water vapour only. The best factor differs from one if the dry air also changes the path
    (Maud et al. 2017, A&A 605, A121).

    Args:
        raw_name (str): measurement set of one execution
        caltable (str): solutions of wvrgcal
        window (int): spectral window to use

    Returns:
        float: the factor, one if there are less than three dwells with solutions
    """
    import casatools

    table = casatools.table()
    table.open(f"{raw_name}/STATE")
    dwell_states = [
        i for i, intent in enumerate(table.getcol("OBS_MODE")) if "REFERENCE" in intent
    ]
    table.close()
    table.open(f"{raw_name}/DATA_DESCRIPTION")
    data_desc = np.flatnonzero(table.getcol("SPECTRAL_WINDOW_ID") == window)[0]
    table.close()
    table.open(raw_name)
    rows = table.query(
        f"DATA_DESC_ID == {data_desc} && ANTENNA1 != ANTENNA2 && STATE_ID IN {dwell_states}"
    )
    time, first, second, interval = (
        rows.getcol(column) for column in ("TIME", "ANTENNA1", "ANTENNA2", "INTERVAL")
    )
    parallel_hands = [0, -1]
    vis = np.where(
        rows.getcol("FLAG")[parallel_hands], 0, rows.getcol("DATA")[parallel_hands]
    ).sum(axis=1)
    rows.close()
    table.close()

    table.open(caltable)
    solved = (table.getcol("SPECTRAL_WINDOW_ID") == window) & ~table.getcol("FLAG")[
        0, 0
    ]
    cal_time, cal_antenna, gain = (
        table.getcol("TIME")[solved],
        table.getcol("ANTENNA1")[solved],
        table.getcol("CPARAM")[0, 0, solved],
    )
    table.close()

    dwell = number_dwells(time, np.median(interval))
    n_dwell, n_ant = dwell.max() + 1, max(first.max(), second.max()) + 1
    if n_dwell < 3:
        return 1.0
    mean_vis = np.zeros((n_dwell, n_ant, n_ant, 2), dtype=complex)
    np.add.at(mean_vis, (dwell, first, second), vis.T)
    mean_gain = np.zeros((n_dwell, n_ant), dtype=complex)
    for i_dwell in range(n_dwell):
        in_dwell = time[dwell == i_dwell]
        margin = np.median(np.diff(np.unique(cal_time)))
        used = (cal_time > in_dwell.min() - margin) & (
            cal_time < in_dwell.max() + margin
        )
        np.add.at(mean_gain[i_dwell], cal_antenna[used], gain[used])

    def change(phasor):
        """Second difference of the phase, not finite if one of the three dwells has no data"""
        product = phasor[1:-1] ** 2 * np.conj(phasor[:-2] * phasor[2:])
        return np.where(product == 0, np.nan, np.angle(product))

    observed = change(mean_vis)
    expected = change(mean_gain[:, :, None] * np.conj(mean_gain[:, None, :]))
    expected = np.broadcast_to(expected[..., None], observed.shape)
    used = np.isfinite(observed) & np.isfinite(expected)
    if not used.any():
        return 1.0
    observed, expected = observed[used], expected[used]
    scale = 1.0
    for _ in range(5):
        error = np.abs(observed - scale * expected)
        good = error < 5 * np.median(error)
        scale = np.sum(observed[good] * expected[good]) / np.sum(expected[good] ** 2)
    return float(max(scale, 0.0))


def _apply_phases(raw_name, ms_name, caltable, selection, msger):
    """Write the cross correlations of the selected windows and channels with the phases of a calibration table"""
    import casatools

    msmd = casatools.msmetadata()
    msmd.open(raw_name)
    spwmap = list(range(msmd.nspw()))
    msmd.done()
    library = pathlib.Path(f"{caltable}.lib")
    library.write_text(
        f"caltable='{caltable}' tinterp='linear' calwt=False spwmap={spwmap}\n"
    )
    run_casatask(
        "mstransform",
        {
            "vis": raw_name,
            "outputvis": ms_name,
            "spw": selection,
            "antenna": "*&",
            "datacolumn": "corrected",  # mstransform does not use the library for "data"
            "docallib": True,
            "callib": str(library),
        },
        msger,
    )


def calibrate_alma(param_dict: dict, msger: MessageBoard):
    """Solve for the calibration of all four correlations on the boresight dwells and apply it"""
    from casatasks import polfromgain

    ms_name, overwrite = param_dict["ms_name"], param_dict["overwrite"]
    dwells = param_dict["dwells_name"]
    length, spacing = _measure_dwells(ms_name)
    run_casatask(
        "mstransform",
        {
            "vis": ms_name,
            "outputvis": dwells,
            "intent": _find_dwell_intents(ms_name),
            "datacolumn": "data",
            "timeaverage": True,
            "timebin": f"{(length + spacing) / 2:.2f}s",  # one sample for each dwell
            "keepflags": False,
        },
        msger,
        intended_output=dwells,
        overwrite=overwrite,
    )
    refant = param_dict["refant"] or _choose_reference_antennas(dwells)
    (
        phase_cal,
        bandpass_cal,
        first_gain_cal,
        cross_phase_cal,
        second_gain_cal,
        leakage_cal,
        gain_cal,
    ) = (
        param_dict[f"{name}_cal_name"]
        for name in (
            "phase",
            "bandpass",
            "first_gain",
            "cross_phase",
            "second_gain",
            "leakage",
            "gain",
        )
    )

    def solve(task, caltable, **arguments):
        run_casatask(
            task,
            {"vis": dwells, "caltable": caltable, "minsnr": 3, **arguments},
            msger,
            intended_output=caltable,
            overwrite=overwrite,
        )

    gains = {"solint": "int", "refant": refant, "refantmode": "strict"}
    unpolarized = [1.0, 0.0, 0.0, 0.0]
    solve("gaincal", phase_cal, calmode="p", smodel=unpolarized, **gains)
    solve(
        "bandpass",
        bandpass_cal,
        solint="inf",
        combine="scan",
        refant=refant,
        solnorm=True,
        gaintable=[phase_cal],
        interp=["nearestperobs"],
    )
    # The gains with an unpolarized model take up the polarization of the source, whose parallel hands turn with the
    # parallactic angle. That gives a first estimate, which selects one of the two solutions for the cross hand phase
    bandpass = {"gaintable": [bandpass_cal], "interp": ["nearestperobs"]}
    solve("gaincal", first_gain_cal, smodel=unpolarized, **gains, **bandpass)
    estimate = polfromgain(
        vis=dwells, tablein=first_gain_cal, minpacov=MIN_PARALLACTIC_RANGE
    )
    solve(
        "polcal",
        cross_phase_cal,
        poltype="Xfparang+QU",
        solint="inf",
        combine="scan,obs",
        preavg=1.0,
        refant=refant,
        smodel=_mean_stokes(estimate),
        gaintable=[bandpass_cal, first_gain_cal],
        interp=["nearestperobs", "linearperobs"],
    )
    source = _read_source_polarization(cross_phase_cal)
    msger.one_liner(
        f"Linear polarization of the source: Q = {100 * source[1]:.2f} %, U = {100 * source[2]:.2f} %"
    )
    polarized = {"smodel": source, "parang": True, **gains}
    solve("gaincal", second_gain_cal, **polarized, **bandpass)
    # A polarized source gives the absolute leakages, without a reference antenna
    solve(
        "polcal",
        leakage_cal,
        poltype="Dflls",
        solint="inf",
        combine="scan,obs",
        preavg=1.0,
        refant="",
        smodel=source,
        gaintable=[bandpass_cal, second_gain_cal, cross_phase_cal],
        interp=["nearestperobs", "linearperobs", "nearest"],
    )
    # Gains without the leakages have errors of the leakage times the polarization of the source
    solve(
        "gaincal",
        gain_cal,
        gaintable=[bandpass_cal, cross_phase_cal, leakage_cal],
        interp=["nearestperobs", "nearest", "nearest"],
        **polarized,
    )
    if length < MIN_DWELL:
        # A crossing is not exactly on axis, which changes its amplitude and not its phase
        average_gain_amplitudes(gain_cal)
    run_casatask(
        "applycal",
        {
            "vis": ms_name,
            "gaintable": [bandpass_cal, gain_cal, cross_phase_cal, leakage_cal],
            "interp": ["nearestperobs", "linearperobs", "nearest", "nearest"],
            "calwt": [False, True, False, False],
            "parang": False,
            "applymode": "calflag",
            "flagbackup": False,
        },
        msger,
    )


def _measure_dwells(ms_name):
    """Median length of the dwells in the maps and median time from one to the next [s]"""
    import casatools

    table = casatools.table()
    table.open(f"{ms_name}/STATE")
    states = get_valid_state_ids(
        list(table.getcol("OBS_MODE")), "MAP_ANTENNA_SURFACE#REFERENCE", ()
    )
    table.close()
    table.open(ms_name)
    rows = table.query(f"STATE_ID IN {states}", columns="TIME, INTERVAL")
    time, interval = rows.getcol("TIME"), np.median(rows.getcol("INTERVAL"))
    rows.close()
    table.close()
    dwell = number_dwells(time, interval)
    _, first = np.unique(dwell, return_index=True)
    return dwell_length(time, dwell), float(np.median(np.diff(time[first])))


def average_gain_amplitudes(caltable):
    """Replace the amplitudes of the gains of each antenna in a scan by their mean"""
    import casatools

    table = casatools.table()
    table.open(caltable, nomodify=False)
    gain, bad = table.getcol("CPARAM")[:, 0], table.getcol("FLAG")[:, 0]
    group = np.stack(
        [
            table.getcol(name)
            for name in (
                "OBSERVATION_ID",
                "SCAN_NUMBER",
                "SPECTRAL_WINDOW_ID",
                "ANTENNA1",
            )
        ]
    )
    index = np.unique(group, axis=1, return_inverse=True)[1].ravel()
    for i_pol in range(len(gain)):
        good = ~bad[i_pol]
        count = np.bincount(index[good], minlength=index.max() + 1)
        total = np.bincount(
            index[good], np.abs(gain[i_pol, good]), minlength=index.max() + 1
        )
        mean = total / np.maximum(count, 1)
        gain[i_pol, good] *= (mean[index] / np.abs(gain[i_pol]))[good]
    table.putcol("CPARAM", gain[:, None])
    table.close()


def _find_dwell_intents(ms_name):
    """Selection of the intents of the measurement set in which all antennas observe the source on axis"""
    import casatools

    msmd = casatools.msmetadata()
    msmd.open(ms_name)
    intents = {
        intent
        for intent in msmd.intents()
        if any(name in intent for name in DWELL_INTENTS)
    }
    msmd.done()
    return ",".join(f"*{intent}*" for intent in sorted(intents))


def _choose_reference_antennas(ms_name):
    """All antennas observe the source in the dwells, the best one is near the centre and has few flags"""
    import casatools

    table = casatools.table()
    table.open(f"{ms_name}/ANTENNA")
    names, positions = list(table.getcol("NAME")), table.getcol("POSITION").T
    table.close()
    table.open(ms_name)
    good = ~table.getcol("FLAG").all(axis=1)
    first, second = table.getcol("ANTENNA1"), table.getcol("ANTENNA2")
    window = table.getcol("DATA_DESC_ID")
    table.close()
    count = np.zeros((len(names), window.max() + 1, len(good)))
    for i_pol, good_rows in enumerate(good):
        for antenna in (first, second):
            np.add.at(count, (antenna, window, i_pol), good_rows)
    count = count.reshape(len(names), -1)
    ranked = rank_reference_antennas(
        names, positions, count / count.max(axis=0), np.zeros(len(names), dtype=bool)
    )
    return ",".join(ranked)


def _mean_stokes(estimate):
    """Mean over the windows of the source polarization from polfromgain"""
    mean = next(iter(estimate.values()), {}).get("SpwAve")
    if mean is None:
        raise RuntimeError(
            "The gains do not give the polarization of the source. The executions need a range of the parallactic angle of "
            f"{MIN_PARALLACTIC_RANGE:.0f} degrees"
        )
    return [float(part) for part in mean]


def _read_source_polarization(cross_phase_cal):
    """Stokes parameters of the source from the solution for the phase between the hands, mean over the windows"""
    import casatools

    table = casatools.table()
    table.open(cross_phase_cal)
    q_and_u = table.getkeyword("QU")["QU"]
    table.close()
    return [1.0, *(float(part) for part in np.mean(q_and_u, axis=1)), 0.0]
