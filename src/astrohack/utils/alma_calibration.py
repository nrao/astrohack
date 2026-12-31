"""CASA calibration of the four correlations of ALMA holography observations.

A map has a boresight dwell before and after each of its rows, in which all antennas observe the source on axis. All
solutions come from these dwells. The order of the steps is that of the CASA guide for the polarization calibration of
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

from astrohack.utils.on_axis_normalization import number_dwells
from astrohack.utils.pipeline_support import (
    MessageBoard,
    rank_reference_antennas,
    run_casatask,
)

# Longer than a dwell and shorter than a dwell and a row, for the mean of each dwell
DWELL_BIN = "10s"

DWELL_INTENTS = ("REFERENCE", "CALIBRATE_PHASE")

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
    for name in (raw_name, wvr_cal, ms_name):
        shutil.rmtree(name, ignore_errors=True)
    run_casatask(
        "importasdm",
        {
            "asdm": asdm_name,
            "vis": raw_name,
            "ocorr_mode": "ca",  # with the data of the radiometers
            "asis": "Antenna Station Receiver CalWVR",
            "applyflags": True,
        },
        msger,
    )
    msmd = casatools.msmetadata()
    msmd.open(raw_name)
    in_map = set(msmd.spwsforintent("*MAP*"))
    windows = sorted(
        int(spw) for spw in in_map & set(msmd.almaspws(tdm=True, fdm=True))
    )
    radiometer = sorted(int(spw) for spw in in_map & set(msmd.almaspws(wvr=True)))
    n_chan = {spw: msmd.nchan(spw) for spw in windows}
    msmd.done()

    selection = ",".join(
        f"{spw}:{quack_nchan}~{n - quack_nchan - 1}" for spw, n in n_chan.items()
    )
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
        float: the factor, one if there are less than three dwells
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
    time, first, second = (
        rows.getcol(column) for column in ("TIME", "ANTENNA1", "ANTENNA2")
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

    dwell = number_dwells(time)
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
        return np.angle(phasor[1:-1] ** 2 * np.conj(phasor[:-2] * phasor[2:]))

    observed = change(mean_vis)
    expected = change(mean_gain[:, :, None] * np.conj(mean_gain[:, None, :]))
    expected = np.broadcast_to(expected[..., None], observed.shape)
    used = (observed != 0) & (expected != 0)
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
    run_casatask(
        "mstransform",
        {
            "vis": ms_name,
            "outputvis": dwells,
            "intent": _find_dwell_intents(ms_name),
            "datacolumn": "data",
            "timeaverage": True,
            "timebin": DWELL_BIN,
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
    if not estimate:
        raise RuntimeError(
            "The gains do not give the polarization of the source. The executions need a range of the parallactic angle of "
            f"{MIN_PARALLACTIC_RANGE:.0f} degrees"
        )
    return [float(part) for part in next(iter(estimate.values()))["SpwAve"]]


def _read_source_polarization(cross_phase_cal):
    """Stokes parameters of the source from the solution for the phase between the hands, mean over the windows"""
    import casatools

    table = casatools.table()
    table.open(cross_phase_cal)
    q_and_u = table.getkeyword("QU")["QU"]
    table.close()
    return [1.0, *(float(part) for part in np.mean(q_and_u, axis=1)), 0.0]
