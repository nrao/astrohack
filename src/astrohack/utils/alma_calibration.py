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

from astrohack.utils.pipeline_support import (
    MessageBoard,
    rank_reference_antennas,
    run_casatask,
)

# Longer than a dwell and shorter than a dwell and a row, for the mean of each dwell
DWELL_BIN = "10s"

DWELL_INTENTS = ("REFERENCE", "CALIBRATE_PHASE")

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
    run_casatask(
        "wvrgcal",
        {"vis": raw_name, "caltable": wvr_cal, "spw": windows, "wvrspw": radiometer},
        msger,
    )
    library = pathlib.Path(f"{wvr_cal}.lib")
    library.write_text(
        f"caltable='{wvr_cal}' tinterp='linear' calwt=False spwmap={list(range(max(windows) + 1))}\n"
    )
    run_casatask(
        "mstransform",
        {
            "vis": raw_name,
            "outputvis": ms_name,
            "spw": selection,
            "antenna": "*&",
            "datacolumn": "data",
            "docallib": True,
            "callib": str(library),
        },
        msger,
    )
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
