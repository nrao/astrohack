import numpy as np
import pytest

from astrohack.utils.alma_calibration import (
    _apply_phases,
    calibrate_alma,
    find_radiometer_scale,
    is_alma_asdm,
)
from astrohack.utils.pipeline_support import MessageBoard

casatools = pytest.importorskip("casatools")

N_ANT, N_CHAN = 8, 8
STOKES = np.array([1.0, 0.02, -0.035, 0.0])
RECEPTOR_ANGLE = np.radians(-10)
SOURCE = (np.radians(291.21), np.radians(-29.24))
LEAKAGE = 0.02


def _simulate(name):
    """Boresight dwells of three executions with gains, a bandpass of each execution, a phase between the hands and
    leakages. The data column has the visibilities and the returned array [row, 2, 2] the source in the frame of the
    feeds"""
    rng = np.random.default_rng(4)
    measures, simulator, table = (
        casatools.measures(),
        casatools.simulator(),
        casatools.table(),
    )
    site = measures.observatory("ALMA")
    simulator.open(name)
    simulator.setconfig(
        telescopename="ALMA",
        x=rng.uniform(-300, 300, N_ANT).tolist(),
        y=rng.uniform(-300, 300, N_ANT).tolist(),
        z=[0.0] * N_ANT,
        dishdiameter=[12.0] * N_ANT,
        mount="alt-az",
        antname=[f"DV{i:02d}" for i in range(N_ANT)],
        coordsystem="local",
        referencelocation=site,
    )
    simulator.setspwindow(
        spwname="B3",
        freq="100GHz",
        deltafreq="250MHz",
        freqresolution="250MHz",
        nchannels=N_CHAN,
        stokes="XX XY YX YY",
    )
    simulator.setfeed("perfect X Y", pol=[""])
    simulator.setfield(
        sourcename="J1924-2914",
        sourcedirection=measures.direction("ICRS", *(f"{a}rad" for a in SOURCE)),
    )
    simulator.setlimits(shadowlimit=0.001, elevationlimit="8.0deg")
    simulator.setauto(autocorrwt=0.0)
    simulator.settimes(
        integrationtime="1s",
        usehourangle=True,
        referencetime=measures.epoch("UTC", "2018/10/04"),
    )
    for hour_angle in (-2.3, -0.6, 1.0):
        for dwell in range(6):
            start = hour_angle * 3600 + 120 * dwell
            simulator.observe(
                sourcename="J1924-2914",
                spwname="B3",
                starttime=f"{start}s",
                stoptime=f"{start + 4}s",
                state_obs_mode="MAP_ANTENNA_SURFACE#REFERENCE",
                project=f"execution {hour_angle}",
            )
    simulator.close()

    table.open(f"{name}/FEED", nomodify=False)
    angle = table.getcol("RECEPTOR_ANGLE")
    table.putcol("RECEPTOR_ANGLE", angle + RECEPTOR_ANGLE)
    table.close()

    table.open(f"{name}/OBSERVATION", nomodify=False)
    table.addrows(2)
    for column in table.colnames():
        if table.iscelldefined(column, 0):
            for row in (1, 2):
                table.putcell(column, row, table.getcell(column, 0))
    table.close()

    table.open(name, nomodify=False)
    time, first, second = (
        table.getcol(column) for column in ("TIME", "ANTENNA1", "ANTENNA2")
    )
    psi = _parallactic_angle(time, site) + RECEPTOR_ANGLE
    q = STOKES[1] * np.cos(2 * psi) + STOKES[2] * np.sin(2 * psi)
    u = -STOKES[1] * np.sin(2 * psi) + STOKES[2] * np.cos(2 * psi)
    source = np.array([[1 + q, u], [u, 1 - q]]).transpose(2, 0, 1)

    phase = rng.uniform(-np.pi, np.pi, (N_ANT, 2, 1))
    delay = rng.uniform(-0.6, 0.6, (N_ANT, 2, 1)) * np.linspace(-1, 1, N_CHAN)
    drift = rng.uniform(-1, 1, N_ANT)[:, None] * (time - time.min()) / 7200
    level = rng.uniform(0.9, 1.1, (N_ANT, 2, 1))
    leakage = LEAKAGE * (rng.normal(size=(N_ANT, 2)) + 1j * rng.normal(size=(N_ANT, 2)))
    feed = np.tile(np.eye(2, dtype=complex), (N_ANT, 1, 1))
    feed[:, [0, 1], [1, 0]] = leakage - leakage.mean(axis=0)
    jones = (level * np.exp(1j * (phase + delay)))[:, None, :].transpose(
        0, 3, 2, 1
    ) * feed[:, None]

    rows = np.arange(time.size)
    dwell_times = np.unique(time)
    starts = dwell_times[np.diff(dwell_times, prepend=0) > 3600]
    execution = np.searchsorted(starts, time, side="right") - 1
    table.putcol("OBSERVATION_ID", execution)
    path = rng.uniform(-0.6, 0.6, (3, N_ANT, 1)) * np.linspace(-1, 1, N_CHAN)
    change = path[execution, first] - path[execution, second]
    change += (drift[first, rows] - drift[second, rows])[:, None]
    vis = np.exp(1j * change)[:, :, None, None] * (
        jones[first] @ source[:, None] @ np.conj(np.swapaxes(jones[second], -1, -2))
    )
    vis = vis.reshape(time.size, N_CHAN, 4)
    vis += 1e-4 * (rng.normal(size=vis.shape) + 1j * rng.normal(size=vis.shape))
    table.putcol("DATA", vis.transpose(2, 1, 0))
    table.close()
    return source


def _parallactic_angle(time, site):
    measures, quanta = casatools.measures(), casatools.quanta()
    measures.doframe(site)
    angle = {}
    for moment in np.unique(time):
        measures.doframe(measures.epoch("UTC", quanta.quantity(moment, "s")))
        angle[moment] = measures.posangle(
            measures.direction("ICRS", *(f"{a}rad" for a in SOURCE)),
            measures.direction("AZEL", "0deg", "90deg"),
        )["value"]
    return np.radians([angle[moment] for moment in time])


def test_calibration_gives_the_source_in_the_frame_of_the_feeds(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = _simulate("sim.ms")
    names = (
        "phase",
        "bandpass",
        "first_gain",
        "cross_phase",
        "second_gain",
        "leakage",
        "gain",
    )
    calibrate_alma(
        {
            "ms_name": "sim.ms",
            "dwells_name": "sim.dwells.ms",
            "refant": None,
            "overwrite": False,
            **{f"{name}_cal_name": f"sim.{name}" for name in names},
        },
        MessageBoard(),
    )
    table = casatools.table()
    table.open("sim.ms")
    vis = table.getcol("CORRECTED_DATA").transpose(2, 1, 0)
    flag = table.getcol("FLAG")
    table.close()
    assert not flag.any()
    difference = vis.mean(axis=1).reshape(-1, 2, 2) - source
    assert np.abs(difference).max() < 1e-3


def test_phases_of_the_radiometers_are_applied(tmp_path, monkeypatch):
    from casatasks import gencal

    monkeypatch.chdir(tmp_path)
    _simulate("raw.ms")
    phases = 20.0 * np.arange(N_ANT)
    for antenna, phase in enumerate(phases):
        gencal(
            vis="raw.ms",
            caltable="path.cal",
            caltype="ph",
            antenna=str(antenna),
            parameter=[phase],
        )
    _apply_phases("raw.ms", "out.ms", "path.cal", "0:2~5", MessageBoard())

    data = {}
    table = casatools.table()
    for name in ("raw.ms", "out.ms"):
        table.open(name)
        data[name] = table.getcol("DATA")
        first, second = table.getcol("ANTENNA1"), table.getcol("ANTENNA2")
        table.close()
    expected = data["raw.ms"][:, 2:6] * np.exp(
        -1j * np.radians(phases[first] - phases[second])
    )
    np.testing.assert_allclose(data["out.ms"], expected, atol=1e-5)


def test_factor_on_the_radiometer_phases(tmp_path, monkeypatch):
    from casatasks import gaincal

    monkeypatch.chdir(tmp_path)
    _simulate("raw.ms")
    table = casatools.table()
    table.open("raw.ms", nomodify=False)
    time, first, second = (
        table.getcol(column) for column in ("TIME", "ANTENNA1", "ANTENNA2")
    )
    times, sample = np.unique(time, return_inverse=True)
    dwell = np.cumsum(np.diff(times, prepend=0) > 60)[sample]
    phase = np.radians(20) * np.random.default_rng(5).normal(size=(99, N_ANT))
    change = phase[dwell, first] - phase[dwell, second]
    data = np.array([1, 0, 0, 1])[:, None, None] * np.ones((N_CHAN, time.size))
    table.putcol("DATA", data * np.exp(1j * change))
    table.close()
    gaincal(
        vis="raw.ms",
        caltable="path.cal",
        solint="int",
        refant="0",
        calmode="p",
        smodel=[1, 0, 0, 0],
    )
    table.open("raw.ms", nomodify=False)
    table.putcol("DATA", data * np.exp(0.6j * change))
    table.close()
    assert np.isclose(find_radiometer_scale("raw.ms", "path.cal", 0), 0.6, atol=1e-3)


def test_asdm_of_alma(tmp_path):
    assert not is_alma_asdm(tmp_path)
    exec_block = tmp_path / "ExecBlock.xml"
    exec_block.write_text("<row><telescopeName>EVLA</telescopeName></row>")
    assert not is_alma_asdm(tmp_path)
    exec_block.write_text("<row><telescopeName>ALMA</telescopeName></row>")
    assert is_alma_asdm(tmp_path)
