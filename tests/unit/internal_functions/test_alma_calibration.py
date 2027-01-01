import numpy as np
import pytest

from astrohack.utils.alma_calibration import (
    _apply_phases,
    _mean_stokes,
    average_gain_amplitudes,
    calibrate_alma,
    find_channel_response,
    find_faulty_integrations,
    find_map_windows,
    find_radiometer_scale,
    is_alma_asdm,
    mark_crossings,
    repair_receptor_angles,
)
from astrohack.utils.pipeline_support import MessageBoard

casatools = pytest.importorskip("casatools")

N_ANT, N_CHAN = 8, 8
STOKES = np.array([1.0, 0.02, -0.035, 0.0])
RECEPTOR_ANGLE = np.radians(-10)
SOURCE = (np.radians(291.21), np.radians(-29.24))
LEAKAGE = 0.02


def _simulate(name, dwell=4, integration=1, intent="MAP_ANTENNA_SURFACE#REFERENCE"):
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
        integrationtime=f"{integration}s",
        usehourangle=True,
        referencetime=measures.epoch("UTC", "2018/10/04"),
    )
    for hour_angle in (-2.3, -0.6, 1.0):
        for i_dwell in range(6):
            start = hour_angle * 3600 + 120 * i_dwell
            simulator.observe(
                sourcename="J1924-2914",
                spwname="B3",
                starttime=f"{start}s",
                stoptime=f"{start + dwell}s",
                state_obs_mode=intent,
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


@pytest.mark.parametrize("dwell, integration", [(4, 1), (0.4, 0.1)])
def test_calibration_gives_the_source_in_the_frame_of_the_feeds(
    tmp_path, monkeypatch, dwell, integration
):
    monkeypatch.chdir(tmp_path)
    source = _simulate("sim.ms", dwell, integration)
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
    table.open("path.cal", nomodify=False)  # dwells without radiometer data
    solved = np.searchsorted(times, table.getcol("TIME") - 0.5)
    numbers = np.cumsum(np.diff(times, prepend=0) > 60)[solved]
    table.removerows(np.flatnonzero(numbers % 5 == 2).tolist())
    table.close()
    noise = np.random.default_rng(6).normal(0, 0.35, (99, N_ANT, N_ANT))
    noise = noise[dwell, first, second]
    scales = []
    for sign in (0, 1, -1):
        table.open("raw.ms", nomodify=False)
        table.putcol("DATA", data * np.exp(1j * (0.6 * change + sign * noise)))
        table.close()
        scales.append(find_radiometer_scale("raw.ms", "path.cal", 0))
    assert np.isclose(scales[0], 0.6, atol=1e-3)
    assert np.isclose(np.mean(scales[1:]), 0.6, atol=0.05)


def test_crossings_of_a_star_map_are_the_dwells(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _simulate("raw.ms", 20, 0.5, "MAP_ANTENNA_SURFACE#MIXED")
    table = casatools.table()
    table.open("raw.ms")
    time = table.getcol("TIME")
    table.close()
    times = np.unique(time)
    starts = times[np.diff(times, prepend=0) > 60]
    cut = np.searchsorted(starts, times, side="right") - 1
    # Antennas 0, 1 and 3 scan through the source, 2 is parked, and the others observe the source. Antenna 3 is broken
    speed, parked, limit = 1e-5, 1e-3, 1.2e-5
    along = speed * (times - starts[cut] - 9)
    offset = np.zeros((N_ANT, 2, times.size))
    offset[[0, 1, 3]] = along * np.array([np.cos(cut), np.sin(cut)])
    offset[2] = parked
    table.open("raw.ms/POINTING", nomodify=False)
    table.removerows(list(range(table.nrows())))
    table.addrows(N_ANT * times.size)
    table.putcol("ANTENNA_ID", np.repeat(np.arange(N_ANT), times.size))
    table.putcol("TIME", np.tile(times, N_ANT))
    values = offset.transpose(1, 0, 2).reshape(2, 1, -1)
    source = np.array([-1.0, 0.1])[:, None, None]
    azimuth = values[:1] / np.cos(source[1] + values[1:])
    table.putcol("TARGET", source * np.ones_like(values))
    direction = source + np.concatenate([azimuth, values[1:]])
    direction[1, :, 3 * times.size : 4 * times.size] = 1.0
    table.putcol("DIRECTION", direction)
    if "POINTING_OFFSET" not in table.colnames():
        table.addcols(
            {"POINTING_OFFSET": table.getcoldesc("DIRECTION") | {"comment": ""}}
        )
    # The command is missing in the first second of a cut, when the antennas already scan
    scans = np.isin(np.arange(N_ANT), [0, 1, 3])
    missing = np.outer(scans, (cut == 1) & (times < starts[1] + 1)).ravel()
    table.putcol("POINTING_OFFSET", np.where(missing, 0, values))
    table.close()

    mark_crossings("raw.ms", limit)
    table.open("raw.ms/STATE")
    intents = table.getcol("OBS_MODE")
    table.close()
    table.open("raw.ms")
    is_dwell = np.array(["REFERENCE" in intents[i] for i in table.getcol("STATE_ID")])
    table.close()
    expected = (np.abs(along) < limit)[np.searchsorted(times, time)]
    assert 0 < expected.sum() < expected.size
    np.testing.assert_array_equal(is_dwell, expected)


def test_loss_in_the_mean_over_the_channels():
    rng = np.random.default_rng(6)
    n_chan = 58
    chan = np.linspace(-0.5, 0.5, n_chan)[:, None]
    delay = rng.normal(0, 0.03, (2, 1, N_ANT))
    delay[0] += 0.35  # turns, between X and Y
    phase = rng.uniform(-np.pi, np.pi, (2, 1, N_ANT))
    power = 1 + 0.3 * np.cos(6 * chan + rng.uniform(0, 6, (2, 1, N_ANT)))
    gain = np.exp(1j * (phase + 2 * np.pi * delay * chan))
    leakage = 0.03 * (
        rng.normal(size=(2, 2, N_ANT, N_ANT))
        + 1j * rng.normal(size=(2, 2, N_ANT, N_ANT))
    )
    signal = np.where(np.eye(2, dtype=bool)[..., None, None], 1, leakage)
    vis = np.einsum("pci,qcj,pqij->pqcij", gain, gain.conj(), signal)
    weighted = np.sqrt(power) * gain
    mean = np.einsum("pci,qcj,pqij->pqij", weighted, weighted.conj(), signal)
    mean /= np.sqrt(np.einsum("pci,qdj->pqij", power, power))
    vis[:, :, :, *np.tril_indices(N_ANT)] = 0
    for hand in range(2):
        vis[hand, hand][:, *np.diag_indices(N_ANT)] = power[hand]
    noise = 1e-3 * np.exp(2j * np.pi * rng.uniform(size=vis.shape))
    off_source = np.zeros((N_ANT, N_ANT), dtype=bool)
    off_source[0] = off_source[:, 0] = True
    off_source &= np.triu(np.ones_like(off_source), 1)
    vis = np.where(off_source, noise, vis)  # antenna 0 does not see the source
    vis[..., 5] = vis[..., 5, :] = 0  # an antenna without data

    response = find_channel_response(vis)
    kept = np.einsum("pci,qcj->pqij", response, response.conj())
    assert np.isnan(kept[..., [0, 5]]).all()
    used = np.delete(np.arange(N_ANT), [0, 5])
    kept, mean, signal = (x[:, :, used][..., used] for x in (kept, mean, signal))
    assert np.median(np.abs(kept[0, 1])) < 0.8
    # The result has the phase of each antenna and hand only
    ratio = mean / kept / signal
    closure = (
        ratio
        * np.conj(ratio[:, :, :, :1])
        * np.conj(ratio[:, :, :1] * np.conj(ratio[:, :, :1, :1]))
    )
    np.testing.assert_allclose(np.abs(ratio), 1, atol=2e-3)
    np.testing.assert_allclose(closure, 1, atol=5e-3)


def test_receptor_angles_are_repaired(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _simulate("raw.ms")
    table = casatools.table()
    table.open("raw.ms/FEED", nomodify=False)
    good = np.tile(RECEPTOR_ANGLE + np.array([[0], [np.pi / 2]]), N_ANT)
    bad = np.where(np.isin(np.arange(N_ANT), [2, 6]), [[0], [90]], good)
    table.putcol("RECEPTOR_ANGLE", bad)
    table.close()
    assert len(repair_receptor_angles("raw.ms")) == 2
    assert repair_receptor_angles("raw.ms") == []
    table.open("raw.ms/FEED")
    np.testing.assert_allclose(table.getcol("RECEPTOR_ANGLE"), good)
    table.close()


def test_faulty_integrations():
    time = np.repeat(np.arange(20), 6)
    size = np.tile([1.0, 0.9, 0.1, 0.0, 0.2, 0.8], 20)
    size[6 * 7 + 2] = 1.6
    np.testing.assert_array_equal(find_faulty_integrations(time, size), time == 7)


@pytest.mark.parametrize(
    "exposures, expected",
    [({1: 15.1, 2: 0.096}, ([2], [1])), ({1: 0.48, 2: 0.48}, ([1], []))],
)
def test_fast_windows_are_used_for_the_maps(exposures, expected):
    class Metadata:
        def scansforintent(self, _):
            return [2]

        def spwsforscan(self, _):
            return [0, 1, 2]

        def almaspws(self, tdm=False, fdm=False, chavg=False):
            return [1, 7] if tdm and fdm else [2] if chavg else []

        def exposuretime(self, _, spw):
            return {"value": exposures[spw]}

    assert find_map_windows(Metadata()) == expected


def test_gain_amplitudes_are_the_mean_of_each_scan(tmp_path, monkeypatch):
    from casatasks import gaincal

    monkeypatch.chdir(tmp_path)
    _simulate("raw.ms")
    gaincal(
        vis="raw.ms",
        caltable="gain",
        solint="int",
        refant="0",
        smodel=[1, 0, 0, 0],
    )
    table = casatools.table()
    gains = []
    for _ in range(2):
        table.open("gain")
        gains.append(table.getcol("CPARAM")[:, 0])
        scan, antenna = table.getcol("SCAN_NUMBER"), table.getcol("ANTENNA1")
        table.close()
        average_gain_amplitudes("gain")
    before, after = gains
    np.testing.assert_allclose(np.angle(after / before), 0, atol=1e-5)
    for i_scan, i_antenna in np.unique([scan, antenna], axis=1).T:
        rows = (scan == i_scan) & (antenna == i_antenna)
        mean = np.abs(before[:, rows]).mean(axis=1, keepdims=True)
        np.testing.assert_allclose(
            np.abs(after[:, rows]), np.broadcast_to(mean, (2, rows.sum())), rtol=1e-5
        )


@pytest.mark.parametrize("estimate", [{}, {"gains": {}}])
def test_too_little_parallactic_angle_is_an_error(estimate):
    with pytest.raises(RuntimeError, match="parallactic angle"):
        _mean_stokes(estimate)


def test_asdm_of_alma(tmp_path):
    assert not is_alma_asdm(tmp_path)
    exec_block = tmp_path / "ExecBlock.xml"
    exec_block.write_text("<row><telescopeName>EVLA</telescopeName></row>")
    assert not is_alma_asdm(tmp_path)
    exec_block.write_text("<row><telescopeName>ALMA</telescopeName></row>")
    assert is_alma_asdm(tmp_path)
