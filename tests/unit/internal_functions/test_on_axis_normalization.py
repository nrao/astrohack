import numpy as np
import pytest

from astrohack.utils.on_axis_normalization import normalize_on_axis, number_dwells

MAP_ANTS = (0, 3, 4)
REF_ANTS = ((1, 2),) * 3
BASELINES = ((0, 1), (0, 2), (1, 3), (2, 3), (1, 4), (2, 4))
POL = ["RR", "RL", "LR", "LL"]
DWELL_TIMES = np.array([-1.0, 1.0, 99.0, 101.0])
MAP_TIMES = np.arange(10.0, 90.0)


def _random_matrix(rng, size, *shape):
    real, imag = rng.normal(scale=size, size=(2, *shape, 2, 2))
    return real + 1j * imag


def _hermitian(matrix):
    return np.conj(np.swapaxes(matrix, -1, -2))


def _observe(times, change, source, beam=None):
    """Visibilities of all baselines, with a leakage and gain of the mapping antennas that change with time"""
    jones = {1: np.eye(2), 2: np.eye(2)}
    for ant in MAP_ANTS:
        jones[ant] = np.linalg.inv(
            np.eye(2) + (times[:, None, None] - 50) / 50 * change[ant]
        )
        if beam is not None:
            jones[ant] = jones[ant] @ beam[ant]
    vis = [
        np.broadcast_to(
            jones[first] @ source @ _hermitian(jones[second]), (times.size, 2, 2)
        )
        for first, second in BASELINES
    ]
    ant1, ant2 = np.repeat(BASELINES, times.size, axis=0).T
    return {
        "vis": np.concatenate(vis).reshape(-1, 4),
        "ant1": ant1,
        "ant2": ant2,
        "time": np.tile(times, len(BASELINES)),
    }


@pytest.fixture
def observation():
    rng = np.random.default_rng(5)
    source = 9.0 * np.array([[1.0, 0.1 - 0.05j], [0.1 + 0.05j, 0.98]])
    # The median over the antennas is 1
    change = {0: _random_matrix(rng, 0.03), 4: np.zeros((2, 2))}
    change[3] = -change[0]
    beam = {ant: _random_matrix(rng, 0.3, MAP_TIMES.size) for ant in MAP_ANTS}
    dwells = _observe(DWELL_TIMES, change, source)
    dwells["weight"] = np.ones(dwells["vis"].shape)
    dwells["dwell"] = np.where(dwells["time"] < 50, 1, 3)
    return beam, dwells, _observe(MAP_TIMES, change, source, beam)


def _normalize(dwells, rows, flag=None, pol=POL):
    order = [POL.index(product) for product in pol]
    vis = np.repeat(rows["vis"][:, None, order], 3, axis=1)
    flag = np.zeros(vis.shape, dtype=bool) if flag is None else flag
    dwells = dwells | {key: dwells[key][:, order] for key in ("vis", "weight")}
    vis, flag = normalize_on_axis(
        vis,
        flag,
        rows["ant1"],
        rows["ant2"],
        rows["time"],
        dwells,
        MAP_ANTS,
        REF_ANTS,
        pol,
    )
    return vis[..., np.argsort(order)], flag


@pytest.mark.parametrize("pol", [POL, ["LL", "RR", "RL", "LR"]])
def test_normalization_returns_the_beam_of_the_mapping_antenna(observation, pol):
    beam, dwells, rows = observation
    vis, flag = _normalize(dwells, rows, pol=pol)

    assert not flag.any()
    vis = vis.reshape(len(BASELINES), MAP_TIMES.size, 3, 2, 2)
    for (first, second), baseline in zip(BASELINES, vis, strict=True):
        expected = beam[first] if first in MAP_ANTS else _hermitian(beam[second])
        for chan in range(3):
            np.testing.assert_allclose(baseline[:, chan], expected, atol=1e-5)


def test_crossings_of_a_star_map():
    """The polarization of the source turns, and the amplitude on axis depends on the distance from the source"""
    rng = np.random.default_rng(6)
    antennas = {ant: 2 * _random_matrix(rng, 0.03) for ant in (0, 3)}
    antennas[4] = np.zeros((2, 2))
    antennas[3] = -antennas[0]
    beam = {ant: _random_matrix(rng, 0.3, MAP_TIMES.size) for ant in MAP_ANTS}

    def observe(times, amplitude=1.0, beam=None):
        angle = np.radians(20) * times / MAP_TIMES[-1]
        q, u = 0.1 * np.cos(2 * angle), 0.1 * np.sin(2 * angle)
        source = np.array([[1 + q, u], [u, 1 - q]]).transpose(2, 0, 1)
        rows = _observe(times, dict.fromkeys(MAP_ANTS, np.zeros((2, 2))), source, beam)
        jones = {1: np.eye(2), 2: np.eye(2)} | {
            ant: np.eye(2) + antennas[ant] for ant in MAP_ANTS
        }
        vis = rows["vis"].reshape(len(BASELINES), times.size, 2, 2)
        vis = [
            jones[first] @ baseline @ _hermitian(jones[second]) * amplitude
            for (first, second), baseline in zip(BASELINES, vis, strict=True)
        ]
        return rows | {"vis": np.concatenate(vis).reshape(-1, 4)}

    times = np.arange(5.0, 100.0, 5.0)
    amplitude = 1 - 0.02 * rng.uniform(size=(times.size, 1, 1))
    dwells = observe(times, amplitude)
    dwells["weight"] = np.ones(dwells["vis"].shape)
    dwells["dwell"] = np.tile(np.arange(times.size), len(BASELINES))
    dwells["are_crossings"] = True
    vis, flag = _normalize(dwells, observe(MAP_TIMES, beam=beam))

    assert not flag.any()
    vis = vis[:, 0].reshape(len(BASELINES), MAP_TIMES.size, 2, 2)
    for (first, second), baseline in zip(BASELINES, vis, strict=True):
        expected = beam[first] if first in MAP_ANTS else _hermitian(beam[second])
        np.testing.assert_allclose(baseline * amplitude.mean(), expected, atol=3e-3)


def test_incomplete_data_are_flagged(observation):
    beam, dwells, rows = observation
    # No LR on axis for the first baseline, no first dwell for the second one, and one flagged sample of the third one
    dwells["weight"][:4, 2] = 0
    dwells["weight"][4:6] = 0
    flag = np.zeros((rows["time"].size, 3, 4), dtype=bool)
    flag[2 * MAP_TIMES.size, 1, 0] = True
    vis, flag = _normalize(dwells, rows, flag)

    assert flag[: MAP_TIMES.size].all()
    assert flag[2 * MAP_TIMES.size, 1].all()
    assert flag.sum() == MAP_TIMES.size * 12 + 4
    assert np.isfinite(vis[~flag]).all()


def test_all_correlations_are_needed(observation):
    _, dwells, rows = observation
    with pytest.raises(RuntimeError, match="all four correlations"):
        _normalize(dwells, rows, pol=["RR", "LL"])


def test_dwells_end_where_the_antennas_map():
    time = np.concatenate([start + 0.1 * np.arange(5) for start in (0, 1.2, 2.4)])
    order = np.random.default_rng(3).permutation(time.size)
    np.testing.assert_array_equal(
        number_dwells(time[order], 0.1), np.repeat([0, 1, 2], 5)[order]
    )
    np.testing.assert_array_equal(number_dwells(np.zeros(3), 0.1), 0)
    np.testing.assert_array_equal(number_dwells(np.array([0.0, 7.0]), 0.1), [0, 1])
