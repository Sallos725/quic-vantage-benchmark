"""Invariances of the post-hoc preprocessing variants (scripts/normalize_controlled.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import normalize_controlled as nc  # noqa: E402

from quic_p2s.data.perturb import add_turnaround_delay  # noqa: E402
from quic_p2s.data.preprocess import PPI_DIR_POS, PPI_IPT_POS, PPI_SIZE_POS  # noqa: E402


def flows(n: int = 50, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ppi = np.zeros((n, 3, 30), np.float32)
    ppi[:, PPI_IPT_POS, 1:] = rng.exponential(5.0, (n, 29))
    ppi[:, PPI_DIR_POS] = rng.choice([-1.0, 1.0], (n, 30))
    ppi[:, PPI_DIR_POS, 0] = 1.0
    ppi[:, PPI_SIZE_POS] = rng.integers(40, 1400, (n, 30))
    return ppi


@pytest.mark.parametrize("side", ["client", "server"])
@pytest.mark.parametrize("delay", [20.0, 100.0])
def test_turn_shift_cancels_a_delay_on_either_kind_of_turnaround(side, delay):
    x = flows()
    offset = {"to_client": 3.0, "to_server": 7.0}
    np.testing.assert_allclose(nc.turn_shift(add_turnaround_delay(x, delay, side), offset), nc.turn_shift(x, offset), atol=1e-3)


def test_turn_shift_keeps_sizes_directions_and_non_negative_gaps():
    x = flows()
    out = nc.turn_shift(x, {"to_client": 0.0, "to_server": 0.0})
    np.testing.assert_array_equal(out[:, PPI_DIR_POS], x[:, PPI_DIR_POS])
    np.testing.assert_array_equal(out[:, PPI_SIZE_POS], x[:, PPI_SIZE_POS])
    assert (out[:, PPI_IPT_POS] >= 0).all() and (out[:, PPI_IPT_POS, 0] == 0).all()
    same_direction = ~np.logical_or(*nc._turns(x[:, PPI_DIR_POS]).values())
    np.testing.assert_array_equal(out[:, PPI_IPT_POS][same_direction], x[:, PPI_IPT_POS][same_direction])


def test_per_direction_ignores_how_a_delay_reorders_the_two_directions():
    def flow(client_times, server_times):
        packets = sorted([(t, 1.0, 100 + k) for k, t in enumerate(client_times)]
                         + [(t, -1.0, 200 + k) for k, t in enumerate(server_times)])
        times = np.array([t for t, _, _ in packets])
        ppi = np.zeros((1, 3, 30), np.float32)
        ppi[0, PPI_IPT_POS, : len(times)] = np.diff(times, prepend=times[0])
        ppi[0, PPI_DIR_POS, : len(times)] = [d for _, d, _ in packets]
        ppi[0, PPI_SIZE_POS, : len(times)] = [s for _, _, s in packets]
        return ppi

    client = [0.0, 1.0, 2.0, 20.0]
    a = flow(client, [1.5, 3.0])
    b = flow(client, [11.5, 13.0])  # the server packets 10 ms later: a different interleaving
    assert not np.array_equal(a[0, PPI_DIR_POS], b[0, PPI_DIR_POS])
    out = nc.per_direction(a)
    np.testing.assert_allclose(out, nc.per_direction(b), atol=1e-5)
    np.testing.assert_array_equal(out[0, PPI_DIR_POS, :6], [1, 1, 1, 1, -1, -1])
    np.testing.assert_allclose(out[0, PPI_IPT_POS, :6], [0, 1, 1, 18, 0, 1.5])
    np.testing.assert_array_equal(out[0, PPI_SIZE_POS, :6], [100, 101, 102, 103, 200, 201])
    assert (out[0, :, 6:] == 0).all()
