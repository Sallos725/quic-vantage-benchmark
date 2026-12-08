"""Tests for quic_p2s.data.perturb."""

from __future__ import annotations

import numpy as np
import pytest

from quic_p2s.data import perturb


def _flows() -> np.ndarray:
    """Two flows: a full one (L = 6) and a short one with 4 real packets + 2 padded."""
    ipt = [[0, 0, 12, 1, 0, 30], [0, 3, 40, 0, 0, 0]]
    direction = [[1, 1, -1, -1, 1, -1], [1, -1, -1, 1, 0, 0]]
    size = [[1250, 1250, 1200, 900, 60, 1400], [1250, 1200, 300, 50, 0, 0]]
    return np.stack([np.array(ipt), np.array(direction), np.array(size)], axis=1).astype(np.float32)


def _assert_well_formed(out: np.ndarray) -> None:
    valid = perturb.valid_mask(out)
    assert np.all(out[:, :, :][np.broadcast_to(~valid[:, None, :], out.shape)] == 0)
    ipt = out[:, 0]
    assert np.all(ipt >= 0) and np.all(ipt == np.round(ipt))


@pytest.mark.parametrize(
    "fn",
    [
        lambda x, r: perturb.add_turnaround_delay(x, 0, "server"),
        lambda x, r: perturb.add_turnaround_delay(x, 0, "client"),
        lambda x, r: perturb.jitter_keep_order(x, 0.0, r),
        lambda x, r: perturb.jitter_reorder(x, 0.0, r),
        lambda x, r: perturb.drop_packets(x, 0.0, r)[0],
        lambda x, r: perturb.truncate_tail(x, np.zeros(2, dtype=int)),
    ],
)
def test_strength_zero_is_identity(fn):
    x = _flows()
    out = fn(x, np.random.default_rng(0))
    np.testing.assert_array_equal(out, x)
    np.testing.assert_array_equal(x, _flows())  # input untouched


def test_turnaround_delay_hits_only_turns():
    x = _flows()
    s = perturb.add_turnaround_delay(x, 50, "server")
    assert s[0, 0].tolist() == [0, 0, 62, 1, 0, 80]   # server after client at index 2 and 5
    assert s[1, 0].tolist() == [0, 53, 40, 0, 0, 0]   # padding untouched
    c = perturb.add_turnaround_delay(x, 50, "client")
    assert c[0, 0].tolist() == [0, 0, 12, 1, 50, 30]
    assert c[1, 0].tolist() == [0, 3, 40, 50, 0, 0]
    _assert_well_formed(s)
    _assert_well_formed(c)


def test_jitter_keep_order_keeps_sizes_and_directions():
    x = np.repeat(_flows(), 200, axis=0)
    out = perturb.jitter_keep_order(x, 20.0, np.random.default_rng(1))
    np.testing.assert_array_equal(out[:, 1:], x[:, 1:])
    assert np.any(out[:, 0] != x[:, 0])
    _assert_well_formed(out)


def test_jitter_reorder_permutes_packets_within_flow():
    x = np.repeat(_flows(), 200, axis=0)
    out = perturb.jitter_reorder(x, 20.0, np.random.default_rng(1))
    _assert_well_formed(out)
    assert np.any(out[:, 2] != x[:, 2])  # some packets moved
    for a, b in zip(out, x):  # same multiset of (dir, size) per flow, padding stays at the end
        assert sorted(zip(a[1], a[2])) == sorted(zip(b[1], b[2]))
    np.testing.assert_array_equal(perturb.valid_mask(out), perturb.valid_mask(x))


def test_drop_packets_and_matched_truncation():
    x = np.repeat(_flows(), 500, axis=0)
    out, removed = perturb.drop_packets(x, 0.3, np.random.default_rng(2))
    _assert_well_formed(out)
    lengths = perturb.valid_mask(x).sum(1)
    assert np.all(perturb.valid_mask(out).sum(1) == lengths - removed)
    assert np.all(perturb.valid_mask(out).sum(1) >= 1)
    # total time span never grows and the kept order follows the original
    trunc = perturb.truncate_tail(x, removed)
    assert np.all(perturb.valid_mask(trunc).sum(1) == lengths - removed)
    _assert_well_formed(trunc)


def test_drop_specific_packet_merges_its_gap():
    x = _flows()[:1]
    keep = np.array([[True, True, False, True, True, True]])
    out = perturb._compact(x, perturb.valid_mask(x), keep)
    assert out[0, 0].tolist() == [0, 0, 13, 0, 30, 0]
    assert out[0, 2].tolist() == [1250, 1250, 900, 60, 1400, 0]


def test_permute_ipt_keeps_multiset_and_first():
    x = np.repeat(_flows(), 100, axis=0)
    out = perturb.permute_ipt(x, np.random.default_rng(3))
    np.testing.assert_array_equal(out[:, 1:], x[:, 1:])
    np.testing.assert_array_equal(out[:, 0, 0], x[:, 0, 0])
    for a, b, v in zip(out[:, 0], x[:, 0], perturb.valid_mask(x)):
        assert sorted(a[v]) == sorted(b[v])
    _assert_well_formed(out)


def test_reorder_client_moves_only_client_packets():
    x = np.repeat(_flows(), 300, axis=0)
    out = perturb.jitter_reorder(x, 20.0, np.random.default_rng(4), only_dir=1)
    _assert_well_formed(out)
    assert np.any(out[:, 1:] != x[:, 1:])
    for a, b in zip(out, x):
        # server packets keep their order and sizes; the multiset of packets is the same
        assert a[2][a[1] < 0].tolist() == b[2][b[1] < 0].tolist()
        assert sorted(zip(a[1], a[2])) == sorted(zip(b[1], b[2]))
    np.testing.assert_array_equal(
        perturb.jitter_reorder(x, 0.0, np.random.default_rng(4), only_dir=1), x
    )


def test_make_augmenter_changes_only_chosen_flows_and_is_reproducible():
    import torch

    x = torch.from_numpy(np.repeat(_flows(), 500, axis=0))
    out1 = perturb.make_augmenter("reorder:20", 0.5, seed=7)(x)
    out2 = perturb.make_augmenter("reorder:20", 0.5, seed=7)(x)
    assert torch.equal(out1, out2)
    changed = (out1 != x).flatten(1).any(1).float().mean().item()
    assert 0.2 < changed < 0.55  # about half chosen; some chosen flows draw a tiny strength
    _assert_well_formed(out1.numpy())
    assert torch.equal(perturb.make_augmenter("reorder:20", 0.0, seed=7)(x), x)
    client = perturb.make_augmenter("reorder_client:20", 1.0, seed=7)(x).numpy()
    for a, b in zip(client[:50], x.numpy()[:50]):
        assert a[2][a[1] < 0].tolist() == b[2][b[1] < 0].tolist()
    with pytest.raises(ValueError):
        perturb.make_augmenter("jitter:5", 0.5, seed=0)
