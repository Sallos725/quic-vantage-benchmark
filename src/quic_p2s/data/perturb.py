"""Simulated network conditions applied to raw PPI arrays (docs/PERTURBATION.md).

Every function takes raw PPI of shape ``(N, 3, L)`` with channel order
``[IPT, DIR, SIZE]`` (IPT in integer ms, DIR +1 client -> server / -1 server ->
client, padded slots all zero at the end of the flow) and returns a new array
of the same shape. The input is never modified. IPT stays integer ms >= 0,
padded slots stay exactly zero, and strength 0 returns the input unchanged.

Each condition changes one kind of thing:

* ``add_turnaround_delay`` - IPT only. Adds ``delay_ms`` to every gap where the
  direction turns (server after client for ``side="server"``, client after
  server for ``side="client"``). This approximates an extra round-trip delay on
  that side of the observation point; it treats every turnaround as a response.
* ``jitter_keep_order`` - IPT only. Each packet gets an extra delay drawn from
  ``U(0, max_ms)``; a packet never overtakes the one before it, so the order of
  sizes and directions is kept.
* ``jitter_reorder`` - the same delays without that rule, so packets may swap.
  Changes order (sizes, directions) and IPT. With ``only_dir=+1`` only client
  packets are delayed (like netem on the client's outgoing interface).
* ``drop_packets`` - removes each packet with probability ``p`` (loss before
  the observation point, no retransmission). The flow gets shorter and is
  zero-padded, because packets after the first ``L`` are not available.
* ``truncate_tail`` - removes the last ``n`` packets of each flow. With the
  per-flow counts from ``drop_packets`` this is the control for its shortening.
* ``permute_ipt`` - shuffles the IPT values of packets 2..n within each flow.
  Destroys timing while keeping the order of sizes and directions.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch

from quic_p2s.data.preprocess import PPI_DIR_POS, PPI_IPT_POS, PPI_SIZE_POS


def valid_mask(ppi: np.ndarray) -> np.ndarray:
    """``(N, L)`` True for real packets; padded slots have DIR == 0 or SIZE == 0."""
    return (ppi[:, PPI_DIR_POS] != 0) & (ppi[:, PPI_SIZE_POS] != 0)


def _check(ppi: np.ndarray) -> np.ndarray:
    if ppi.ndim != 3 or ppi.shape[1] != 3:
        raise ValueError(f"Expected (N, 3, L) PPI, got {ppi.shape}")
    valid = valid_mask(ppi)
    # Padding must be a suffix: once a slot is padded, every later slot is too.
    if np.any(valid[:, 1:] & ~valid[:, :-1]):
        raise ValueError("Padded slots must come after all real packets")
    return valid


def _times(ppi: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Packet times relative to the first packet (ms, float64)."""
    ipt = np.where(valid, ppi[:, PPI_IPT_POS], 0.0).astype(np.float64)
    ipt[:, 0] = 0.0
    return np.cumsum(ipt, axis=1)


def _from_times(
    ppi: np.ndarray, times: np.ndarray, direction: np.ndarray, size: np.ndarray, valid: np.ndarray
) -> np.ndarray:
    """Build PPI from packet times; IPT is the difference of floored times, first IPT kept."""
    floored = np.floor(times + 1e-9)
    ipt = np.diff(floored, axis=1, prepend=floored[:, :1])
    ipt[:, 0] = ppi[:, PPI_IPT_POS, 0]
    out = np.zeros_like(ppi)
    out[:, PPI_IPT_POS] = np.where(valid, ipt, 0.0)
    out[:, PPI_DIR_POS] = np.where(valid, direction, 0.0)
    out[:, PPI_SIZE_POS] = np.where(valid, size, 0.0)
    return out


def add_turnaround_delay(ppi: np.ndarray, delay_ms: float, side: str) -> np.ndarray:
    valid = _check(ppi)
    direction = ppi[:, PPI_DIR_POS]
    if side == "server":
        turn = (direction[:, 1:] < 0) & (direction[:, :-1] > 0)
    elif side == "client":
        turn = (direction[:, 1:] > 0) & (direction[:, :-1] < 0)
    else:
        raise ValueError(f"side must be 'server' or 'client', got {side!r}")
    out = ppi.copy()
    out[:, PPI_IPT_POS, 1:] += np.where(turn & valid[:, 1:], float(delay_ms), 0.0).astype(ppi.dtype)
    return out


def jitter_keep_order(ppi: np.ndarray, max_ms: float, rng: np.random.Generator) -> np.ndarray:
    valid = _check(ppi)
    times = _times(ppi, valid) + rng.uniform(0.0, max_ms, size=valid.shape)
    times = np.maximum.accumulate(times, axis=1)
    return _from_times(ppi, times, ppi[:, PPI_DIR_POS], ppi[:, PPI_SIZE_POS], valid)


def jitter_reorder(
    ppi: np.ndarray, max_ms: float | np.ndarray, rng: np.random.Generator, only_dir: int | None = None
) -> np.ndarray:
    """With ``only_dir`` (+1 or -1) only packets in that direction are delayed;
    they may still overtake or fall behind packets of the other direction."""
    valid = _check(ppi)
    delay = rng.uniform(0.0, max_ms, size=valid.shape)
    if only_dir is not None:
        delay = np.where(ppi[:, PPI_DIR_POS] == only_dir, delay, 0.0)
    times = _times(ppi, valid) + delay
    times = np.where(valid, times, np.inf)
    order = np.argsort(times, axis=1, kind="stable")
    take = lambda a: np.take_along_axis(a, order, axis=1)  # noqa: E731
    return _from_times(
        ppi, take(np.where(valid, times, 0.0)), take(ppi[:, PPI_DIR_POS]), take(ppi[:, PPI_SIZE_POS]), valid
    )


def _compact(ppi: np.ndarray, valid: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Keep the packets where ``keep`` is True, in order, left-aligned, zero-padded."""
    times = _times(ppi, valid)
    order = np.argsort(~keep, axis=1, kind="stable")
    take = lambda a: np.take_along_axis(a, order, axis=1)  # noqa: E731
    new_valid = np.arange(valid.shape[1])[None, :] < keep.sum(axis=1, keepdims=True)
    return _from_times(ppi, take(times), take(ppi[:, PPI_DIR_POS]), take(ppi[:, PPI_SIZE_POS]), new_valid)


def drop_packets(ppi: np.ndarray, p: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Returns the new PPI and the number of packets removed from each flow.

    A flow always keeps at least one packet: if every packet would be dropped,
    the first one is kept.
    """
    valid = _check(ppi)
    keep = valid & (rng.random(valid.shape) >= p)
    empty = ~keep.any(axis=1)
    keep[empty, 0] = valid[empty, 0]
    removed = valid.sum(axis=1) - keep.sum(axis=1)
    return _compact(ppi, valid, keep), removed


def truncate_tail(ppi: np.ndarray, n_remove: np.ndarray) -> np.ndarray:
    """Remove the last ``n_remove[i]`` packets of flow ``i`` (keeping at least one)."""
    valid = _check(ppi)
    lengths = valid.sum(axis=1)
    new_len = np.maximum(lengths - np.asarray(n_remove), np.minimum(lengths, 1))
    keep = np.arange(valid.shape[1])[None, :] < new_len[:, None]
    out = ppi.copy()
    out[~np.broadcast_to(keep[:, None, :], out.shape)] = 0.0
    return out


def permute_ipt(ppi: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    valid = _check(ppi)
    keys = rng.random(valid.shape)
    keys[:, 0] = -1.0
    keys[~valid] = 2.0
    order = np.argsort(keys, axis=1, kind="stable")
    out = ppi.copy()
    out[:, PPI_IPT_POS] = np.take_along_axis(ppi[:, PPI_IPT_POS], order, axis=1)
    return out


def shift_large_sizes_flow(
    ppi: np.ndarray,
    max_delta: int,
    rng: np.random.Generator,
    thresh: float = 1150.0,
) -> np.ndarray:
    """Flow-consistent MTU shift: shift all packets >= ``thresh`` in a flow by one shared integer delta.

    Preserves within-flow MTU consistency while teaching invariance to server-side full-size
    datagram changes (e.g., 1,252 B -> 1,200 B).
    """
    valid = _check(ppi)
    out = ppi.copy()
    if max_delta <= 0:
        return out
    sizes = out[:, PPI_SIZE_POS, :]
    mask = valid & (sizes >= thresh)
    deltas = rng.integers(-int(max_delta), int(max_delta) + 1, size=(len(ppi), 1)).astype(sizes.dtype)
    shifted = np.clip(sizes + deltas, 1100.0, 1500.0)
    sizes[mask] = shifted[mask]
    return out


def jitter_large_sizes_pkt(
    ppi: np.ndarray,
    max_delta: int,
    rng: np.random.Generator,
    thresh: float = 1150.0,
) -> np.ndarray:
    """Per-packet independent integer jitter U[-max_delta, +max_delta] on packets >= ``thresh``."""
    valid = _check(ppi)
    out = ppi.copy()
    if max_delta <= 0:
        return out
    sizes = out[:, PPI_SIZE_POS, :]
    mask = valid & (sizes >= thresh)
    n = int(mask.sum())
    if n > 0:
        noise = rng.integers(-int(max_delta), int(max_delta) + 1, size=n).astype(sizes.dtype)
        sizes[mask] = np.clip(sizes[mask] + noise, 1100.0, 1500.0)
    return out


def collapse_large_sizes(
    ppi: np.ndarray,
    target_size: float = 1200.0,
    thresh: float = 1150.0,
) -> np.ndarray:
    """Collapse all real packets with size >= ``thresh`` to ``target_size``."""
    valid = _check(ppi)
    out = ppi.copy()
    sizes = out[:, PPI_SIZE_POS, :]
    mask = valid & (sizes >= thresh)
    sizes[mask] = float(target_size)
    return out


def make_augmenter(spec: str, prob: float, seed: int) -> Callable[[torch.Tensor], torch.Tensor]:
    """Training-time augmentation of a raw PPI batch.

    Supported ``spec`` strings:
      - ``"reorder:<max_ms>"`` / ``"reorder_client:<max_ms>"``: per-flow jitter with overtaking.
      - ``"mtu_shift:<max_delta>"``: flow-consistent shift of packets >= 1150 B by one shared delta.
      - ``"size_jitter:<max_delta>"``: per-packet independent jitter on packets >= 1150 B.
      - ``"mtu_collapse:<target_size>"``: collapse packets >= 1150 B to ``target_size``.
    """
    kind, _, arg = spec.partition(":")
    supported = ("reorder", "reorder_client", "mtu_shift", "size_jitter", "mtu_collapse")
    if kind not in supported or not arg:
        raise ValueError(f"Unsupported augmentation {spec!r}")
    if not 0.0 <= prob <= 1.0:
        raise ValueError(f"prob must be in [0, 1], got {prob}")
    val = float(arg)
    only_dir = 1 if kind == "reorder_client" else None
    rng = np.random.default_rng(seed)

    def augment(ppi: torch.Tensor) -> torch.Tensor:
        x = ppi.numpy()
        chosen = rng.random(len(x)) < prob
        if not chosen.any():
            return ppi
        out = x.copy()
        if kind in ("reorder", "reorder_client"):
            strength = rng.uniform(0.0, val, size=(int(chosen.sum()), 1))
            out[chosen] = jitter_reorder(x[chosen], strength, rng, only_dir=only_dir)
        elif kind == "mtu_shift":
            out[chosen] = shift_large_sizes_flow(x[chosen], int(round(val)), rng)
        elif kind == "size_jitter":
            out[chosen] = jitter_large_sizes_pkt(x[chosen], int(round(val)), rng)
        elif kind == "mtu_collapse":
            out[chosen] = collapse_large_sizes(x[chosen], target_size=val)
        return torch.from_numpy(out)

    return augment
