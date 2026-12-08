"""CESNET-QUIC22-compatible synthetic dataset for offline development and testing.

Yields the exact tensor layout produced by ``cesnet-datazoo`` 0.2.0 for
``CESNET_QUIC22`` with ``return_tensors=True``:
  - Dataloader batches: ``(other_fields_df, x_ppi, x_flowstats, labels)``
    where ``other_fields_df`` is an empty ``pandas.DataFrame`` (matching
    ``return_other_fields=False``), ``x_ppi`` is ``float32 [B, 3, 30]`` in
    channel order ``[IPT, DIR, SIZE]``, ``x_flowstats`` is ``float32 [B, F]``
    (default ``F=11`` matching ``DatasetConfig`` default
    ``use_packet_histograms=False``: 8 continuous + 3 boolean features; pass
    ``num_flow_stats=43`` to mimic ``use_packet_histograms=True``), and
    ``labels`` is ``int64 [B]`` over ``num_classes`` (default ``102``).

Each class has a distinct per-packet size, direction, and log-IPT prototype plus
realistic per-flow noise and variable flow lengths (zero-padded at the tail),
making the dataset genuinely learnable both with and without flow statistics and
even under early-packet truncation (``max_packets=5`` or ``10``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from quic_p2s.data.preprocess import (
    MAX_PACKET_SIZE,
    PPI_DIR_POS,
    PPI_IPT_POS,
    PPI_MAX_LEN,
    PPI_NUM_CHANNELS,
    PPI_SIZE_POS,
)

DEFAULT_NUM_CLASSES = 102
DEFAULT_FLOWSTATS_DIM = 11  # 8 continuous + 3 boolean (DatasetConfig default)
PHIST_FLOWSTATS_DIM = 43  # 11 + 4 * 8 packet histogram bins


@dataclass
class DataBundle:
    """Standard container returned by both synthetic and CESNET data loaders."""

    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader | None
    num_classes: int
    num_flow_stats: int
    ppi_prescaled: bool = False
    flowstats_prescaled: bool = False
    class_names: list[str] | None = None


def cesnet_compatible_collate(
    samples: list[tuple[Tensor, Tensor, Tensor]],
) -> tuple[pd.DataFrame, Tensor, Tensor, Tensor]:
    """Collate single samples into the exact 4-tuple yielded by cesnet-datazoo."""
    ppis, flowstats, labels = zip(*samples)
    return (
        pd.DataFrame(),
        torch.stack(ppis, dim=0),
        torch.stack(flowstats, dim=0),
        torch.stack(labels, dim=0),
    )


class SyntheticQUICDataset(Dataset):
    """Learnable, deterministic synthetic dataset matching CESNET-QUIC22 layout.

    Parameters
    ----------
    num_samples:
        Number of flows in this split.
    num_classes:
        Number of application classes (default ``102``, matching CESNET-QUIC22).
    num_flow_stats:
        Number of flow-level statistics features (default ``11``, matching
        ``DatasetConfig`` default for CESNET-QUIC22; use ``43`` to match
        ``use_packet_histograms=True``).
    ppi_len:
        Sequence length of PPI tensors (default ``30``, matching ``PPI_MAX_LEN``).
    seed:
        Random seed controlling flow sampling for this split.
    prototype_seed:
        Random seed controlling class prototypes. Share the same
        ``prototype_seed`` across train/val/test splits so all splits come from
        the same class distributions. Defaults to ``0``.
    """

    def __init__(
        self,
        num_samples: int = 8192,
        num_classes: int = DEFAULT_NUM_CLASSES,
        num_flow_stats: int = DEFAULT_FLOWSTATS_DIM,
        ppi_len: int = PPI_MAX_LEN,
        seed: int = 42,
        prototype_seed: int = 0,
    ) -> None:
        super().__init__()
        if num_samples < 1:
            raise ValueError(f"num_samples must be >= 1, got {num_samples}")
        if num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {num_classes}")
        if num_flow_stats < 1:
            raise ValueError(f"num_flow_stats must be >= 1, got {num_flow_stats}")
        if ppi_len < 1:
            raise ValueError(f"ppi_len must be >= 1, got {ppi_len}")

        self.num_samples = num_samples
        self.num_classes = num_classes
        self.num_flow_stats = num_flow_stats
        self.ppi_len = ppi_len
        self.seed = seed
        self.prototype_seed = prototype_seed

        self.ppi, self.flowstats, self.labels = self._generate()

    def _generate(self) -> tuple[Tensor, Tensor, Tensor]:
        proto_rng = np.random.default_rng(self.prototype_seed)
        sample_rng = np.random.default_rng(self.seed)

        c = self.num_classes
        n = self.num_samples
        t_len = self.ppi_len
        f_dim = self.num_flow_stats

        # Per-class prototypes (shared across splits via prototype_seed)
        # 1. Packet size prototypes (bytes in [60, 1460]) with rich early-packet signature
        size_proto = proto_rng.uniform(80.0, 1420.0, size=(c, t_len)).astype(np.float32)
        # QUIC Initial packet (slot 0) is typically >= 1200 bytes
        size_proto[:, 0] = proto_rng.uniform(1200.0, 1400.0, size=(c,)).astype(np.float32)

        # 2. Direction probabilities P(dir == +1) per class & packet position
        # Strong per-class directional templates in {-1, +1}
        dir_prob_proto = proto_rng.choice(
            np.array([0.08, 0.25, 0.75, 0.92], dtype=np.float32),
            size=(c, t_len),
        )
        dir_prob_proto[:, 0] = 1.0  # Client initiates QUIC handshake (+1)

        # 3. Log-IPT prototypes (ms): log1p(ipt) in [0.2, 6.0]
        log_ipt_proto = proto_rng.uniform(0.3, 5.5, size=(c, t_len)).astype(np.float32)
        log_ipt_proto[:, 0] = 0.0  # First packet has IPT = 0

        # 4. Class-specific mean flow lengths in [8, ppi_len]
        min_len = min(5, t_len)
        len_low = min(8, t_len)
        len_mean_proto = proto_rng.uniform(len_low, float(t_len), size=(c,)).astype(np.float32)

        # 5. Class-specific flow-level multipliers / end-reason preferences
        flow_scale_proto = proto_rng.uniform(1.0, 8.0, size=(c,)).astype(np.float32)
        endreason_proto = proto_rng.dirichlet(np.full(3, 0.4), size=c).astype(np.float32)
        extra_fs_proto = proto_rng.uniform(0.0, 1.0, size=(c, max(0, f_dim - 11))).astype(
            np.float32
        )

        # Draw balanced-ish class labels deterministically
        base_labels = np.arange(n, dtype=np.int64) % c
        sample_rng.shuffle(base_labels)
        labels_np = base_labels

        # Sample variable flow lengths per flow
        lengths = np.rint(
            len_mean_proto[labels_np] + sample_rng.normal(0.0, 3.0, size=n)
        ).astype(np.int64)
        lengths = np.clip(lengths, min_len, t_len)

        # Valid packet mask [N, L]
        positions = np.arange(t_len, dtype=np.int64)[None, :]
        valid_mask = positions < lengths[:, None]

        # Sample packet sizes with realistic noise
        sizes = size_proto[labels_np] + sample_rng.normal(0.0, 75.0, size=(n, t_len)).astype(
            np.float32
        )
        sizes = np.clip(sizes, 1.0, MAX_PACKET_SIZE)

        # Sample packet directions in {-1.0, +1.0}
        u_dir = sample_rng.random(size=(n, t_len), dtype=np.float32)
        dirs = np.where(u_dir < dir_prob_proto[labels_np], 1.0, -1.0).astype(np.float32)

        # Sample IPTs (ms, >= 0) from log-normal around class log-IPT prototype
        log_ipts = log_ipt_proto[labels_np] + sample_rng.normal(
            0.0, 0.45, size=(n, t_len)
        ).astype(np.float32)
        ipts = np.expm1(np.clip(log_ipts, 0.0, 11.0)).astype(np.float32)
        ipts[:, 0] = 0.0

        # Apply zero-padding for positions >= flow length
        sizes = np.where(valid_mask, sizes, 0.0)
        dirs = np.where(valid_mask, dirs, 0.0)
        ipts = np.where(valid_mask, ipts, 0.0)

        # Assemble PPI tensor [N, 3, L] in exact CESNET-QUIC22 order [IPT, DIR, SIZE]
        ppi_np = np.zeros((n, PPI_NUM_CHANNELS, t_len), dtype=np.float32)
        ppi_np[:, PPI_IPT_POS, :] = ipts
        ppi_np[:, PPI_DIR_POS, :] = dirs
        ppi_np[:, PPI_SIZE_POS, :] = sizes

        # Derive realistic CESNET-QUIC22 flowstats [N, F]:
        # [BYTES, BYTES_REV, PACKETS, PACKETS_REV, DURATION, PPI_LEN, PPI_ROUNDTRIPS, PPI_DURATION,
        #  FLOW_ENDREASON_IDLE, FLOW_ENDREASON_ACTIVE, FLOW_ENDREASON_OTHER, (optional phist...)]
        fwd_mask = valid_mask & (dirs > 0)
        rev_mask = valid_mask & (dirs < 0)

        scale = flow_scale_proto[labels_np] * sample_rng.uniform(0.8, 1.2, size=n).astype(
            np.float32
        )
        bytes_fwd = (sizes * fwd_mask).sum(axis=1) * scale
        bytes_rev = (sizes * rev_mask).sum(axis=1) * scale
        pkts_fwd = np.maximum(1.0, fwd_mask.sum(axis=1) * scale)
        pkts_rev = rev_mask.sum(axis=1) * scale
        ppi_dur_sec = ipts.sum(axis=1) / 1000.0
        duration_sec = ppi_dur_sec * scale + sample_rng.uniform(0.0, 0.05, size=n).astype(
            np.float32
        )
        ppi_len_feat = lengths.astype(np.float32)
        # Roundtrips = count of direction changes among valid packets
        dir_changes = (
            (dirs[:, 1:] != dirs[:, :-1]) & valid_mask[:, 1:] & valid_mask[:, :-1]
        ).sum(axis=1)
        ppi_roundtrips = np.ceil(dir_changes / 2.0).astype(np.float32)

        # One-hot end-reason flags
        end_probs = endreason_proto[labels_np]
        cdf = np.cumsum(end_probs, axis=1)
        u_end = sample_rng.random(size=(n, 1), dtype=np.float32)
        end_idx = (u_end > cdf).sum(axis=1).clip(0, 2)
        end_onehot = np.eye(3, dtype=np.float32)[end_idx]

        core_flowstats = np.column_stack(
            [
                bytes_fwd,
                bytes_rev,
                pkts_fwd,
                pkts_rev,
                duration_sec,
                ppi_len_feat,
                ppi_roundtrips,
                ppi_dur_sec,
                end_onehot,
            ]
        ).astype(np.float32)

        if f_dim <= core_flowstats.shape[1]:
            flowstats_np = core_flowstats[:, :f_dim]
        else:
            extra = extra_fs_proto[labels_np] + sample_rng.normal(
                0.0, 0.1, size=(n, f_dim - core_flowstats.shape[1])
            ).astype(np.float32)
            extra = np.clip(extra, 0.0, 1.0)
            flowstats_np = np.concatenate([core_flowstats, extra], axis=1).astype(np.float32)

        return (
            torch.from_numpy(ppi_np),
            torch.from_numpy(flowstats_np),
            torch.from_numpy(labels_np),
        )

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor, Tensor]:
        return self.ppi[idx], self.flowstats[idx], self.labels[idx]


def make_synthetic_dataloaders(
    train_samples: int = 8192,
    val_samples: int = 2048,
    test_samples: int = 0,
    num_classes: int = DEFAULT_NUM_CLASSES,
    num_flow_stats: int = DEFAULT_FLOWSTATS_DIM,
    batch_size: int = 256,
    test_batch_size: int = 512,
    seed: int = 42,
    num_workers: int = 0,
    cesnet_tuple_format: bool = True,
) -> DataBundle:
    """Create deterministic train/val/(optional test) DataLoaders on SyntheticQUICDataset."""
    train_ds = SyntheticQUICDataset(
        num_samples=train_samples,
        num_classes=num_classes,
        num_flow_stats=num_flow_stats,
        seed=seed,
        prototype_seed=seed,
    )
    val_ds = SyntheticQUICDataset(
        num_samples=val_samples,
        num_classes=num_classes,
        num_flow_stats=num_flow_stats,
        seed=seed + 1000,
        prototype_seed=seed,
    )

    collate_fn: Any = cesnet_compatible_collate if cesnet_tuple_format else None
    gen = torch.Generator()
    gen.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=len(train_ds) >= batch_size,
        num_workers=num_workers,
        collate_fn=collate_fn,
        generator=gen,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=test_batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
    )

    test_loader: DataLoader | None = None
    if test_samples > 0:
        test_ds = SyntheticQUICDataset(
            num_samples=test_samples,
            num_classes=num_classes,
            num_flow_stats=num_flow_stats,
            seed=seed + 2000,
            prototype_seed=seed,
        )
        test_loader = DataLoader(
            test_ds,
            batch_size=test_batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=num_workers,
            collate_fn=collate_fn,
        )

    class_names = [f"quic_app_{i:03d}" for i in range(num_classes)]
    return DataBundle(
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        num_classes=num_classes,
        num_flow_stats=num_flow_stats,
        ppi_prescaled=False,
        flowstats_prescaled=False,
        class_names=class_names,
    )
