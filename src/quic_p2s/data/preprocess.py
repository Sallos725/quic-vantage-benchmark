"""Shared preprocessing utilities for CESNET-QUIC22 per-packet and flow features.

Real ``cesnet-datazoo`` (0.2.0) batch layout for ``CESNET_QUIC22`` with
``return_tensors=True``:
    ``(other_fields_df, x_ppi, x_flowstats, labels)``
where:
    - ``x_ppi`` has shape ``[B, 3, 30]``, dtype ``float32``, channel order:
        * channel 0 (``PPI_IPT_POS``): inter-packet time in ms (raw >= 0, 0 if padded)
        * channel 1 (``PPI_DIR_POS``): packet direction in ``{-1, +1}`` (0 if padded)
        * channel 2 (``PPI_SIZE_POS``): packet size in bytes (raw 1..1500, 0 if padded)
    - ``x_flowstats`` has shape ``[B, F]``, dtype ``float32`` (F=11 by default in
      ``DatasetConfig`` when ``use_packet_histograms=False``, F=43 when True)
    - ``labels`` has shape ``[B]``, dtype ``int64``

By default ``DatasetConfig`` leaves ``ppi_transform=None`` and
``flowstats_transform=None``, so batches are raw (unscaled). If a caller passes
``ClipAndScalePPI`` / ``ClipAndScaleFlowstats`` to ``DatasetConfig``, set
``ppi_prescaled=True`` / ``flowstats_prescaled=True`` to avoid double-scaling.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import Tensor

PPI_IPT_POS = 0
PPI_DIR_POS = 1
PPI_SIZE_POS = 2
PPI_NUM_CHANNELS = 3
PPI_MAX_LEN = 30
MAX_PACKET_SIZE = 1500.0


def preprocess_ppi(
    ppi: Tensor,
    max_packets: int | None = None,
    ppi_prescaled: bool = False,
    max_packet_size: float = MAX_PACKET_SIZE,
) -> tuple[Tensor, Tensor]:
    """Transform raw or pre-scaled PPI tensors and build a boolean padding mask.

    Parameters
    ----------
    ppi:
        Tensor of shape ``(B, 3, L)`` with channel order ``[IPT, DIR, SIZE]``.
    max_packets:
        Optional truncation length ``k`` (e.g. 5, 10, 30). Keeps the first ``k``
        packets along the sequence dimension.
    ppi_prescaled:
        If ``True``, assumes ``cesnet-datazoo`` already applied a scaler (such as
        ``ClipAndScalePPI``) and avoids double-scaling IPT and packet sizes.
        Padding is detected strictly via ``DIR == 0`` (which is never scaled).
    max_packet_size:
        Divisor used to normalize raw packet sizes (default ``1500.0``).

    Returns
    -------
    features:
        Tensor of shape ``(B, 3, L_k)`` with channel order
        ``[ipt_feat, dir_feat, size_feat]`` and exact zeros at padded positions.
    pad_mask:
        Boolean tensor of shape ``(B, L_k)`` where ``True`` marks a padded
        (absent) packet, matching PyTorch's ``src_key_padding_mask`` convention.
    """
    if ppi.ndim != 3 or ppi.shape[1] != PPI_NUM_CHANNELS:
        raise ValueError(
            f"Expected PPI tensor of shape (B, {PPI_NUM_CHANNELS}, L), got {tuple(ppi.shape)}"
        )

    if max_packets is not None:
        if max_packets < 1:
            raise ValueError(f"max_packets must be >= 1, got {max_packets}")
        ppi = ppi[:, :, :max_packets]

    ipt = ppi[:, PPI_IPT_POS, :]
    direction = ppi[:, PPI_DIR_POS, :]
    size = ppi[:, PPI_SIZE_POS, :]

    if ppi_prescaled:
        pad_mask = direction == 0
        ipt_feat = ipt
        dir_feat = direction
        size_feat = size
    else:
        pad_mask = (direction == 0) | (size == 0)
        ipt_feat = torch.log1p(ipt.clamp(min=0.0))
        dir_feat = direction.clamp(min=-1.0, max=1.0)
        size_feat = size.clamp(min=0.0, max=max_packet_size) / max_packet_size

    features = torch.stack((ipt_feat, dir_feat, size_feat), dim=1)
    features = features.masked_fill(pad_mask.unsqueeze(1), 0.0)
    return features, pad_mask


def preprocess_flowstats(
    flowstats: Tensor,
    flowstats_prescaled: bool = False,
) -> Tensor:
    """Scale raw flow statistics safely for neural network & fp16 AMP training.

    Raw CESNET-QUIC22 flow statistics span orders of magnitude (e.g., byte counts
    up to 1e7 vs binary end-reason indicators in ``{0, 1}``). Applying signed
    ``log1p`` compresses raw values into a compact, fp16-safe range without
    requiring dataset-wide scaler fitting.
    """
    if flowstats.ndim != 2:
        raise ValueError(
            f"Expected flowstats tensor of shape (B, F), got {tuple(flowstats.shape)}"
        )
    if flowstats_prescaled:
        return flowstats
    return torch.sign(flowstats) * torch.log1p(flowstats.abs())


def unpack_batch(batch: tuple[Any, ...]) -> tuple[Tensor, Tensor, Tensor]:
    """Unpack either a 4-tuple cesnet-datazoo batch or a 3-tuple batch.

    Supported formats:
      - ``(other_fields_df, x_ppi, x_flowstats, labels)`` (real cesnet-datazoo format)
      - ``(x_ppi, x_flowstats, labels)``

    Converts numpy arrays to tensors if needed and ensures ``float32`` features
    and ``int64`` labels.
    """
    if len(batch) == 4:
        _, ppi, flowstats, labels = batch
    elif len(batch) == 3:
        ppi, flowstats, labels = batch
    else:
        raise ValueError(f"Expected batch tuple of length 3 or 4, got {len(batch)}")

    if isinstance(ppi, np.ndarray):
        ppi = torch.from_numpy(ppi)
    if isinstance(flowstats, np.ndarray):
        flowstats = torch.from_numpy(flowstats)
    if isinstance(labels, np.ndarray):
        labels = torch.from_numpy(labels)

    return ppi.float(), flowstats.float(), labels.long()
