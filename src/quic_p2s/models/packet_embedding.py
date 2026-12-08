"""Discrete per-packet embeddings for PPI sequences (exact packet size, binned IPT, direction).

The scalar input path (``size / 1500``, ``log1p(IPT)``, ``dir``) squeezes each packet
into three floats, so two packets that differ by a few bytes look almost identical to
the model. In QUIC, exact datagram sizes (padded Initials, fixed-size handshake and
ACK frames, MTU-probing steps) are among the most service-specific signals that
survive encryption. This module gives every exact size its own learned vector, plus
learned vectors for log-spaced IPT buckets and for direction.

It reads *raw* (unscaled) PPI of shape ``[B, 3, L]`` with channel order
``[IPT, DIR, SIZE]`` and returns token embeddings ``[B, L, dim]``. Padded slots
(``DIR == 0`` or ``SIZE == 0``) map to index 0 in every table (``padding_idx``) and
therefore to an exact zero vector.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from quic_p2s.data.preprocess import (
    MAX_PACKET_SIZE,
    PPI_DIR_POS,
    PPI_IPT_POS,
    PPI_NUM_CHANNELS,
    PPI_SIZE_POS,
)

PPI_EMBEDDING_MODES = ("scalar", "discrete", "hybrid_mtu", "gated_discrete")

# IPT is integer milliseconds in [0, ~65000]. Buckets are uniform in log1p space with
# IPT_BINS_PER_E buckets per e-fold, so 0, 1, 2, 3 ms land in distinct buckets while
# second-scale gaps share coarse ones. log1p(65000) * 8 = 88.7 -> 90 value buckets.
IPT_BINS_PER_E = 8
MAX_IPT_MS = 65000.0
NUM_IPT_BUCKETS = int(math.floor(math.log1p(MAX_IPT_MS) * IPT_BINS_PER_E)) + 2  # + pad slot
NUM_SIZE_ENTRIES = int(MAX_PACKET_SIZE) + 1  # sizes 1..1500, index 0 = padding
NUM_DIR_ENTRIES = 3  # 0 = padding, 1 = client->server (+1), 2 = server->client (-1)
LARGE_MTU_THRESHOLD = 1150


def coarsen_large_mtu_indices(size_idx: Tensor) -> Tensor:
    """Preserve exact 1-byte indices for ``< 1150 B`` and collapse large datagrams into 5 MTU bands.

    Bands: ``1150..1199 -> 1150``, ``1200..1279 -> 1200`` (unifies RFC 9000 1200 B, 1232 B,
    1250 B, 1252 B), ``1280..1359 -> 1280``, ``1360..1439 -> 1360``, ``1440..1500 -> 1440``.
    """
    out = size_idx.clone()
    m1 = (size_idx >= 1150) & (size_idx < 1200)
    m2 = (size_idx >= 1200) & (size_idx < 1280)
    m3 = (size_idx >= 1280) & (size_idx < 1360)
    m4 = (size_idx >= 1360) & (size_idx < 1440)
    m5 = size_idx >= 1440
    out[m1] = 1150
    out[m2] = 1200
    out[m3] = 1280
    out[m4] = 1360
    out[m5] = 1440
    return out


def packet_indices(ppi: Tensor, coarse_large_mtu: bool = False) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Convert raw PPI ``[B, 3, L]`` into integer lookup indices and a padding mask.

    Returns ``(size_idx, ipt_idx, dir_idx, pad_mask)``, each of shape ``[B, L]``.
    All three index tensors are 0 exactly where ``pad_mask`` is True.
    """
    if ppi.ndim != 3 or ppi.shape[1] != PPI_NUM_CHANNELS:
        raise ValueError(
            f"Expected PPI tensor of shape (B, {PPI_NUM_CHANNELS}, L), got {tuple(ppi.shape)}"
        )
    ipt = ppi[:, PPI_IPT_POS, :].float()
    direction = ppi[:, PPI_DIR_POS, :]
    size = ppi[:, PPI_SIZE_POS, :].float()

    pad_mask = (direction == 0) | (size == 0)

    size_idx = size.round().clamp(min=1.0, max=MAX_PACKET_SIZE).long()
    if coarse_large_mtu:
        size_idx = coarsen_large_mtu_indices(size_idx)
    ipt_bucket = torch.floor(torch.log1p(ipt.clamp(min=0.0, max=MAX_IPT_MS)) * IPT_BINS_PER_E)
    ipt_idx = ipt_bucket.long().clamp(min=0, max=NUM_IPT_BUCKETS - 2) + 1
    dir_idx = torch.where(direction > 0, 1, 2)

    size_idx = size_idx.masked_fill(pad_mask, 0)
    ipt_idx = ipt_idx.masked_fill(pad_mask, 0)
    dir_idx = dir_idx.masked_fill(pad_mask, 0)
    return size_idx, ipt_idx, dir_idx, pad_mask


class DiscretePacketEmbedding(nn.Module):
    """Sum of learned embeddings for exact packet size, binned IPT, and direction.

    Parameters
    ----------
    dim:
        Output embedding dimension per packet token.
    init_std:
        Standard deviation of the normal initialisation. Kept small so that, when the
        output is added to a scalar-feature projection, training starts close to the
        scalar model and the tables only move where the data supports it.
    coarse_large_mtu:
        When ``True``, collapses large datagrams (``>= 1150 B``) into coarse MTU bands
        while preserving exact 1-byte indices for ``< 1150 B``.
    large_size_dropout:
        During training, randomly zeros out the discrete ``size_embed`` contribution for
        packets with ``size >= 1150 B`` with this probability (0.0 disables).
    """

    def __init__(
        self,
        dim: int,
        init_std: float = 0.02,
        coarse_large_mtu: bool = False,
        large_size_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if dim < 1:
            raise ValueError(f"dim must be >= 1, got {dim}")
        self.dim = dim
        self.coarse_large_mtu = coarse_large_mtu
        self.large_size_dropout = large_size_dropout
        self.size_embed = nn.Embedding(NUM_SIZE_ENTRIES, dim, padding_idx=0)
        self.ipt_embed = nn.Embedding(NUM_IPT_BUCKETS, dim, padding_idx=0)
        self.dir_embed = nn.Embedding(NUM_DIR_ENTRIES, dim, padding_idx=0)
        for table in (self.size_embed, self.ipt_embed, self.dir_embed):
            nn.init.normal_(table.weight, mean=0.0, std=init_std)
            with torch.no_grad():
                table.weight[0].zero_()

    def forward(self, ppi: Tensor) -> Tensor:
        """Embed raw PPI ``[B, 3, L]`` into ``[B, L, dim]`` (zeros at padded slots)."""
        size_idx, ipt_idx, dir_idx, _ = packet_indices(ppi, coarse_large_mtu=self.coarse_large_mtu)
        s_emb = self.size_embed(size_idx)
        if self.training and self.large_size_dropout > 0.0:
            large_mask = ppi[:, PPI_SIZE_POS, :] >= LARGE_MTU_THRESHOLD
            if large_mask.any():
                drop = large_mask & (
                    torch.rand(large_mask.shape, device=ppi.device) < self.large_size_dropout
                )
                s_emb = s_emb.masked_fill(drop.unsqueeze(-1), 0.0)
        return s_emb + self.ipt_embed(ipt_idx) + self.dir_embed(dir_idx)


def validate_ppi_embedding_mode(mode: str, ppi_prescaled: bool) -> str:
    """Check ``mode`` and its compatibility with pre-scaled PPI inputs."""
    if mode not in PPI_EMBEDDING_MODES:
        raise ValueError(f"ppi_embedding must be one of {PPI_EMBEDDING_MODES}, got {mode!r}")
    if mode != "scalar" and ppi_prescaled:
        raise ValueError(
            f"ppi_embedding={mode!r} needs raw packet sizes and IPTs; "
            "it cannot be combined with ppi_prescaled=True (--use-cesnet-scalers)."
        )
    return mode
