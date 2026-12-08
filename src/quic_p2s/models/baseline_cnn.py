"""Lightweight CESNET-inspired 1D-CNN multimodal baseline (plus optional mm_cesnet_v2 wrapper)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from quic_p2s.data.preprocess import (
    PPI_MAX_LEN,
    PPI_NUM_CHANNELS,
    preprocess_flowstats,
    preprocess_ppi,
)
from quic_p2s.models.packet_embedding import DiscretePacketEmbedding, validate_ppi_embedding_mode


class MaskedBatchNorm1d(nn.BatchNorm1d):
    """``BatchNorm1d`` whose training statistics leave out padded positions.

    Same parameters and buffers as ``nn.BatchNorm1d``, so checkpoints load either way.
    In training, the batch mean and variance are taken over the real packets only and
    the running estimates are updated from those (unbiased variance, as PyTorch does).
    In evaluation it uses the running estimates exactly like ``nn.BatchNorm1d``, so a
    model trained with the plain layer evaluates the same with this one.
    """

    def forward(self, x: Tensor, valid: Tensor | None = None) -> Tensor:  # type: ignore[override]
        if valid is None or not self.training:
            return super().forward(x)
        weight = valid.to(torch.float32).unsqueeze(1)  # [B, 1, L], 1 for real packets
        count = weight.sum()
        if count < 2:
            return super().forward(x)
        xf = x.float()
        mean = (xf * weight).sum(dim=(0, 2)) / count
        var = (((xf - mean[None, :, None]) ** 2) * weight).sum(dim=(0, 2)) / count
        if self.track_running_stats and self.running_mean is not None and self.running_var is not None:
            with torch.no_grad():
                self.num_batches_tracked += 1
                momentum = self.momentum if self.momentum is not None else 1.0 / float(self.num_batches_tracked)
                self.running_mean.mul_(1 - momentum).add_(momentum * mean)
                self.running_var.mul_(1 - momentum).add_(momentum * var * count / (count - 1))
        out = (xf - mean[None, :, None]) / torch.sqrt(var[None, :, None] + self.eps)
        if self.affine:
            out = out * self.weight[None, :, None] + self.bias[None, :, None]
        return out.to(x.dtype)


class BaselineCNN1D(nn.Module):
    """Lightweight CESNET-inspired multimodal 1D-CNN baseline over PPI + optional flow stats.

    Uses length-preserving ``Conv1d + BatchNorm1d + ReLU`` blocks followed by
    masked global average + max pooling so it supports arbitrary ``max_packets``
    truncation (e.g. ``5``, ``10``, ``30``) and all-masked rows cleanly.

    With ``masked_norm=True`` (the default since 2026-11-28) the batch-norm statistics
    in training cover real packets only (``MaskedBatchNorm1d``); before that, padded
    positions of short flows entered them. Evaluation is the same either way, so older
    checkpoints give the same outputs; ``masked_norm=False`` reproduces older training.

    With ``ppi_embedding="discrete"`` the three scalar channels are concatenated with
    ``embed_dim`` channels of learned exact-size / binned-IPT / direction embeddings
    (same lookup tables as the Transformer) before the first convolution.
    """

    def __init__(
        self,
        num_classes: int,
        num_flow_stats: int = 11,
        channels: tuple[int, ...] = (64, 128, 128),
        dropout: float = 0.1,
        max_packets: int = PPI_MAX_LEN,
        use_flow_stats: bool = True,
        ppi_prescaled: bool = False,
        flowstats_prescaled: bool = False,
        ppi_embedding: str = "scalar",
        embed_dim: int = 64,
        masked_norm: bool = True,
    ) -> None:
        super().__init__()
        if max_packets < 1:
            raise ValueError(f"max_packets must be >= 1, got {max_packets}")
        if use_flow_stats and num_flow_stats < 1:
            raise ValueError(
                f"num_flow_stats must be >= 1 when use_flow_stats=True, got {num_flow_stats}"
            )
        if len(channels) == 0:
            raise ValueError("channels must be a non-empty tuple of ints")
        self.ppi_embedding = validate_ppi_embedding_mode(ppi_embedding, ppi_prescaled)

        self.num_classes = num_classes
        self.num_flow_stats = num_flow_stats
        self.channels = tuple(channels)
        self.dropout = dropout
        self.max_packets = max_packets
        self.use_flow_stats = use_flow_stats
        self.ppi_prescaled = ppi_prescaled
        self.flowstats_prescaled = flowstats_prescaled
        self.masked_norm = masked_norm

        blocks: list[nn.Module] = []
        in_ch = PPI_NUM_CHANNELS
        # Registered only in discrete mode so scalar checkpoints keep their state dict.
        if self.ppi_embedding == "discrete":
            self.discrete_embed = DiscretePacketEmbedding(embed_dim)
            in_ch += embed_dim
        for idx, out_ch in enumerate(self.channels):
            kernel_size = 5 if idx == 0 else 3
            padding = kernel_size // 2
            blocks.append(
                nn.Sequential(
                    nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, padding=padding, bias=False),
                    MaskedBatchNorm1d(out_ch),
                    nn.ReLU(inplace=True),
                    nn.Dropout(dropout),
                )
            )
            in_ch = out_ch
        self.cnn_blocks = nn.ModuleList(blocks)

        ppi_out_dim = self.channels[-1] * 2  # concat of masked avg & masked max pool

        if self.use_flow_stats:
            flow_dim = 128
            self.flowstats_mlp: nn.Module | None = nn.Sequential(
                nn.LayerNorm(num_flow_stats),
                nn.Linear(num_flow_stats, flow_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(flow_dim, flow_dim),
                nn.ReLU(inplace=True),
            )
            fused_dim = ppi_out_dim + flow_dim
        else:
            self.flowstats_mlp = None
            fused_dim = ppi_out_dim

        shared_dim = max(self.channels[-1], 128)
        self.head = nn.Sequential(
            nn.Linear(fused_dim, shared_dim),
            nn.LayerNorm(shared_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(shared_dim, num_classes),
        )

    def forward(self, ppi: Tensor, flowstats: Tensor | None = None) -> Tensor:
        """Compute class logits from PPI sequences ``[B, 3, L]`` and optional ``flowstats [B, F]``."""
        x, pad_mask = preprocess_ppi(
            ppi,
            max_packets=self.max_packets,
            ppi_prescaled=self.ppi_prescaled,
        )
        if self.ppi_embedding == "discrete":
            tokens = self.discrete_embed(ppi[:, :, : x.shape[-1]]).transpose(1, 2)
            x = torch.cat((x, tokens.to(x.dtype)), dim=1)

        valid = ~pad_mask if self.masked_norm else None
        for block in self.cnn_blocks:
            conv, norm, *rest = block
            x = norm(conv(x), valid)
            for layer in rest:
                x = layer(x)
            x = x.masked_fill(pad_mask.unsqueeze(1), 0.0)

        # Fallback for all-masked rows so pooling stays finite
        all_masked = pad_mask.all(dim=1)
        if all_masked.any():
            safe_pad_mask = pad_mask.clone()
            safe_pad_mask[all_masked, 0] = False
        else:
            safe_pad_mask = pad_mask

        valid_f = (~safe_pad_mask).unsqueeze(1).to(x.dtype)  # [B, 1, L]
        denom = valid_f.sum(dim=-1).clamp(min=1.0)
        avg_pool = (x * valid_f).sum(dim=-1) / denom

        max_input = x.float().masked_fill(safe_pad_mask.unsqueeze(1), float("-inf"))
        max_pool = max_input.max(dim=-1).values.to(x.dtype)

        pooled = torch.cat((avg_pool, max_pool), dim=-1)

        if self.use_flow_stats:
            if flowstats is None:
                raise ValueError("flowstats must be provided when use_flow_stats=True")
            assert self.flowstats_mlp is not None
            fs = preprocess_flowstats(flowstats, flowstats_prescaled=self.flowstats_prescaled)
            fs_emb = self.flowstats_mlp(fs)
            fused = torch.cat((pooled, fs_emb), dim=-1)
        else:
            fused = pooled

        return self.head(fused)


class CESNETMMV2Wrapper(nn.Module):
    """Thin wrapper around ``cesnet_models.models.mm_cesnet_v2`` (untrained / no pretrained weights).

    Lazily imports ``cesnet_models`` on instantiation. Because ``Multimodal_CESNET``
    uses fixed unpadded convolutions expecting sequence length 30, inputs truncated
    to ``max_packets < 30`` are right-padded with zeros back to length 30.
    """

    def __init__(
        self,
        num_classes: int,
        num_flow_stats: int = 11,
        max_packets: int = PPI_MAX_LEN,
        use_flow_stats: bool = True,
        ppi_prescaled: bool = False,
        flowstats_prescaled: bool = False,
    ) -> None:
        super().__init__()
        if not use_flow_stats:
            raise ValueError("CESNETMMV2Wrapper requires use_flow_stats=True")
        from cesnet_models.models import mm_cesnet_v2

        self.max_packets = max_packets
        self.ppi_prescaled = ppi_prescaled
        self.flowstats_prescaled = flowstats_prescaled
        self.backbone = mm_cesnet_v2(
            weights=None,
            num_classes=num_classes,
            flowstats_input_size=num_flow_stats,
            ppi_input_channels=PPI_NUM_CHANNELS,
        )

    def forward(self, ppi: Tensor, flowstats: Tensor | None = None) -> Tensor:
        if flowstats is None:
            raise ValueError("flowstats must be provided for CESNETMMV2Wrapper")
        x, _ = preprocess_ppi(
            ppi,
            max_packets=self.max_packets,
            ppi_prescaled=self.ppi_prescaled,
        )
        if x.shape[-1] < PPI_MAX_LEN:
            x = F.pad(x, (0, PPI_MAX_LEN - x.shape[-1]))
        fs = preprocess_flowstats(flowstats, flowstats_prescaled=self.flowstats_prescaled)
        return self.backbone(x, fs)
