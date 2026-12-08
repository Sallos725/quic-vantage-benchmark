"""Literature SOTA baseline architectures for apples-to-apples QUIC PPI comparison.

All models follow the same ``forward(ppi, flowstats=None) -> logits`` contract as
``Packet2SourceTransformer`` and ``BaselineCNN1D`` so they train, checkpoint,
evaluate, and benchmark through the exact same pipeline.

Implemented models:
  - ``TCNet30PktClassifier`` (``tcnet_30pkt``):
      Wraps CESNET's 2025 SOTA ``30pktTCNET_256`` backbone
      (``Multimodal_CESNET_Enhanced``, Luxemburk et al., IEEE TNSM 2025) with a
      linear classification head for both from-scratch training and end-to-end
      fine-tuning from pretrained weights.
  - ``DeepFingerprinting1D`` (``df_net``):
      Adaptation of Deep Fingerprinting (Sirinam et al., ACM CCS 2018) to
      3-channel 30-packet PPI sequences.
  - ``FSNetBiGRU`` (``fs_net``):
      Adaptation of FS-Net (Liu et al., IEEE INFOCOM 2019) using a 2-layer BiGRU
      encoder, 2-layer BiGRU decoder, and element-wise feature compression.
  - ``ResNet1DClassifier`` (``resnet1d``):
      Deep 1D-ResNet with masked BatchNorm, parameter-matched (~830k params) to
      ``Packet2SourceTransformer`` (891k params).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from quic_p2s.data.preprocess import (
    MAX_PACKET_SIZE,
    PPI_DIR_POS,
    PPI_IPT_POS,
    PPI_MAX_LEN,
    PPI_NUM_CHANNELS,
    PPI_SIZE_POS,
    preprocess_flowstats,
    preprocess_ppi,
)
from quic_p2s.models.baseline_cnn import MaskedBatchNorm1d
from quic_p2s.models.packet_embedding import (
    DiscretePacketEmbedding,
    MAX_IPT_MS,
    validate_ppi_embedding_mode,
)


def _safe_masked_avg_max_pool(x: Tensor, pad_mask: Tensor) -> Tensor:
    """Masked global average + max pooling over ``x [B, C, L]`` with ``pad_mask [B, L]``."""
    all_masked = pad_mask.all(dim=1)
    if all_masked.any():
        safe_pad_mask = pad_mask.clone()
        safe_pad_mask[all_masked, 0] = False
    else:
        safe_pad_mask = pad_mask

    valid_f = (~safe_pad_mask).unsqueeze(1).to(x.dtype)
    denom = valid_f.sum(dim=-1).clamp(min=1.0)
    avg_pool = (x * valid_f).sum(dim=-1) / denom

    max_input = x.float().masked_fill(safe_pad_mask.unsqueeze(1), float("-inf"))
    max_pool = max_input.max(dim=-1).values.to(x.dtype)
    return torch.cat((avg_pool, max_pool), dim=-1)


class TCNet30PktClassifier(nn.Module):
    """End-to-end classifier wrapping CESNET's ``30pktTCNET_256`` backbone (IEEE TNSM 2025).

    The underlying ``Multimodal_CESNET_Enhanced`` backbone expects raw (unscaled)
    PPI sequences clipped to ``IPT in [0, 65000]``, ``DIR in {-1, 0, +1}``, and
    ``SIZE in [0, 1500]`` because it applies its own learned packet-size and IPT
    embedding tables internally.

    When ``pretrained=True``, initializes the backbone from the official
    ``CESNET_QUIC22_Week46_Domains`` weights (for leak-free fine-tuning on
    ``W-2022-46 -> W-2022-47``). When ``pretrained=False``, trains from scratch
    on the exact same split as all other models.
    """

    def __init__(
        self,
        num_classes: int,
        max_packets: int = PPI_MAX_LEN,
        use_flow_stats: bool = False,
        ppi_prescaled: bool = False,
        pretrained: bool = False,
        model_dir: str = "checkpoints/pretrained",
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if use_flow_stats:
            raise ValueError("TCNet30PktClassifier is PPI-only (pass use_flow_stats=False).")
        if ppi_prescaled:
            raise ValueError(
                "TCNet30PktClassifier requires raw PPI inputs (use_cesnet_scalers=False)."
            )
        from cesnet_models.models import Model_30pktTCNET_256_Weights, model_30pktTCNET_256

        weights = Model_30pktTCNET_256_Weights.CESNET_QUIC22_Week46_Domains if pretrained else None
        wrapper = model_30pktTCNET_256(weights=weights, model_dir=model_dir)
        self.backbone = wrapper.backbone_model
        # Disable internal int32 torch.histc tracking (unsupported on CPU and unneeded for training).
        self.backbone.save_psizes_hist = False

        self.num_classes = num_classes
        self.max_packets = max_packets
        self.use_flow_stats = False
        self.pretrained = pretrained
        feat_dim = int(self.backbone.num_features)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feat_dim, num_classes),
        )

    def _prepare_raw_ppi(self, ppi: Tensor) -> Tensor:
        if ppi.ndim != 3 or ppi.shape[1] != PPI_NUM_CHANNELS:
            raise ValueError(
                f"Expected PPI tensor of shape (B, {PPI_NUM_CHANNELS}, L), got {tuple(ppi.shape)}"
            )
        x = ppi[:, :, : self.max_packets].float()
        ipt = x[:, PPI_IPT_POS, :]
        direction = x[:, PPI_DIR_POS, :]
        size = x[:, PPI_SIZE_POS, :]
        pad_mask = (direction == 0) | (size == 0)

        ipt_clean = ipt.clamp(min=0.0, max=MAX_IPT_MS).masked_fill(pad_mask, 0.0)
        dir_clean = direction.clamp(min=-1.0, max=1.0).masked_fill(pad_mask, 0.0)
        size_clean = size.round().clamp(min=0.0, max=MAX_PACKET_SIZE).masked_fill(pad_mask, 0.0)
        out = torch.stack((ipt_clean, dir_clean, size_clean), dim=1)
        if out.shape[-1] < PPI_MAX_LEN:
            out = F.pad(out, (0, PPI_MAX_LEN - out.shape[-1]))
        return out

    def forward(self, ppi: Tensor, flowstats: Tensor | None = None) -> Tensor:
        x = self._prepare_raw_ppi(ppi)
        feats = self.backbone.forward_features(ppi=x, flowstats=None)
        return self.head(feats)


class DeepFingerprinting1D(nn.Module):
    """Deep Fingerprinting (Sirinam et al., ACM CCS 2018) adapted for 30-packet QUIC PPI.

    Preserves the 4-block double-Conv1D architecture (32 -> 64 -> 128 -> 256,
    ELU in Block 1 and ReLU in Blocks 2-4, BatchNorm, MaxPool1d, Dropout) and
    two-layer 512-unit FC head, using padding-safe kernel sizes and adaptive
    pooling so length-30 sequences and early truncations (k=5, 10, 30) work cleanly.
    """

    def __init__(
        self,
        num_classes: int,
        num_flow_stats: int = 11,
        max_packets: int = PPI_MAX_LEN,
        use_flow_stats: bool = False,
        ppi_prescaled: bool = False,
        flowstats_prescaled: bool = False,
        ppi_embedding: str = "scalar",
        embed_dim: int = 64,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.ppi_embedding = validate_ppi_embedding_mode(ppi_embedding, ppi_prescaled)
        self.num_classes = num_classes
        self.num_flow_stats = num_flow_stats
        self.max_packets = max_packets
        self.use_flow_stats = use_flow_stats
        self.ppi_prescaled = ppi_prescaled
        self.flowstats_prescaled = flowstats_prescaled

        in_ch = PPI_NUM_CHANNELS
        if self.ppi_embedding == "discrete":
            self.discrete_embed = DiscretePacketEmbedding(embed_dim)
            in_ch += embed_dim

        def _make_block(
            c_in: int,
            c_out: int,
            kernel_size: int,
            use_elu: bool,
            use_pool: bool,
        ) -> nn.Sequential:
            pad = kernel_size // 2
            act1: nn.Module = nn.ELU(alpha=1.0, inplace=True) if use_elu else nn.ReLU(inplace=True)
            act2: nn.Module = nn.ELU(alpha=1.0, inplace=True) if use_elu else nn.ReLU(inplace=True)
            layers: list[nn.Module] = [
                nn.Conv1d(c_in, c_out, kernel_size=kernel_size, padding=pad, bias=False),
                nn.BatchNorm1d(c_out),
                act1,
                nn.Conv1d(c_out, c_out, kernel_size=kernel_size, padding=pad, bias=False),
                nn.BatchNorm1d(c_out),
                act2,
            ]
            if use_pool:
                layers.append(nn.MaxPool1d(kernel_size=2, stride=2, ceil_mode=True))
            layers.append(nn.Dropout(dropout))
            return nn.Sequential(*layers)

        self.block1 = _make_block(in_ch, 32, kernel_size=5, use_elu=True, use_pool=True)
        self.block2 = _make_block(32, 64, kernel_size=5, use_elu=False, use_pool=True)
        self.block3 = _make_block(64, 128, kernel_size=3, use_elu=False, use_pool=True)
        self.block4 = _make_block(128, 256, kernel_size=3, use_elu=False, use_pool=False)

        ppi_out_dim = 256 * 2  # adaptive avg + max pool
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

        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes),
        )

    def forward(self, ppi: Tensor, flowstats: Tensor | None = None) -> Tensor:
        x, _ = preprocess_ppi(
            ppi,
            max_packets=self.max_packets,
            ppi_prescaled=self.ppi_prescaled,
        )
        if self.ppi_embedding == "discrete":
            tokens = self.discrete_embed(ppi[:, :, : x.shape[-1]]).transpose(1, 2)
            x = torch.cat((x, tokens.to(x.dtype)), dim=1)

        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)

        pooled = torch.cat((x.mean(dim=-1), x.amax(dim=-1)), dim=-1)
        if self.use_flow_stats:
            if flowstats is None:
                raise ValueError("flowstats must be provided when use_flow_stats=True")
            assert self.flowstats_mlp is not None
            fs = preprocess_flowstats(flowstats, flowstats_prescaled=self.flowstats_prescaled)
            pooled = torch.cat((pooled, self.flowstats_mlp(fs)), dim=-1)

        return self.classifier(pooled)


class FSNetBiGRU(nn.Module):
    """FS-Net (Liu et al., IEEE INFOCOM 2019) adapted for 3-channel QUIC PPI sequences.

    Implements the FS-Net encoder -> decoder -> feature compression (concat of
    encoder summary, decoder summary, Hadamard product, and absolute difference)
    -> dense classifier pipeline using 2-layer bidirectional GRUs.
    """

    def __init__(
        self,
        num_classes: int,
        num_flow_stats: int = 11,
        d_model: int = 128,
        max_packets: int = PPI_MAX_LEN,
        use_flow_stats: bool = False,
        ppi_prescaled: bool = False,
        flowstats_prescaled: bool = False,
        ppi_embedding: str = "scalar",
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.ppi_embedding = validate_ppi_embedding_mode(ppi_embedding, ppi_prescaled)
        self.num_classes = num_classes
        self.num_flow_stats = num_flow_stats
        self.d_model = d_model
        self.max_packets = max_packets
        self.use_flow_stats = use_flow_stats
        self.ppi_prescaled = ppi_prescaled
        self.flowstats_prescaled = flowstats_prescaled

        self.input_proj = nn.Sequential(
            nn.Linear(PPI_NUM_CHANNELS, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(inplace=True),
        )
        if self.ppi_embedding == "discrete":
            self.discrete_embed = DiscretePacketEmbedding(d_model)

        self.encoder = nn.GRU(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        enc_dim = d_model * 2
        self.decoder = nn.GRU(
            input_size=enc_dim,
            hidden_size=d_model,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        # FS-Net compression: [z_e, z_d, z_e * z_d, |z_e - z_d|] -> 4 * enc_dim
        comp_dim = enc_dim * 4
        self.compress = nn.Sequential(
            nn.Linear(comp_dim, enc_dim),
            nn.LayerNorm(enc_dim),
            nn.SELU(inplace=True),
            nn.Dropout(dropout),
        )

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
            fused_dim = enc_dim + flow_dim
        else:
            self.flowstats_mlp = None
            fused_dim = enc_dim

        self.head = nn.Sequential(
            nn.Linear(fused_dim, enc_dim),
            nn.LayerNorm(enc_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(enc_dim, num_classes),
        )

    def _masked_mean(self, seq: Tensor, pad_mask: Tensor) -> Tensor:
        all_masked = pad_mask.all(dim=1)
        if all_masked.any():
            safe_mask = pad_mask.clone()
            safe_mask[all_masked, 0] = False
        else:
            safe_mask = pad_mask
        valid = (~safe_mask).unsqueeze(-1).to(seq.dtype)
        return (seq * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)

    def forward(self, ppi: Tensor, flowstats: Tensor | None = None) -> Tensor:
        x, pad_mask = preprocess_ppi(
            ppi,
            max_packets=self.max_packets,
            ppi_prescaled=self.ppi_prescaled,
        )
        tokens = self.input_proj(x.transpose(1, 2))  # [B, L, d_model]
        if self.ppi_embedding == "discrete":
            tokens = tokens + self.discrete_embed(ppi[:, :, : x.shape[-1]]).to(tokens.dtype)
        tokens = tokens.masked_fill(pad_mask.unsqueeze(-1), 0.0)

        enc_out, _ = self.encoder(tokens)
        enc_out = enc_out.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        z_e = self._masked_mean(enc_out, pad_mask)  # [B, 2*d_model]

        # FS-Net decoder receives repeated encoder summary over sequence steps
        dec_in = z_e.unsqueeze(1).expand(-1, tokens.shape[1], -1)
        dec_out, _ = self.decoder(dec_in)
        dec_out = dec_out.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        z_d = self._masked_mean(dec_out, pad_mask)  # [B, 2*d_model]

        fused = self.compress(torch.cat((z_e, z_d, z_e * z_d, (z_e - z_d).abs()), dim=-1))
        if self.use_flow_stats:
            if flowstats is None:
                raise ValueError("flowstats must be provided when use_flow_stats=True")
            assert self.flowstats_mlp is not None
            fs = preprocess_flowstats(flowstats, flowstats_prescaled=self.flowstats_prescaled)
            fused = torch.cat((fused, self.flowstats_mlp(fs)), dim=-1)

        return self.head(fused)


class _ResBlock1D(nn.Module):
    """Length-preserving 1D residual block with MaskedBatchNorm1d."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, dropout: float = 0.1) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, padding=pad, bias=False)
        self.bn1 = MaskedBatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=kernel_size, padding=pad, bias=False)
        self.bn2 = MaskedBatchNorm1d(out_ch)
        self.dropout = nn.Dropout(dropout)
        self.shortcut: nn.Module = (
            nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False),
                MaskedBatchNorm1d(out_ch),
            )
            if in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: Tensor, valid: Tensor, pad_mask: Tensor) -> Tensor:
        residual = x
        if isinstance(self.shortcut, nn.Sequential):
            s_conv, s_bn = self.shortcut
            residual = s_bn(s_conv(x), valid)
        out = F.relu(self.bn1(self.conv1(x), valid), inplace=True)
        out = self.dropout(out)
        out = self.bn2(self.conv2(out), valid)
        out = F.relu(out + residual, inplace=True)
        return out.masked_fill(pad_mask.unsqueeze(1), 0.0)


class ResNet1DClassifier(nn.Module):
    """Deep 1D-ResNet baseline parameter-matched (~830k params) to Packet2SourceTransformer."""

    def __init__(
        self,
        num_classes: int,
        num_flow_stats: int = 11,
        max_packets: int = PPI_MAX_LEN,
        use_flow_stats: bool = False,
        ppi_prescaled: bool = False,
        flowstats_prescaled: bool = False,
        ppi_embedding: str = "scalar",
        embed_dim: int = 64,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.ppi_embedding = validate_ppi_embedding_mode(ppi_embedding, ppi_prescaled)
        self.num_classes = num_classes
        self.num_flow_stats = num_flow_stats
        self.max_packets = max_packets
        self.use_flow_stats = use_flow_stats
        self.ppi_prescaled = ppi_prescaled
        self.flowstats_prescaled = flowstats_prescaled

        in_ch = PPI_NUM_CHANNELS
        if self.ppi_embedding == "discrete":
            self.discrete_embed = DiscretePacketEmbedding(embed_dim)
            in_ch += embed_dim

        self.stem_conv = nn.Conv1d(in_ch, 64, kernel_size=5, padding=2, bias=False)
        self.stem_bn = MaskedBatchNorm1d(64)
        self.blocks = nn.ModuleList(
            [
                _ResBlock1D(64, 64, kernel_size=3, dropout=dropout),
                _ResBlock1D(64, 128, kernel_size=3, dropout=dropout),
                _ResBlock1D(128, 128, kernel_size=3, dropout=dropout),
                _ResBlock1D(128, 256, kernel_size=3, dropout=dropout),
                _ResBlock1D(256, 256, kernel_size=3, dropout=dropout),
            ]
        )

        ppi_out_dim = 256 * 2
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

        self.head = nn.Sequential(
            nn.Linear(fused_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, ppi: Tensor, flowstats: Tensor | None = None) -> Tensor:
        x, pad_mask = preprocess_ppi(
            ppi,
            max_packets=self.max_packets,
            ppi_prescaled=self.ppi_prescaled,
        )
        if self.ppi_embedding == "discrete":
            tokens = self.discrete_embed(ppi[:, :, : x.shape[-1]]).transpose(1, 2)
            x = torch.cat((x, tokens.to(x.dtype)), dim=1)

        valid = ~pad_mask
        x = F.relu(self.stem_bn(self.stem_conv(x), valid), inplace=True)
        x = x.masked_fill(pad_mask.unsqueeze(1), 0.0)
        for block in self.blocks:
            x = block(x, valid, pad_mask)

        pooled = _safe_masked_avg_max_pool(x, pad_mask)
        if self.use_flow_stats:
            if flowstats is None:
                raise ValueError("flowstats must be provided when use_flow_stats=True")
            assert self.flowstats_mlp is not None
            fs = preprocess_flowstats(flowstats, flowstats_prescaled=self.flowstats_prescaled)
            pooled = torch.cat((pooled, self.flowstats_mlp(fs)), dim=-1)

        return self.head(pooled)


__all__ = [
    "DeepFingerprinting1D",
    "FSNetBiGRU",
    "ResNet1DClassifier",
    "TCNet30PktClassifier",
]
