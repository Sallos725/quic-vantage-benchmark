"""Packet2SourceTransformer: no-decryption QUIC traffic classification model.

Operates strictly on observable per-packet metadata (size, log-IPT, direction)
plus optional flow-level statistics, without payload decryption or SNI/header
inspection.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from quic_p2s.data.preprocess import (
    PPI_MAX_LEN,
    PPI_NUM_CHANNELS,
    preprocess_flowstats,
    preprocess_ppi,
)
from quic_p2s.models.packet_embedding import DiscretePacketEmbedding, validate_ppi_embedding_mode


class Packet2SourceTransformer(nn.Module):
    """Per-packet Transformer with 1D-CNN stem, masked attention pooling, and optional flow-stats fusion.

    Parameters
    ----------
    num_classes:
        Number of output traffic classes.
    num_flow_stats:
        Dimensionality of the flow-statistics vector (ignored when
        ``use_flow_stats=False``).
    d_model:
        Transformer token embedding dimension (default ``128``).
    n_heads:
        Number of attention heads (default ``4``).
    n_layers:
        Number of Pre-Norm Transformer encoder layers (default ``3``).
    dropout:
        Dropout rate applied across stem, Transformer, and classifier (default ``0.1``).
    max_packets:
        Maximum number of leading packets processed per flow (e.g. ``5``, ``10``, ``30``).
    use_flow_stats:
        Whether to fuse flow-level summary statistics via an MLP branch (default ``True``).
    ppi_prescaled:
        Set ``True`` only if PPI tensors were already scaled by ``cesnet-datazoo``
        transforms (prevents double-scaling).
    flowstats_prescaled:
        Set ``True`` only if flow statistics were already scaled by
        ``cesnet-datazoo`` transforms.
    ppi_embedding:
        ``"scalar"`` (default) feeds only the three scaled floats per packet.
        ``"discrete"`` additionally adds learned embeddings of the exact packet
        size, binned IPT, and direction to every token (needs raw PPI).
    """

    def __init__(
        self,
        num_classes: int,
        num_flow_stats: int = 11,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 3,
        dropout: float = 0.1,
        max_packets: int = PPI_MAX_LEN,
        use_flow_stats: bool = True,
        ppi_prescaled: bool = False,
        flowstats_prescaled: bool = False,
        ppi_embedding: str = "scalar",
    ) -> None:
        super().__init__()
        if max_packets < 1:
            raise ValueError(f"max_packets must be >= 1, got {max_packets}")
        if use_flow_stats and num_flow_stats < 1:
            raise ValueError(
                f"num_flow_stats must be >= 1 when use_flow_stats=True, got {num_flow_stats}"
            )
        self.ppi_embedding = validate_ppi_embedding_mode(ppi_embedding, ppi_prescaled)

        self.num_classes = num_classes
        self.num_flow_stats = num_flow_stats
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.dropout = dropout
        self.max_packets = max_packets
        self.use_flow_stats = use_flow_stats
        self.ppi_prescaled = ppi_prescaled
        self.flowstats_prescaled = flowstats_prescaled

        # Continuous per-packet feature projection: [IPT, DIR, SIZE] -> d_model
        self.packet_embed = nn.Sequential(
            nn.Linear(PPI_NUM_CHANNELS, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        # Optional exact-size / binned-IPT / direction lookup tables added to each token.
        # Registered only in non-scalar modes so scalar/discrete checkpoints keep exact state dicts.
        if self.ppi_embedding == "discrete":
            self.discrete_embed = DiscretePacketEmbedding(d_model)
        elif self.ppi_embedding == "hybrid_mtu":
            self.discrete_embed = DiscretePacketEmbedding(d_model, coarse_large_mtu=True)
        elif self.ppi_embedding == "gated_discrete":
            self.discrete_embed = DiscretePacketEmbedding(d_model, large_size_dropout=0.3)
            self.fusion_gate = nn.Linear(d_model * 2, d_model)
        # Learned packet-position embedding (supports up to max_packets)
        self.pos_embed = nn.Embedding(max_packets, d_model)

        # Length-preserving 1D-CNN stem (kernel size 3) capturing local burst motifs
        self.conv_stem = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.stem_norm = nn.LayerNorm(d_model)

        # Pre-Norm Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_layers,
            norm=nn.LayerNorm(d_model),
            enable_nested_tensor=False,
        )

        # Masked attention pooling over packet tokens
        pool_hidden = max(d_model // 2, 16)
        self.attn_pool = nn.Sequential(
            nn.Linear(d_model, pool_hidden),
            nn.Tanh(),
            nn.Linear(pool_hidden, 1),
        )

        # Optional flow-statistics MLP fusion branch
        if self.use_flow_stats:
            flow_dim = max(d_model // 2, 32)
            self.flowstats_mlp: nn.Module | None = nn.Sequential(
                nn.LayerNorm(num_flow_stats),
                nn.Linear(num_flow_stats, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, flow_dim),
                nn.GELU(),
            )
            fused_dim = d_model + flow_dim
        else:
            self.flowstats_mlp = None
            fused_dim = d_model

        self.classifier = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Dropout(dropout),
            nn.Linear(fused_dim, num_classes),
        )

    def forward(self, ppi: Tensor, flowstats: Tensor | None = None) -> Tensor:
        """Compute class logits from PPI sequences ``[B, 3, L]`` and optional ``flowstats [B, F]``."""
        features, pad_mask = preprocess_ppi(
            ppi,
            max_packets=self.max_packets,
            ppi_prescaled=self.ppi_prescaled,
        )
        seq_len = features.shape[-1]

        # [B, 3, L] -> [B, L, d_model]
        x = self.packet_embed(features.transpose(1, 2))
        if self.ppi_embedding in ("discrete", "hybrid_mtu"):
            x = x + self.discrete_embed(ppi[:, :, :seq_len])
        elif self.ppi_embedding == "gated_discrete":
            d_tok = self.discrete_embed(ppi[:, :, :seq_len])
            gate = torch.sigmoid(self.fusion_gate(torch.cat((x, d_tok), dim=-1)))
            x = x + gate * d_tok
        positions = torch.arange(seq_len, device=ppi.device)
        x = x + self.pos_embed(positions).unsqueeze(0)

        # Zero out padded tokens BEFORE 1D-CNN stem so padded values never leak
        # across the kernel-3 receptive field into adjacent valid packets.
        x = x.masked_fill(pad_mask.unsqueeze(-1), 0.0)

        x_conv = self.conv_stem(x.transpose(1, 2)).transpose(1, 2)
        x = self.stem_norm(x + x_conv)
        x = x.masked_fill(pad_mask.unsqueeze(-1), 0.0)

        # Guard against all-masked flows (e.g. empty flow after truncation) so
        # attention softmax always has at least one unmasked token -> no NaNs.
        all_masked = pad_mask.all(dim=1)
        if all_masked.any():
            safe_pad_mask = pad_mask.clone()
            safe_pad_mask[all_masked, 0] = False
        else:
            safe_pad_mask = pad_mask

        h = self.encoder(x, src_key_padding_mask=safe_pad_mask)

        # Masked attention pooling computed in fp32 for AMP stability
        attn_scores = self.attn_pool(h).squeeze(-1)
        attn_scores = attn_scores.float().masked_fill(safe_pad_mask, float("-inf"))
        attn_weights = torch.softmax(attn_scores, dim=1).to(h.dtype)
        pooled = (h * attn_weights.unsqueeze(-1)).sum(dim=1)

        if self.use_flow_stats:
            if flowstats is None:
                raise ValueError("flowstats must be provided when use_flow_stats=True")
            assert self.flowstats_mlp is not None
            fs = preprocess_flowstats(flowstats, flowstats_prescaled=self.flowstats_prescaled)
            fs_emb = self.flowstats_mlp(fs)
            fused = torch.cat((pooled, fs_emb), dim=-1)
        else:
            fused = pooled

        return self.classifier(fused)
