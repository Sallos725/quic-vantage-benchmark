"""Tests for discrete per-packet embeddings and their integration into both models."""

from __future__ import annotations

import pytest
import torch

from quic_p2s.models import build_model
from quic_p2s.models.packet_embedding import (
    NUM_IPT_BUCKETS,
    NUM_SIZE_ENTRIES,
    DiscretePacketEmbedding,
    packet_indices,
)


def _ppi(ipt: list[float], direction: list[float], size: list[float]) -> torch.Tensor:
    return torch.tensor([ipt, direction, size], dtype=torch.float32).unsqueeze(0)


def test_packet_indices_map_raw_values_and_padding():
    ppi = _ppi(
        ipt=[0.0, 1.0, 2.0, -3.0, 65000.0, 9.0e9, 0.0],
        direction=[1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 0.0],
        size=[1250.0, 21.0, 1500.0, 1472.0, 9999.0, 40.0, 0.0],
    )
    size_idx, ipt_idx, dir_idx, pad_mask = packet_indices(ppi)

    assert pad_mask[0].tolist() == [False] * 6 + [True]
    # Exact sizes are their own index; values above the MTU clamp to 1500.
    assert size_idx[0].tolist() == [1250, 21, 1500, 1472, 1500, 40, 0]
    assert dir_idx[0].tolist() == [1, 2, 1, 2, 1, 2, 0]
    # 0 / 1 / 2 ms land in distinct buckets; negative IPT behaves like 0.
    assert len({ipt_idx[0, 0].item(), ipt_idx[0, 1].item(), ipt_idx[0, 2].item()}) == 3
    assert ipt_idx[0, 3] == ipt_idx[0, 0]
    # Huge IPTs clamp into the last valid bucket; padding is index 0 everywhere.
    assert ipt_idx[0, 5] == ipt_idx[0, 4] == NUM_IPT_BUCKETS - 1
    assert ipt_idx[0, 6] == 0
    assert int(size_idx.max()) < NUM_SIZE_ENTRIES and int(ipt_idx.max()) < NUM_IPT_BUCKETS


def test_discrete_embedding_shape_padding_and_size_resolution():
    torch.manual_seed(0)
    emb = DiscretePacketEmbedding(dim=16)
    ppi = _ppi(
        ipt=[0.0, 5.0, 5.0, 0.0],
        direction=[1.0, -1.0, -1.0, 0.0],
        size=[1250.0, 1251.0, 1251.0, 0.0],
    )
    out = emb(ppi)

    assert out.shape == (1, 4, 16)
    assert torch.equal(out[0, 3], torch.zeros(16))  # padded slot -> exact zeros
    assert torch.equal(out[0, 1], out[0, 2])  # identical packets -> identical tokens
    # A one-byte difference must be visible to the model (unlike size / 1500 scaling).
    one_byte = emb(_ppi([5.0], [-1.0], [1250.0]))[0, 0]
    assert not torch.allclose(one_byte, out[0, 1])


@pytest.mark.parametrize("model_name", ["p2s_transformer", "cnn1d"])
@pytest.mark.parametrize("use_flow_stats", [False, True])
def test_models_with_discrete_embedding_forward_and_ignore_padding(
    model_name: str, use_flow_stats: bool
):
    torch.manual_seed(0)
    model = build_model(
        model_name,
        num_classes=7,
        num_flow_stats=11,
        max_packets=10,
        use_flow_stats=use_flow_stats,
        ppi_embedding="discrete",
    ).eval()

    ppi = torch.zeros((4, 3, 30))
    ppi[:, 0, :6] = torch.randint(0, 300, (4, 6)).float()
    ppi[:, 1, :6] = torch.where(torch.rand(4, 6) > 0.5, 1.0, -1.0)
    ppi[:, 2, :6] = torch.randint(21, 1473, (4, 6)).float()
    fs = torch.rand((4, 11)) * 100 if use_flow_stats else None

    with torch.no_grad():
        out = model(ppi, fs)
        # Garbage in padded slots (DIR stays 0) must not change the logits.
        noisy = ppi.clone()
        noisy[:, 0, 6:] = 777.0
        noisy[:, 2, 6:] = 0.0
        out_noisy = model(noisy, fs)
        # Changing one packet size by a single byte must change the logits.
        bumped = ppi.clone()
        bumped[:, 2, 0] = torch.where(bumped[:, 2, 0] < 1400, bumped[:, 2, 0] + 1, bumped[:, 2, 0] - 1)
        out_bumped = model(bumped, fs)

    assert out.shape == (4, 7)
    assert torch.isfinite(out).all()
    assert torch.allclose(out, out_noisy, atol=1e-6)
    assert not torch.allclose(out, out_bumped, atol=1e-6)


@pytest.mark.parametrize("model_name", ["p2s_transformer", "cnn1d"])
def test_discrete_embedding_adds_parameters_and_scalar_stays_default(model_name: str):
    kwargs = {"num_classes": 7, "max_packets": 30, "use_flow_stats": False}
    scalar = build_model(model_name, **kwargs)
    discrete = build_model(model_name, ppi_embedding="discrete", **kwargs)

    assert scalar.ppi_embedding == "scalar"
    assert discrete.ppi_embedding == "discrete"
    n_scalar = sum(p.numel() for p in scalar.parameters())
    n_discrete = sum(p.numel() for p in discrete.parameters())
    assert n_discrete > n_scalar
    # Old checkpoints carry no ppi_embedding key: their state dict must still load.
    build_model(model_name, **kwargs).load_state_dict(scalar.state_dict())


@pytest.mark.parametrize("model_name", ["p2s_transformer", "cnn1d"])
def test_discrete_embedding_rejects_prescaled_inputs_and_unknown_modes(model_name: str):
    with pytest.raises(ValueError, match="discrete"):
        build_model(model_name, num_classes=7, ppi_embedding="discrete", ppi_prescaled=True)
    with pytest.raises(ValueError, match="ppi_embedding"):
        build_model(model_name, num_classes=7, ppi_embedding="onehot")


def test_discrete_embedding_handles_all_padded_rows():
    model = build_model(
        "p2s_transformer", num_classes=5, max_packets=5, use_flow_stats=False,
        ppi_embedding="discrete",
    ).eval()
    with torch.no_grad():
        out = model(torch.zeros((3, 3, 30)), None)
    assert torch.isfinite(out).all()
