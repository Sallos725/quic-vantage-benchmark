"""Tests for Packet2SourceTransformer and BaselineCNN1D models."""

from __future__ import annotations

import pytest
import torch

from quic_p2s.data import PPI_DIR_POS, PPI_IPT_POS, PPI_SIZE_POS, SyntheticQUICDataset
from quic_p2s.models import BaselineCNN1D, Packet2SourceTransformer, build_model


@pytest.mark.parametrize("model_name", ["p2s_transformer", "cnn1d"])
@pytest.mark.parametrize("use_flow_stats", [True, False])
def test_forward_and_backward_shapes(model_name: str, use_flow_stats: bool):
    batch_size = 8
    num_classes = 17
    num_flow_stats = 11

    ds = SyntheticQUICDataset(
        num_samples=batch_size,
        num_classes=num_classes,
        num_flow_stats=num_flow_stats,
        seed=10,
    )
    model = build_model(
        model_name,
        num_classes=num_classes,
        num_flow_stats=num_flow_stats,
        max_packets=30,
        use_flow_stats=use_flow_stats,
    )

    flowstats = ds.flowstats if use_flow_stats else None
    logits = model(ds.ppi, flowstats)
    assert logits.shape == (batch_size, num_classes)
    assert torch.isfinite(logits).all()

    loss = torch.nn.functional.cross_entropy(logits, ds.labels)
    loss.backward()

    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert any(g.abs().sum().item() > 0.0 for g in grads)


@pytest.mark.parametrize("model_name", ["p2s_transformer", "cnn1d"])
@pytest.mark.parametrize("k", [5, 10, 30])
def test_max_packets_truncation(model_name: str, k: int):
    ds = SyntheticQUICDataset(num_samples=6, num_classes=12, num_flow_stats=11, seed=22)
    model = build_model(
        model_name,
        num_classes=12,
        num_flow_stats=11,
        max_packets=k,
        use_flow_stats=True,
    )
    model.eval()

    ppi_a = ds.ppi.clone()
    ppi_b = ds.ppi.clone()
    if k < 30:
        # Mutate packets strictly after index k -> must not change model output
        ppi_b[:, PPI_IPT_POS, k:] = 9999.0
        ppi_b[:, PPI_DIR_POS, k:] = -1.0
        ppi_b[:, PPI_SIZE_POS, k:] = 1499.0

    with torch.no_grad():
        out_a = model(ppi_a, ds.flowstats)
        out_b = model(ppi_b, ds.flowstats)

    assert out_a.shape == (6, 12)
    assert torch.isfinite(out_a).all()
    assert torch.allclose(out_a, out_b, atol=1e-6)


def test_transformer_padding_mask_invariance_in_eval():
    torch.manual_seed(0)
    model = Packet2SourceTransformer(
        num_classes=15,
        num_flow_stats=11,
        d_model=64,
        n_heads=4,
        n_layers=2,
        dropout=0.1,
        max_packets=30,
        use_flow_stats=False,
    )
    model.eval()

    # Construct flows with strictly 8 valid packets and 22 padded positions
    ppi_clean = torch.zeros((4, 3, 30), dtype=torch.float32)
    ppi_clean[:, PPI_IPT_POS, :8] = torch.rand((4, 8)) * 200.0
    ppi_clean[:, PPI_DIR_POS, :8] = torch.where(torch.rand((4, 8)) > 0.5, 1.0, -1.0)
    ppi_clean[:, PPI_SIZE_POS, :8] = torch.rand((4, 8)) * 1200.0 + 100.0

    # Variant 1: padded slots have DIR == 0, SIZE == 0, but arbitrary IPT garbage
    ppi_mut_ipt = ppi_clean.clone()
    ppi_mut_ipt[:, PPI_IPT_POS, 8:] = 12345.0

    # Variant 2: padded slots have SIZE == 0, but arbitrary IPT and DIR garbage
    ppi_mut_size0 = ppi_clean.clone()
    ppi_mut_size0[:, PPI_IPT_POS, 8:] = 54321.0
    ppi_mut_size0[:, PPI_DIR_POS, 8:] = 1.0

    # Variant 3: padded slots have DIR == 0, but arbitrary IPT and SIZE garbage
    ppi_mut_dir0 = ppi_clean.clone()
    ppi_mut_dir0[:, PPI_IPT_POS, 8:] = 7777.0
    ppi_mut_dir0[:, PPI_SIZE_POS, 8:] = 1400.0

    with torch.no_grad():
        out_clean = model(ppi_clean)
        out_ipt = model(ppi_mut_ipt)
        out_size0 = model(ppi_mut_size0)
        out_dir0 = model(ppi_mut_dir0)

    assert torch.allclose(out_clean, out_ipt, atol=1e-5)
    assert torch.allclose(out_clean, out_size0, atol=1e-5)
    assert torch.allclose(out_clean, out_dir0, atol=1e-5)


@pytest.mark.parametrize("model_name", ["p2s_transformer", "cnn1d"])
def test_all_masked_row_produces_finite_output_and_grad(model_name: str):
    model = build_model(
        model_name,
        num_classes=10,
        num_flow_stats=11,
        max_packets=10,
        use_flow_stats=True,
    )
    ppi = torch.zeros((4, 3, 30), dtype=torch.float32)
    # Leave rows 0 and 2 completely masked (all zeros); populate rows 1 and 3
    ppi[1, PPI_DIR_POS, :5] = 1.0
    ppi[1, PPI_SIZE_POS, :5] = 500.0
    ppi[3, PPI_DIR_POS, :3] = -1.0
    ppi[3, PPI_SIZE_POS, :3] = 900.0

    fs = torch.ones((4, 11), dtype=torch.float32)
    labels = torch.tensor([0, 1, 2, 3], dtype=torch.long)

    logits = model(ppi, fs)
    assert logits.shape == (4, 10)
    assert torch.isfinite(logits).all()

    loss = torch.nn.functional.cross_entropy(logits, labels)
    assert torch.isfinite(loss)
    loss.backward()
    for p in model.parameters():
        if p.requires_grad and p.grad is not None:
            assert torch.isfinite(p.grad).all()


def test_build_model_unknown_raises():
    with pytest.raises(ValueError, match="Unknown model"):
        build_model("nonexistent_model", num_classes=10)
    assert isinstance(build_model("p2s_transformer", num_classes=10), Packet2SourceTransformer)
    assert isinstance(build_model("cnn1d", num_classes=10), BaselineCNN1D)


def test_masked_batch_norm_ignores_padding_in_training_and_matches_plain_in_eval():
    from quic_p2s.models.baseline_cnn import MaskedBatchNorm1d

    torch.manual_seed(0)
    x = torch.randn(4, 3, 10)
    valid = torch.ones(4, 10, dtype=torch.bool)
    valid[:, 6:] = False
    x_padded = x.masked_fill(~valid.unsqueeze(1), 0.0)

    norm = MaskedBatchNorm1d(3, momentum=1.0).train()
    norm(x_padded, valid)
    real = x[:, :, :6].transpose(0, 1).reshape(3, -1)
    torch.testing.assert_close(norm.running_mean, real.mean(dim=1))
    torch.testing.assert_close(norm.running_var, real.var(dim=1, unbiased=True))

    plain = torch.nn.BatchNorm1d(3)
    plain.load_state_dict(norm.state_dict())
    norm.eval(), plain.eval()
    torch.testing.assert_close(norm(x_padded, valid), plain(x_padded))


def test_cnn_masked_norm_flag_keeps_state_dict_and_eval_outputs():
    torch.manual_seed(0)
    kwargs = {"num_classes": 5, "max_packets": 10, "use_flow_stats": False}
    masked = build_model("cnn1d", masked_norm=True, **kwargs).eval()
    plain = build_model("cnn1d", masked_norm=False, **kwargs).eval()
    plain.load_state_dict(masked.state_dict())
    ppi = torch.zeros(3, 3, 10)
    ppi[:, 0, 1:7] = torch.rand(3, 6) * 50
    ppi[:, 1, :7] = torch.tensor([1.0, -1.0, 1.0, -1.0, -1.0, 1.0, -1.0])
    ppi[:, 2, :7] = torch.randint(50, 1400, (3, 7)).float()
    torch.testing.assert_close(masked(ppi), plain(ppi))
