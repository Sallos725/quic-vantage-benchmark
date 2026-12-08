"""Tests for literature SOTA baseline models (tcnet_30pkt, df_net, fs_net, resnet1d, mm_cesnet_v2)."""

from __future__ import annotations

import pytest
import torch

from quic_p2s.data import PPI_DIR_POS, PPI_IPT_POS, PPI_SIZE_POS, SyntheticQUICDataset
from quic_p2s.models import build_model
from quic_p2s.train import run_training


@pytest.mark.parametrize(
    ("model_name", "use_flow_stats"),
    [
        ("tcnet_30pkt", False),
        ("df_net", False),
        ("df_net", True),
        ("fs_net", False),
        ("fs_net", True),
        ("resnet1d", False),
        ("resnet1d", True),
        ("mm_cesnet_v2", True),
    ],
)
def test_sota_forward_and_backward(model_name: str, use_flow_stats: bool):
    batch_size = 6
    num_classes = 13
    num_flow_stats = 11

    ds = SyntheticQUICDataset(
        num_samples=batch_size,
        num_classes=num_classes,
        num_flow_stats=num_flow_stats,
        seed=7,
    )
    model = build_model(
        model_name,
        num_classes=num_classes,
        num_flow_stats=num_flow_stats,
        max_packets=30,
        use_flow_stats=use_flow_stats,
    )
    fs = ds.flowstats if use_flow_stats else None
    logits = model(ds.ppi, fs)
    assert logits.shape == (batch_size, num_classes)
    assert torch.isfinite(logits).all()

    loss = torch.nn.functional.cross_entropy(logits, ds.labels)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert any(g.abs().sum().item() > 0.0 for g in grads)


@pytest.mark.parametrize("model_name", ["tcnet_30pkt", "df_net", "fs_net", "resnet1d"])
def test_sota_all_masked_and_extreme_values(model_name: str):
    model = build_model(model_name, num_classes=10, max_packets=30, use_flow_stats=False)
    ppi = torch.zeros((4, 3, 30), dtype=torch.float32)
    # Row 0 all masked; row 1 has out-of-range size & IPT to test clamping safety
    ppi[1, PPI_IPT_POS, :5] = torch.tensor([0.0, 99999.0, -5.0, 12.0, 500.0])
    ppi[1, PPI_DIR_POS, :5] = torch.tensor([1.0, -1.0, 1.0, -1.0, 1.0])
    ppi[1, PPI_SIZE_POS, :5] = torch.tensor([1200.0, 9000.0, 42.0, 1500.0, 1252.0])
    ppi[2, PPI_DIR_POS, :3] = 1.0
    ppi[2, PPI_SIZE_POS, :3] = 500.0

    logits = model(ppi, None)
    assert logits.shape == (4, 10)
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize("model_name", ["tcnet_30pkt", "df_net", "fs_net", "resnet1d"])
def test_sota_smoke_training_and_checkpoint_reload(tmp_path, model_name: str):
    ckpt = tmp_path / f"{model_name}.pt"
    out_json = tmp_path / f"{model_name}.json"
    cfg = {
        "dataset": "synthetic",
        "model": model_name,
        "max_packets": 30,
        "use_flow_stats": False,
        "epochs": 1,
        "batch_size": 32,
        "synthetic_train_samples": 64,
        "synthetic_val_samples": 32,
        "num_classes": 8,
        "device": "cpu",
        "amp": False,
        "seed": 42,
    }
    res = run_training(cfg, checkpoint_path=ckpt, results_json_path=out_json, verbose=False)
    assert ckpt.exists()
    assert out_json.exists()
    assert res["model"] == model_name
    assert res["params"] > 100_000
