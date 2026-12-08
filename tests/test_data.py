"""Tests for synthetic QUIC dataset, PPI preprocessing, and lazy CESNET adapter."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch

from quic_p2s.data import (
    DEFAULT_FLOWSTATS_DIM,
    DEFAULT_NUM_CLASSES,
    PPI_DIR_POS,
    PPI_IPT_POS,
    PPI_MAX_LEN,
    PPI_SIZE_POS,
    SyntheticQUICDataset,
    make_synthetic_dataloaders,
    preprocess_flowstats,
    preprocess_ppi,
    unpack_batch,
)


def test_synthetic_dataset_shapes_dtypes_and_ranges():
    ds = SyntheticQUICDataset(num_samples=256, seed=123)
    assert len(ds) == 256
    assert ds.num_classes == DEFAULT_NUM_CLASSES == 102
    assert ds.num_flow_stats == DEFAULT_FLOWSTATS_DIM == 11

    ppi, fs, label = ds[0]
    assert ppi.shape == (3, PPI_MAX_LEN)
    assert ppi.dtype == torch.float32
    assert fs.shape == (DEFAULT_FLOWSTATS_DIM,)
    assert fs.dtype == torch.float32
    assert label.ndim == 0
    assert label.dtype == torch.int64

    # Check channel invariants over full dataset
    ipts = ds.ppi[:, PPI_IPT_POS, :]
    dirs = ds.ppi[:, PPI_DIR_POS, :]
    sizes = ds.ppi[:, PPI_SIZE_POS, :]

    assert (ipts >= 0.0).all()
    assert torch.isin(dirs, torch.tensor([-1.0, 0.0, 1.0])).all()
    assert (sizes >= 0.0).all() and (sizes <= 1500.0).all()
    # Padding consistency: dir == 0 iff size == 0
    assert torch.equal(dirs == 0.0, sizes == 0.0)
    # Variable lengths: there should be both padded and non-padded trailing slots
    assert (dirs == 0.0).any()
    assert (dirs != 0.0).any()
    assert (ds.labels >= 0).all() and (ds.labels < 102).all()


def test_synthetic_dataset_deterministic():
    ds1 = SyntheticQUICDataset(num_samples=128, seed=7, prototype_seed=3)
    ds2 = SyntheticQUICDataset(num_samples=128, seed=7, prototype_seed=3)
    assert torch.equal(ds1.ppi, ds2.ppi)
    assert torch.equal(ds1.flowstats, ds2.flowstats)
    assert torch.equal(ds1.labels, ds2.labels)


def test_synthetic_dataloader_cesnet_tuple_format():
    bundle = make_synthetic_dataloaders(
        train_samples=64,
        val_samples=32,
        batch_size=16,
        test_batch_size=16,
        seed=42,
    )
    assert bundle.num_classes == 102
    assert bundle.num_flow_stats == 11
    assert bundle.ppi_prescaled is False
    assert bundle.flowstats_prescaled is False

    batch = next(iter(bundle.train_loader))
    assert len(batch) == 4
    other_df, ppi, fs, labels = batch
    assert isinstance(other_df, pd.DataFrame)
    assert ppi.shape == (16, 3, 30) and ppi.dtype == torch.float32
    assert fs.shape == (16, 11) and fs.dtype == torch.float32
    assert labels.shape == (16,) and labels.dtype == torch.int64

    # unpack_batch handles both 4-tuple and 3-tuple and numpy arrays
    u_ppi, u_fs, u_labels = unpack_batch(batch)
    assert torch.equal(u_ppi, ppi)
    assert torch.equal(u_fs, fs)
    assert torch.equal(u_labels, labels)

    np_batch = (
        pd.DataFrame(),
        ppi.numpy(),
        fs.numpy(),
        labels.numpy().astype(np.int32),
    )
    n_ppi, n_fs, n_labels = unpack_batch(np_batch)
    assert n_ppi.dtype == torch.float32
    assert n_fs.dtype == torch.float32
    assert n_labels.dtype == torch.int64


@pytest.mark.parametrize("k", [5, 10, 30])
def test_preprocess_ppi_truncation_and_scaling(k: int):
    ds = SyntheticQUICDataset(num_samples=8, seed=1)
    feats, pad_mask = preprocess_ppi(ds.ppi, max_packets=k, ppi_prescaled=False)
    assert feats.shape == (8, 3, k)
    assert pad_mask.shape == (8, k)
    assert pad_mask.dtype == torch.bool

    # Padded entries are strictly zeroed
    if pad_mask.any():
        assert (feats.transpose(1, 2)[pad_mask] == 0.0).all()

    # Non-padded sizes normalized to (0, 1]
    valid_sizes = feats[:, PPI_SIZE_POS, :][~pad_mask]
    assert (valid_sizes > 0.0).all() and (valid_sizes <= 1.0).all()


def test_preprocess_ppi_prescaled_no_double_scaling():
    ppi = torch.tensor(
        [[[0.5, -0.3, 0.0], [1.0, -1.0, 0.0], [1.2, -0.8, 0.0]]],
        dtype=torch.float32,
    )
    feats, pad_mask = preprocess_ppi(ppi, ppi_prescaled=True)
    assert torch.equal(pad_mask, torch.tensor([[False, False, True]]))
    assert torch.allclose(feats[:, :, :2], ppi[:, :, :2])
    assert (feats[:, :, 2] == 0.0).all()


def test_preprocess_flowstats_handles_large_raw_and_prescaled():
    raw = torch.tensor([[0.0, 1e6, -50.0]], dtype=torch.float32)
    scaled = preprocess_flowstats(raw, flowstats_prescaled=False)
    assert torch.isfinite(scaled).all()
    assert scaled[0, 1].item() < 20.0
    assert scaled[0, 2].item() < 0.0

    passthru = preprocess_flowstats(raw, flowstats_prescaled=True)
    assert torch.equal(passthru, raw)


def test_cesnet_lazy_import_does_not_import_datazoo():
    code = (
        "import sys; "
        "import quic_p2s; "
        "import quic_p2s.data.cesnet; "
        "assert 'cesnet_datazoo' not in sys.modules, 'cesnet_datazoo imported eagerly!'; "
        "assert 'cesnet_models' not in sys.modules, 'cesnet_models imported eagerly!'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, f"stderr: {proc.stderr}"


def test_cesnet_dataset_registry_and_default_roots():
    from quic_p2s.data.cesnet import CESNET_DATASETS, _dataset_entry, default_data_root

    assert set(CESNET_DATASETS) == {"quic22", "quicext25"}
    assert default_data_root() == "data/cesnet-quic22"
    assert default_data_root("quicext25") == "data/cesnet-quicext25"
    assert _dataset_entry("quicext25")[0] == "CESNET_QUICEXT_25"
    with pytest.raises(ValueError, match="Unsupported cesnet dataset"):
        _dataset_entry("tls22")
