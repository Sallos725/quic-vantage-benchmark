"""Tests for training engine, metrics, checkpoint round-trip, and CUDA AMP."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

import quic_p2s.engine as engine_mod
import quic_p2s.train as train_mod
from quic_p2s.data import make_synthetic_dataloaders
from quic_p2s.engine import (
    TrainConfig,
    fit,
    load_checkpoint,
    save_checkpoint,
    train_one_epoch,
)
from quic_p2s.metrics import compute_classification_metrics, compute_per_class_metrics
from quic_p2s.models import build_model
from quic_p2s.train import build_data_bundle, run_training


def test_compute_classification_metrics():
    logits = torch.tensor(
        [
            [10.0, 1.0, 0.0, 0.0, 0.0, 0.0],  # pred 0, target 0 -> top1+top5
            [1.0, 9.0, 2.0, 0.0, 0.0, 0.0],  # pred 1, target 2 -> top5 only
            [-1.0, 0.0, 0.0, 0.0, 0.0, 5.0],  # pred 5, target 0 -> miss (6th place)
            [0.0, 0.0, 8.0, 1.0, 0.0, 0.0],  # pred 2, target 2 -> top1+top5
        ]
    )
    targets = torch.tensor([0, 2, 0, 2])
    m = compute_classification_metrics(logits, targets)
    assert m["top1"] == pytest.approx(0.5)
    assert m["top5"] == pytest.approx(0.75)
    assert 0.0 <= m["macro_f1"] <= 1.0

    # Also handles fewer than 5 classes cleanly
    small = compute_classification_metrics(torch.eye(3), torch.tensor([0, 1, 2]))
    assert small["top1"] == pytest.approx(1.0)
    assert small["top5"] == pytest.approx(1.0)
    assert small["macro_f1"] == pytest.approx(1.0)


@pytest.mark.parametrize("model_name", ["p2s_transformer", "cnn1d"])
def test_checkpoint_save_load_roundtrip_identical_outputs(tmp_path: Path, model_name: str):
    torch.manual_seed(7)
    model_kwargs = {
        "num_classes": 12,
        "num_flow_stats": 11,
        "max_packets": 10,
        "use_flow_stats": True,
        "d_model": 64,
        "n_heads": 4,
        "n_layers": 2,
    }
    model = build_model(model_name, **model_kwargs)
    model.eval()

    bundle = make_synthetic_dataloaders(
        train_samples=16,
        val_samples=8,
        num_classes=12,
        batch_size=8,
        seed=5,
    )
    _, ppi, fs, _ = next(iter(bundle.val_loader))

    with torch.no_grad():
        expected = model(ppi, fs)

    ckpt_file = tmp_path / f"{model_name}.pt"
    save_checkpoint(
        path=ckpt_file,
        model=model,
        config={"model": model_name, "model_kwargs": model_kwargs},
        epoch=3,
        metrics={"top1": 0.9},
    )

    reloaded, ckpt = load_checkpoint(ckpt_file, map_location="cpu")
    reloaded.eval()
    assert ckpt["epoch"] == 3
    assert ckpt["metrics"]["top1"] == pytest.approx(0.9)

    with torch.no_grad():
        actual = reloaded(ppi, fs)

    assert torch.allclose(expected, actual, atol=1e-6)


def test_short_training_loss_decreases(tmp_path: Path):
    bundle = make_synthetic_dataloaders(
        train_samples=512,
        val_samples=128,
        num_classes=16,
        batch_size=64,
        seed=42,
    )
    model = build_model(
        "p2s_transformer",
        num_classes=16,
        num_flow_stats=bundle.num_flow_stats,
        d_model=64,
        n_heads=4,
        n_layers=2,
        max_packets=30,
        use_flow_stats=True,
    )
    ckpt_path = tmp_path / "short.pt"
    res = fit(
        model=model,
        train_loader=bundle.train_loader,
        val_loader=bundle.val_loader,
        train_config=TrainConfig(epochs=4, lr=3e-3, amp=False, device="cpu", seed=42),
        model_config={
            "model": "p2s_transformer",
            "model_kwargs": {
                "num_classes": 16,
                "num_flow_stats": bundle.num_flow_stats,
                "d_model": 64,
                "n_heads": 4,
                "n_layers": 2,
                "max_packets": 30,
                "use_flow_stats": True,
            },
        },
        checkpoint_path=ckpt_path,
        verbose=False,
    )
    assert res["final"]["train_loss"] < res["first"]["train_loss"]
    assert ckpt_path.exists()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("model_name", ["p2s_transformer", "cnn1d"])
@pytest.mark.parametrize("use_flow_stats", [True, False])
def test_cuda_amp_training_step(model_name: str, use_flow_stats: bool):
    device = torch.device("cuda")
    bundle = make_synthetic_dataloaders(
        train_samples=128,
        val_samples=64,
        num_classes=20,
        batch_size=64,
        seed=99,
    )
    model = build_model(
        model_name,
        num_classes=20,
        num_flow_stats=bundle.num_flow_stats,
        max_packets=10,
        use_flow_stats=use_flow_stats,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=True)

    metrics = train_one_epoch(
        model=model,
        loader=bundle.train_loader,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        scaler=scaler,
        use_amp=True,
        grad_clip=1.0,
    )
    assert metrics["loss"] > 0.0 and torch.isfinite(torch.tensor(metrics["loss"]))


def test_run_training_evaluates_test_loader_synthetic(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    ckpt_path = tmp_path / "best.pt"
    json_path = tmp_path / "res.json"
    cfg = {
        "dataset": "synthetic",
        "synthetic_train_samples": 256,
        "synthetic_val_samples": 64,
        "synthetic_test_samples": 64,
        "num_classes": 12,
        "num_flow_stats": 11,
        "model": "cnn1d",
        "max_packets": 10,
        "use_flow_stats": True,
        "allow_flow_stats_with_early_packets": True,
        "epochs": 2,
        "batch_size": 64,
        "test_batch_size": 64,
        "lr": 3e-3,
        "amp": False,
        "device": "cpu",
        "seed": 42,
    }
    result = run_training(
        cfg=cfg,
        checkpoint_path=ckpt_path,
        results_json_path=json_path,
        verbose=True,
    )
    out = capsys.readouterr().out
    assert "[test]" in out
    assert "test" in result
    for key in ("top1", "top5", "macro_f1", "loss"):
        assert key in result["test"]
        assert torch.isfinite(torch.tensor(result["test"][key]))
    assert 0.0 <= result["test"]["top1"] <= result["test"]["top5"] <= 1.0

    saved = json.loads(json_path.read_text(encoding="utf-8"))
    assert saved["test"] == result["test"]


def test_cesnet_cli_flags_and_build_data_bundle_plumbing(monkeypatch: pytest.MonkeyPatch):
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "train.py"
    spec = importlib.util.spec_from_file_location("train_cli_script", script_path)
    assert spec is not None and spec.loader is not None
    cli_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli_mod)

    captured: dict[str, object] = {}
    fake_bundle = make_synthetic_dataloaders(
        train_samples=64,
        val_samples=32,
        test_samples=32,
        num_classes=10,
        batch_size=32,
        test_batch_size=32,
        seed=7,
    )

    def _fake_load_cesnet(**kwargs):
        captured.update(kwargs)
        return fake_bundle

    monkeypatch.setattr(train_mod, "load_cesnet_quic22", _fake_load_cesnet)

    args = cli_mod.parse_args(
        [
            "--dataset",
            "cesnet",
            "--size",
            "S",
            "--data-root",
            "/tmp/mock-cesnet",
            "--train-period",
            "W-2022-44",
            "--test-period",
            "W45-47",
            "--val-period",
            "W-2022-45",
            "--use-packet-histograms",
            "--use-cesnet-scalers",
            "--train-size",
            "50000",
            "--test-size",
            "10000",
            "--epochs",
            "1",
            "--device",
            "cpu",
            "--no-amp",
        ]
    )
    cfg = cli_mod.merge_config(args)
    bundle = build_data_bundle(cfg)
    assert bundle is fake_bundle
    assert captured["data_root"] == "/tmp/mock-cesnet"
    assert captured["size"] == "S"
    assert captured["train_period_name"] == "W-2022-44"
    assert captured["test_period_name"] == "W45-47"
    assert captured["val_period_name"] == "W-2022-45"
    assert captured["use_packet_histograms"] is True
    assert captured["use_cesnet_scalers"] is True
    assert captured["train_size"] == 50000
    assert captured["test_known_size"] == 10000

    # Also verify 'all' passes through unchanged
    args_all = cli_mod.parse_args(
        ["--dataset", "cesnet", "--train-size", "all", "--test-size", "all"]
    )
    cfg_all = cli_mod.merge_config(args_all)
    build_data_bundle(cfg_all)
    assert captured["train_size"] == "all"
    assert captured["test_known_size"] == "all"
    assert captured["cesnet_dataset"] == "quic22"
    assert captured["fixed_class_names"] is None

    # A non-default dataset is passed through, and its standard data root is used when none is given
    args_ext = cli_mod.parse_args(["--dataset", "cesnet", "--cesnet-dataset", "quicext25"])
    cfg_ext = cli_mod.merge_config(args_ext)
    cfg_ext.pop("data_root", None)
    build_data_bundle(cfg_ext)
    assert captured["cesnet_dataset"] == "quicext25"
    assert captured["data_root"] == "data/cesnet-quicext25"

    # Verify run_training records period names and evaluates test_loader for cesnet
    res = run_training(cfg=cfg, verbose=False)
    assert res["train_period_name"] == "W-2022-44"
    assert res["test_period_name"] == "W45-47"
    assert "test" in res
    assert set(res["test"].keys()) == {"top1", "top5", "macro_f1", "macro_f1_all_classes", "macro_f1_classes", "loss"}


def test_fit_history_telemetry_keys_and_max_steps(tmp_path: Path):
    bundle = make_synthetic_dataloaders(
        train_samples=256,
        val_samples=64,
        num_classes=10,
        batch_size=32,
        test_batch_size=32,
        seed=42,
    )
    model = build_model(
        "cnn1d",
        num_classes=10,
        num_flow_stats=bundle.num_flow_stats,
        max_packets=10,
        use_flow_stats=True,
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_path = tmp_path / "telemetry.pt"
    res = fit(
        model=model,
        train_loader=bundle.train_loader,
        val_loader=bundle.val_loader,
        train_config=TrainConfig(
            epochs=2,
            lr=1e-3,
            amp=(device == "cuda"),
            device=device,
            seed=42,
            max_steps_per_epoch=2,
        ),
        model_config={
            "model": "cnn1d",
            "model_kwargs": {
                "num_classes": 10,
                "num_flow_stats": bundle.num_flow_stats,
                "max_packets": 10,
                "use_flow_stats": True,
            },
        },
        class_names=bundle.class_names,
        checkpoint_path=ckpt_path,
        verbose=False,
    )

    required_keys = {
        "epoch",
        "train_loss",
        "val_top1",
        "val_top5",
        "val_macro_f1",
        "epoch_time_s",
        "train_samples_per_s",
        "train_steps_per_s",
        "peak_train_vram_mib",
        "peak_reserved_mib",
    }
    assert len(res["history"]) == 2
    for row in res["history"]:
        assert required_keys.issubset(row.keys())
        assert row["epoch_time_s"] > 0.0
        assert row["train_samples_per_s"] > 0.0
        assert row["train_steps_per_s"] > 0.0
        assert row["train_steps"] == 2
        assert row["train_samples"] == 64
        if device == "cuda":
            assert row["peak_train_vram_mib"] > 0.0
            assert row["peak_reserved_mib"] >= row["peak_train_vram_mib"]

    _, ckpt = load_checkpoint(ckpt_path, map_location="cpu")
    assert ckpt["class_names"] == bundle.class_names


def test_early_stopping_triggers_and_keeps_best_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    bundle = make_synthetic_dataloaders(
        train_samples=64,
        val_samples=32,
        num_classes=8,
        batch_size=32,
        seed=11,
    )
    model = build_model(
        "cnn1d",
        num_classes=8,
        num_flow_stats=bundle.num_flow_stats,
        max_packets=10,
        use_flow_stats=False,
    )

    # Controlled val_macro_f1 trajectory: peaks at epoch 2, then 2 non-improving epochs (3, 4)
    val_sequence = iter(
        [
            {"loss": 2.0, "top1": 0.40, "top5": 0.80, "macro_f1": 0.35},
            {"loss": 1.2, "top1": 0.72, "top5": 0.95, "macro_f1": 0.70},
            {"loss": 1.3, "top1": 0.75, "top5": 0.96, "macro_f1": 0.68},
            {"loss": 1.4, "top1": 0.76, "top5": 0.96, "macro_f1": 0.65},
            {"loss": 1.5, "top1": 0.77, "top5": 0.96, "macro_f1": 0.60},
        ]
    )

    def _fake_evaluate(*args, **kwargs):
        return next(val_sequence)

    monkeypatch.setattr(engine_mod, "evaluate", _fake_evaluate)

    ckpt_path = tmp_path / "early_stop.pt"
    res = fit(
        model=model,
        train_loader=bundle.train_loader,
        val_loader=bundle.val_loader,
        train_config=TrainConfig(
            epochs=5,
            lr=1e-3,
            amp=False,
            device="cpu",
            seed=11,
            patience=2,
        ),
        model_config={
            "model": "cnn1d",
            "model_kwargs": {
                "num_classes": 8,
                "num_flow_stats": bundle.num_flow_stats,
                "max_packets": 10,
                "use_flow_stats": False,
            },
        },
        class_names=bundle.class_names,
        checkpoint_path=ckpt_path,
        verbose=False,
    )

    assert res["early_stopped"] is True
    assert res["epochs_completed"] == 4
    assert len(res["history"]) == 4
    assert res["best_epoch"] == 2
    assert res["best_val"]["macro_f1"] == pytest.approx(0.70)

    _, ckpt = load_checkpoint(ckpt_path, map_location="cpu")
    assert ckpt["epoch"] == 2
    assert ckpt["metrics"]["macro_f1"] == pytest.approx(0.70)
    assert ckpt["class_names"] == bundle.class_names


def test_compute_per_class_metrics_matches_hand_computed_values():
    # 4 classes; class 3 never appears in targets or predictions.
    logits = torch.tensor(
        [
            [5.0, 0.0, 0.0, 0.0],  # pred 0, target 0
            [5.0, 0.0, 0.0, 0.0],  # pred 0, target 1
            [0.0, 5.0, 0.0, 0.0],  # pred 1, target 1
            [0.0, 0.0, 5.0, 0.0],  # pred 2, target 2
            [0.0, 0.0, 5.0, 0.0],  # pred 2, target 2
        ]
    )
    targets = torch.tensor([0, 1, 1, 2, 2])
    pc = compute_per_class_metrics(logits, targets)

    assert pc["support"] == [1, 2, 2, 0]
    assert pc["recall"] == pytest.approx([1.0, 0.5, 1.0, 0.0])
    assert pc["precision"] == pytest.approx([0.5, 1.0, 1.0, 0.0])
    assert pc["f1"] == pytest.approx([2 / 3, 2 / 3, 1.0, 0.0])
    # Macro-F1 over classes present in targets/preds must agree with the aggregate metric.
    agg = compute_classification_metrics(logits, targets)
    assert agg["macro_f1"] == pytest.approx(sum(pc["f1"][:3]) / 3)


def test_evaluate_script_synthetic_roundtrip(tmp_path: Path):
    ckpt_path = tmp_path / "synth_1ep.pt"
    train_json = tmp_path / "train.json"
    eval_json = tmp_path / "eval.json"

    cfg = {
        "dataset": "synthetic",
        "synthetic_train_samples": 192,
        "synthetic_val_samples": 64,
        "synthetic_test_samples": 0,
        "num_classes": 12,
        "num_flow_stats": 11,
        "model": "p2s_transformer",
        "d_model": 64,
        "n_heads": 4,
        "n_layers": 2,
        "max_packets": 10,
        "use_flow_stats": True,
        "allow_flow_stats_with_early_packets": True,
        "epochs": 1,
        "batch_size": 64,
        "test_batch_size": 64,
        "lr": 3e-3,
        "amp": False,
        "device": "cpu",
        "seed": 42,
    }
    run_training(
        cfg=cfg,
        checkpoint_path=ckpt_path,
        results_json_path=train_json,
        verbose=False,
    )

    _, ckpt = load_checkpoint(ckpt_path, map_location="cpu")
    assert ckpt["class_names"] == [f"quic_app_{i:03d}" for i in range(12)]

    repo_root = Path(__file__).resolve().parents[1]
    eval_script = repo_root / "scripts" / "evaluate.py"
    proc = subprocess.run(
        [
            sys.executable,
            str(eval_script),
            "--checkpoint",
            str(ckpt_path),
            "--dataset",
            "synthetic",
            "--test-periods",
            "W-2022-45",
            "W-2022-46",
            "W-2022-47",
            "--test-size",
            "64",
            "--device",
            "cpu",
            "--no-amp",
            "--per-class",
            "--out",
            str(eval_json),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert eval_json.exists()

    payload = json.loads(eval_json.read_text(encoding="utf-8"))
    assert payload["model"] == "p2s_transformer"
    assert payload["class_names_in_checkpoint"] is True
    assert payload["class_names_verified"] is True
    assert set(payload["periods"].keys()) == {"W-2022-45", "W-2022-46", "W-2022-47"}

    for period in ("W-2022-45", "W-2022-46", "W-2022-47"):
        m = payload["periods"][period]
        for key in ("top1", "top5", "macro_f1", "loss", "n_samples", "eval_time_s", "flows_per_sec"):
            assert key in m
        assert m["n_samples"] == 64
        assert m["eval_time_s"] > 0.0
        assert m["flows_per_sec"] > 0.0
        assert 0.0 <= m["top1"] <= m["top5"] <= 1.0

    assert payload["class_names"] == [f"quic_app_{i:03d}" for i in range(12)]
    for period in ("W-2022-45", "W-2022-46", "W-2022-47"):
        pc = payload["per_class"][period]
        assert all(len(pc[key]) == 12 for key in ("precision", "recall", "f1", "support"))
        assert sum(pc["support"]) == 64

    w45 = payload["periods"]["W-2022-45"]
    w46 = payload["periods"]["W-2022-46"]
    w47 = payload["periods"]["W-2022-47"]
    assert payload["drift"]["baseline_period"] == "W-2022-45"
    assert payload["drift"]["W-2022-45_to_W-2022-46"]["top1_drop"] == pytest.approx(
        w45["top1"] - w46["top1"]
    )
    assert payload["drift"]["W-2022-45_to_W-2022-47"]["macro_f1_drop"] == pytest.approx(
        w45["macro_f1"] - w47["macro_f1"]
    )


def test_class_names_from_checkpoint_roundtrip(tmp_path):
    import pytest
    import torch

    from quic_p2s.train import class_names_from_checkpoint

    with_names = tmp_path / "with_names.pt"
    torch.save({"class_names": ["alpha", "beta", "gamma"]}, with_names)
    assert class_names_from_checkpoint(with_names) == ["alpha", "beta", "gamma"]

    without_names = tmp_path / "without_names.pt"
    torch.save({"model_state_dict": {}}, without_names)
    with pytest.raises(ValueError, match="class_names"):
        class_names_from_checkpoint(without_names)


def _tiny_cfg(**extra):
    cfg = {
        "dataset": "synthetic", "synthetic_train_samples": 128, "synthetic_val_samples": 32,
        "synthetic_test_samples": 32, "num_classes": 6, "num_flow_stats": 11, "model": "p2s_transformer",
        "d_model": 32, "n_heads": 2, "n_layers": 1, "max_packets": 30, "use_flow_stats": False,
        "epochs": 1, "batch_size": 32, "test_batch_size": 32, "amp": False, "device": "cpu", "seed": 5,
    }
    cfg.update(extra)
    return cfg


def test_same_seed_gives_the_same_initial_weights_and_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    initial = []
    real_fit = train_mod.fit

    def spy(model, *args, **kwargs):
        initial.append({k: v.detach().clone() for k, v in model.state_dict().items()})
        return real_fit(model, *args, **kwargs)

    monkeypatch.setattr(train_mod, "fit", spy)
    states = []
    for i, seed in enumerate((5, 5, 6)):
        path = tmp_path / f"run{i}.pt"
        run_training(_tiny_cfg(seed=seed), checkpoint_path=path, verbose=False)
        states.append(torch.load(path, weights_only=True)["model_state_dict"])
    same = lambda a, b: all(torch.equal(a[k], b[k]) for k in a)  # noqa: E731
    assert same(initial[0], initial[1]) and same(states[0], states[1])
    assert not same(initial[0], initial[2])


def test_flow_stats_with_early_packets_must_be_asked_for():
    with pytest.raises(ValueError, match="end-of-flow"):
        run_training(_tiny_cfg(max_packets=10, use_flow_stats=True), verbose=False)
    res = run_training(_tiny_cfg(max_packets=10, use_flow_stats=True, allow_flow_stats_with_early_packets=True), verbose=False)
    assert res["uses_end_of_flow_statistics"] is True


def test_macro_f1_conventions():
    # Class 2 is neither a target nor predicted: it only lowers the all-classes average.
    logits = torch.tensor([[5.0, 0, 0], [0, 5.0, 0], [5.0, 0, 0]])
    m = compute_classification_metrics(logits, torch.tensor([0, 1, 1]))
    assert m["macro_f1_classes"] == 2
    assert m["macro_f1_all_classes"] == pytest.approx(m["macro_f1"] * 2 / 3)


def test_provenance_records_commit_environment_and_file_hashes(tmp_path: Path):
    from quic_p2s import provenance

    data = tmp_path / "input.bin"
    data.write_bytes(b"abc")
    rec = provenance.collect({"input": data, "missing": tmp_path / "nope", "skipped": None})
    assert rec["files"]["input"]["sha256"] == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert rec["files"]["missing"]["exists"] is False
    assert provenance.shown_path(provenance.REPO_ROOT / "results" / "x.json") == "results/x.json"
    assert provenance.shown_path(Path.home() / "elsewhere" / "x.npz") == "~/elsewhere/x.npz"
    assert str(Path.home()) not in json.dumps(provenance.collect({"gone": Path.home() / "no-such-file"}))
    directory = provenance.describe_file(tmp_path)
    assert directory["files"]["input.bin"]["sha256"] == rec["files"]["input"]["sha256"]
    assert "skipped" not in rec["files"]
    assert {"commit", "branch", "dirty_files"} <= set(rec["git"])
    assert rec["environment"]["packages"]["torch"] is not None
    json.dumps(rec)

    res = run_training(_tiny_cfg(), verbose=False)
    assert res["provenance"]["git"]["commit"] == rec["git"]["commit"]
