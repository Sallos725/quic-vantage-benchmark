"""High-level training entry points and YAML configuration loading."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import torch
import yaml
from torch import nn

from quic_p2s.data.cesnet import all_application_names, default_data_root, load_cesnet_quic22
from quic_p2s.provenance import collect as collect_provenance
from quic_p2s.data.synthetic import DataBundle, make_synthetic_dataloaders
from quic_p2s.engine import (
    TrainConfig,
    evaluate,
    fit,
    load_checkpoint,
    resolve_device,
    save_checkpoint,
    set_seed,
    train_one_epoch,
)
from quic_p2s.metrics import count_parameters
from quic_p2s.models import build_model


def _parse_split_size(value: Any) -> int | Literal["all"]:
    if value is None:
        return "all"
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.lower() == "all":
            return "all"
        return int(stripped)
    return int(value)


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file into a plain dictionary."""
    with Path(path).open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data or {}


def class_names_from_checkpoint(path: str | Path) -> list[str]:
    """Read the class index → name list stored in a quic-p2s checkpoint."""
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=True)
    names = ckpt.get("class_names")
    if not names:
        raise ValueError(f"Checkpoint {path} does not store class_names.")
    return [str(n) for n in names]


def build_data_bundle(cfg: dict[str, Any]) -> DataBundle:
    """Build either synthetic or real CESNET-QUIC22 DataLoaders from config."""
    dataset_name = cfg.get("dataset", "synthetic")
    if dataset_name == "synthetic":
        return make_synthetic_dataloaders(
            train_samples=int(cfg.get("synthetic_train_samples", 8192)),
            val_samples=int(cfg.get("synthetic_val_samples", 2048)),
            test_samples=int(cfg.get("synthetic_test_samples", 0)),
            num_classes=int(cfg.get("num_classes", 102)),
            num_flow_stats=int(cfg.get("num_flow_stats", 11)),
            batch_size=int(cfg.get("batch_size", 256)),
            test_batch_size=int(cfg.get("test_batch_size", 512)),
            seed=int(cfg.get("seed", 42)),
            num_workers=int(cfg.get("num_workers", 0)),
        )
    if dataset_name == "cesnet":
        classes_from = cfg.get("classes_from_checkpoint")
        cesnet_dataset = str(cfg.get("cesnet_dataset", "quic22"))
        if classes_from and cfg.get("all_classes"):
            raise ValueError("Use either classes_from_checkpoint or all_classes, not both.")
        if classes_from:
            fixed_class_names = class_names_from_checkpoint(classes_from)
        elif cfg.get("all_classes"):
            fixed_class_names = all_application_names(cesnet_dataset)
        else:
            fixed_class_names = None
        return load_cesnet_quic22(
            fixed_class_names=fixed_class_names,
            cesnet_dataset=cesnet_dataset,
            min_train_samples_per_app=(
                int(cfg["min_train_samples_per_app"])
                if cfg.get("min_train_samples_per_app") is not None
                else None
            ),
            data_root=str(cfg.get("data_root") or default_data_root(cesnet_dataset)),
            size=str(cfg.get("size", "XS")),
            batch_size=int(cfg.get("batch_size", 256)),
            test_batch_size=int(cfg.get("test_batch_size", 2048)),
            train_period_name=str(cfg.get("train_period_name", "W-2022-44")),
            test_period_name=str(cfg.get("test_period_name", "W-2022-45")),
            val_period_name=str(cfg.get("val_period_name", "")),
            train_val_split_fraction=float(cfg.get("train_val_split_fraction", 0.2)),
            use_packet_histograms=bool(cfg.get("use_packet_histograms", False)),
            use_cesnet_scalers=bool(cfg.get("use_cesnet_scalers", False)),
            train_workers=int(cfg.get("train_workers", 4)),
            val_workers=int(cfg.get("val_workers", 1)),
            test_workers=int(cfg.get("test_workers", 1)),
            train_size=_parse_split_size(cfg.get("train_size", "all")),
            val_known_size=_parse_split_size(cfg.get("val_known_size", "all")),
            test_known_size=_parse_split_size(cfg.get("test_known_size", "all")),
            random_state=int(cfg.get("seed", 42)),
        )
    raise ValueError(f"Unsupported dataset '{dataset_name}'. Expected 'synthetic' or 'cesnet'.")


def run_training(
    cfg: dict[str, Any],
    checkpoint_path: str | Path | None = None,
    results_json_path: str | Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """End-to-end training run from a flat configuration dictionary."""
    # Seed before anything draws from the global RNGs, so the model's initial weights
    # follow ``seed`` too. Until 2026-11-28 the seed was set only inside ``fit()``,
    # after the model had been built, and initial weights differed between runs.
    set_seed(int(cfg.get("seed", 42)))
    bundle = build_data_bundle(cfg)

    model_name = str(cfg.get("model", "p2s_transformer"))
    model_kwargs: dict[str, Any] = {
        "num_classes": bundle.num_classes,
        "num_flow_stats": bundle.num_flow_stats,
        "d_model": int(cfg.get("d_model", 128)),
        "n_heads": int(cfg.get("n_heads", 4)),
        "n_layers": int(cfg.get("n_layers", 3)),
        "dropout": float(cfg.get("dropout", 0.1)),
        "max_packets": int(cfg.get("max_packets", 30)),
        "use_flow_stats": bool(cfg.get("use_flow_stats", True)),
        "ppi_prescaled": bundle.ppi_prescaled,
        "flowstats_prescaled": bundle.flowstats_prescaled,
        "ppi_embedding": str(cfg.get("ppi_embedding", "scalar")),
    }
    if model_name == "cnn1d":
        # Batch-norm statistics without padded positions (BaselineCNN1D); false reproduces
        # CNN training before 2026-11-28.
        model_kwargs["masked_norm"] = bool(cfg.get("masked_norm", True))
    if model_name == "tcnet_30pkt":
        model_kwargs["pretrained"] = bool(cfg.get("pretrained", False))
        if cfg.get("model_dir"):
            model_kwargs["model_dir"] = str(cfg["model_dir"])
    if "channels" in cfg and cfg["channels"] is not None:
        model_kwargs["channels"] = tuple(int(c) for c in cfg["channels"])

    # The 11 flow statistics (and packet histograms) are aggregated over the whole flow,
    # after it has ended. With fewer than 30 packets that leaks future information into
    # what is meant to be early classification, so it has to be asked for explicitly.
    if (
        model_kwargs["use_flow_stats"]
        and model_kwargs["max_packets"] < 30
        and not bool(cfg.get("allow_flow_stats_with_early_packets", False))
    ):
        raise ValueError(
            f"use_flow_stats=True with max_packets={model_kwargs['max_packets']} mixes end-of-flow "
            "statistics into early-packet classification. Use --no-flow-stats, or set "
            "allow_flow_stats_with_early_packets: true if that is intended."
        )

    model = build_model(model_name, **model_kwargs)
    num_params = count_parameters(model)

    train_cfg = TrainConfig(
        epochs=int(cfg.get("epochs", 5)),
        lr=float(cfg.get("lr", 1e-3)),
        weight_decay=float(cfg.get("weight_decay", 1e-2)),
        grad_clip=float(cfg.get("grad_clip", 1.0)),
        label_smoothing=float(cfg.get("label_smoothing", 0.05)),
        amp=bool(cfg.get("amp", True)),
        device=str(cfg.get("device", "auto")),
        seed=int(cfg.get("seed", 42)),
        min_lr=float(cfg.get("min_lr", 1e-5)),
        patience=int(cfg.get("patience", 0)),
        max_steps_per_epoch=int(cfg.get("max_steps_per_epoch", 0)),
        augment=str(cfg.get("augment") or ""),
        augment_prob=float(cfg.get("augment_prob", 0.0)),
    )

    dataset_name = str(cfg.get("dataset", "synthetic"))
    model_config: dict[str, Any] = {
        "model": model_name,
        "model_kwargs": model_kwargs,
        "dataset": dataset_name,
        "num_classes": bundle.num_classes,
        "num_flow_stats": bundle.num_flow_stats,
        "use_packet_histograms": bool(cfg.get("use_packet_histograms", False)),
        "use_cesnet_scalers": bool(cfg.get("use_cesnet_scalers", False)),
    }
    if dataset_name == "cesnet":
        model_config["train_period_name"] = str(cfg.get("train_period_name", "W-2022-44"))
        model_config["size"] = str(cfg.get("size", "XS"))
        if cfg.get("classes_from_checkpoint"):
            model_config["classes_from_checkpoint"] = str(cfg["classes_from_checkpoint"])
        # Recorded only for non-default datasets so QUIC22 checkpoints keep their exact config.
        if str(cfg.get("cesnet_dataset", "quic22")) != "quic22":
            model_config["cesnet_dataset"] = str(cfg["cesnet_dataset"])
            model_config["all_classes"] = bool(cfg.get("all_classes", False))
            model_config["train_size"] = cfg.get("train_size", "all")
            model_config["val_known_size"] = cfg.get("val_known_size", "all")
            model_config["min_train_samples_per_app"] = cfg.get("min_train_samples_per_app")

    if verbose:
        print(
            f"[run_training] dataset={dataset_name} "
            f"model={model_name} params={num_params:,} "
            f"max_packets={model_kwargs['max_packets']} "
            f"use_flow_stats={model_kwargs['use_flow_stats']} "
            f"ppi_embedding={model_kwargs['ppi_embedding']} "
            f"num_classes={bundle.num_classes} num_flow_stats={bundle.num_flow_stats}"
        )

    result = fit(
        model=model,
        train_loader=bundle.train_loader,
        val_loader=bundle.val_loader,
        train_config=train_cfg,
        model_config=model_config,
        class_names=bundle.class_names,
        checkpoint_path=checkpoint_path,
        verbose=verbose,
    )
    result["model"] = model_name
    result["params"] = num_params
    result["dataset"] = dataset_name
    result["max_packets"] = model_kwargs["max_packets"]
    result["ppi_embedding"] = model_kwargs["ppi_embedding"]
    result["use_flow_stats"] = model_kwargs["use_flow_stats"]
    result["uses_end_of_flow_statistics"] = bool(model_kwargs["use_flow_stats"])
    result["num_classes"] = bundle.num_classes
    result["num_flow_stats"] = bundle.num_flow_stats
    if dataset_name == "cesnet":
        result["train_period_name"] = str(cfg.get("train_period_name", "W-2022-44"))
        result["test_period_name"] = str(cfg.get("test_period_name", "W-2022-45"))
        result["cesnet_dataset"] = str(cfg.get("cesnet_dataset", "quic22"))
        result["train_size"] = cfg.get("train_size", "all")
        result["val_known_size"] = cfg.get("val_known_size", "all")
        result["min_train_samples_per_app"] = cfg.get("min_train_samples_per_app")

    if bundle.test_loader is not None:
        device = resolve_device(train_cfg.device)
        use_amp_cuda = bool(train_cfg.amp and device.type == "cuda")
        if checkpoint_path is not None and Path(checkpoint_path).exists():
            ckpt = torch.load(Path(checkpoint_path), map_location=device, weights_only=True)
            model.load_state_dict(ckpt["model_state_dict"])
        model = model.to(device)
        criterion = nn.CrossEntropyLoss(label_smoothing=train_cfg.label_smoothing)
        test_metrics = evaluate(
            model=model,
            loader=bundle.test_loader,
            criterion=criterion,
            device=device,
            use_amp=use_amp_cuda,
        )
        result["test"] = test_metrics
        if verbose:
            period_info = (
                f" period={result['test_period_name']}" if "test_period_name" in result else ""
            )
            print(
                f"[test]{period_info} loss={test_metrics['loss']:.4f} | "
                f"top1={test_metrics['top1']:.4f} | "
                f"top5={test_metrics['top5']:.4f} | "
                f"macro_f1={test_metrics['macro_f1']:.4f}"
            )

    inputs: dict[str, Any] = {"checkpoint": checkpoint_path}
    if dataset_name == "cesnet":
        cesnet_dataset = str(cfg.get("cesnet_dataset", "quic22"))
        inputs["data_root"] = str(cfg.get("data_root") or default_data_root(cesnet_dataset))
        inputs["classes_from_checkpoint"] = cfg.get("classes_from_checkpoint")
    result["provenance"] = collect_provenance(inputs)

    if results_json_path is not None:
        out_path = Path(results_json_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2)

    return result


__all__ = [
    "TrainConfig",
    "build_data_bundle",
    "evaluate",
    "fit",
    "load_checkpoint",
    "load_yaml_config",
    "resolve_device",
    "run_training",
    "save_checkpoint",
    "set_seed",
    "train_one_epoch",
]
