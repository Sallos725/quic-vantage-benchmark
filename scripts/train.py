#!/usr/bin/env python3
"""Train and evaluate QUIC Packet-to-Source models (synthetic or CESNET-QUIC22)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch

from quic_p2s.engine import load_checkpoint
from quic_p2s.models import MODEL_REGISTRY
from quic_p2s.train import load_yaml_config, run_training

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


def _parse_int_or_all(value: str) -> int | str:
    stripped = value.strip()
    if stripped.lower() == "all":
        return "all"
    try:
        parsed = int(stripped)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"Expected positive integer or 'all', got {value!r}"
        ) from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError(f"Expected positive integer or 'all', got {value!r}")
    return parsed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Packet2SourceTransformer or BaselineCNN1D on QUIC traffic."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to YAML config file (CLI flags override config values).",
    )
    parser.add_argument(
        "--dataset",
        choices=("synthetic", "cesnet"),
        default=None,
        help="Dataset backend to train on.",
    )
    parser.add_argument(
        "--cesnet-dataset",
        choices=("quic22", "quicext25"),
        default=None,
        help="Which CESNET dataset to use with --dataset cesnet (default: quic22). "
        "Pass a matching --data-root (e.g. data/cesnet-quicext25).",
    )
    parser.add_argument(
        "--size",
        type=str,
        default=None,
        help="CESNET-QUIC22 dataset size subset (XS, S, M, L, ORIG).",
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default=None,
        help="Root directory for CESNET-QUIC22 data.",
    )
    parser.add_argument(
        "--train-period",
        type=str,
        default=None,
        help="CESNET-QUIC22 training period name (e.g. W-2022-44).",
    )
    parser.add_argument(
        "--test-period",
        type=str,
        default=None,
        help="CESNET-QUIC22 test period name (e.g. W-2022-45, W45-47).",
    )
    parser.add_argument(
        "--val-period",
        type=str,
        default=None,
        help="Optional CESNET-QUIC22 validation period name (empty = split from train).",
    )
    parser.add_argument(
        "--classes-from-checkpoint",
        type=str,
        default=None,
        help="Fix the CESNET class set to the class_names stored in this checkpoint "
        "(for comparing runs across subset sizes).",
    )
    parser.add_argument(
        "--all-classes",
        action="store_true",
        default=False,
        help="Fix the class set to every labelled application of the dataset, bypassing "
        "the per-class minimum-sample filter (for comparing runs across training periods).",
    )
    parser.add_argument(
        "--use-packet-histograms",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Include CESNET-QUIC22 packet histogram features (F=43 vs F=11).",
    )
    parser.add_argument(
        "--use-cesnet-scalers",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Attach cesnet_models scalers to CESNET DatasetConfig.",
    )
    parser.add_argument(
        "--train-size",
        type=_parse_int_or_all,
        default=None,
        help="CESNET training split size (integer or 'all').",
    )
    parser.add_argument(
        "--val-size",
        type=_parse_int_or_all,
        default=None,
        help="CESNET validation split size mapped to val_known_size (integer or 'all').",
    )
    parser.add_argument(
        "--min-train-samples-per-app",
        type=int,
        default=None,
        help="Classes with fewer training flows than this lose their training and validation "
        "flows in cesnet-datazoo (its default: 100). Pass 1 to keep every class trainable.",
    )
    parser.add_argument(
        "--test-size",
        type=_parse_int_or_all,
        default=None,
        help="CESNET test split size mapped to test_known_size (integer or 'all').",
    )
    parser.add_argument(
        "--model",
        choices=tuple(sorted(MODEL_REGISTRY.keys())),
        default=None,
        help="Model architecture.",
    )
    parser.add_argument(
        "--pretrained",
        action="store_true",
        default=False,
        help="Initialize from official pretrained weights (supported by tcnet_30pkt).",
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default=None,
        help="Cache directory for pretrained cesnet-models weights.",
    )
    parser.add_argument(
        "--max-packets",
        type=int,
        choices=(5, 10, 30),
        default=None,
        help="Number of leading packets per flow to inspect.",
    )
    parser.add_argument(
        "--no-flow-stats",
        action="store_true",
        default=False,
        help="Disable flow-level summary statistics fusion (PPI-only mode).",
    )
    parser.add_argument(
        "--ppi-embedding",
        choices=("scalar", "discrete", "hybrid_mtu", "gated_discrete"),
        default=None,
        help="Per-packet input representation: scalar, discrete, hybrid_mtu, or gated_discrete.",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Training batch size.")
    parser.add_argument("--lr", type=float, default=None, help="Peak learning rate.")
    parser.add_argument("--weight-decay", type=float, default=None, help="AdamW weight decay.")
    parser.add_argument(
        "--label-smoothing",
        type=float,
        default=None,
        help="CrossEntropyLoss label smoothing.",
    )
    parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable CUDA fp16 automatic mixed precision.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Compute device ('auto', 'cuda', 'cpu').",
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed.")
    parser.add_argument(
        "--augment", type=str, default=None,
        help="Training-time PPI augmentation, e.g. 'reorder:10' (see quic_p2s.data.perturb.make_augmenter).",
    )
    parser.add_argument(
        "--augment-prob", type=float, default=None, help="Share of training flows augmented per batch.",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=None,
        help="Early stopping patience on val macro-F1 (0 = disabled).",
    )
    parser.add_argument(
        "--max-steps-per-epoch",
        type=int,
        default=None,
        help="Cap training steps per epoch (0 = full epoch).",
    )
    parser.add_argument(
        "--synthetic-train-samples",
        type=int,
        default=None,
        help="Number of training flows when --dataset synthetic.",
    )
    parser.add_argument(
        "--synthetic-val-samples",
        type=int,
        default=None,
        help="Number of validation flows when --dataset synthetic.",
    )
    parser.add_argument(
        "--synthetic-test-samples",
        type=int,
        default=None,
        help="Number of test flows when --dataset synthetic.",
    )
    parser.add_argument(
        "--num-classes",
        type=int,
        default=None,
        help="Number of classes when --dataset synthetic.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output checkpoint path (default: checkpoints/<run_name>.pt).",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("runs"),
        help="Directory for the per-run results JSON (default: runs/, which is gitignored).",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Run name used for <results-dir>/<run_name>.json (auto-derived if omitted).",
    )
    return parser.parse_args(argv)


def merge_config(args: argparse.Namespace) -> dict[str, Any]:
    cfg: dict[str, Any] = {}
    if args.config is not None and args.config.exists():
        cfg = load_yaml_config(args.config)

    overrides = {
        "dataset": args.dataset,
        "cesnet_dataset": args.cesnet_dataset,
        "size": args.size,
        "data_root": args.data_root,
        "train_period_name": args.train_period,
        "test_period_name": args.test_period,
        "val_period_name": args.val_period,
        "classes_from_checkpoint": args.classes_from_checkpoint,
        "use_packet_histograms": args.use_packet_histograms,
        "use_cesnet_scalers": args.use_cesnet_scalers,
        "train_size": args.train_size,
        "val_known_size": args.val_size,
        "min_train_samples_per_app": args.min_train_samples_per_app,
        "test_known_size": args.test_size,
        "model": args.model,
        "model_dir": args.model_dir,
        "max_packets": args.max_packets,
        "ppi_embedding": args.ppi_embedding,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "label_smoothing": args.label_smoothing,
        "amp": args.amp,
        "device": args.device,
        "seed": args.seed,
        "augment": args.augment,
        "augment_prob": args.augment_prob,
        "patience": args.patience,
        "max_steps_per_epoch": args.max_steps_per_epoch,
        "synthetic_train_samples": args.synthetic_train_samples,
        "synthetic_val_samples": args.synthetic_val_samples,
        "synthetic_test_samples": args.synthetic_test_samples,
        "num_classes": args.num_classes,
    }
    for key, val in overrides.items():
        if val is not None:
            cfg[key] = val

    if args.no_flow_stats:
        cfg["use_flow_stats"] = False
    if args.all_classes:
        cfg["all_classes"] = True
    if args.pretrained:
        cfg["pretrained"] = True

    return cfg


def main() -> None:
    args = parse_args()
    cfg = merge_config(args)

    model_name = cfg.get("model", "p2s_transformer")
    dataset_name = cfg.get("dataset", "synthetic")
    max_packets = cfg.get("max_packets", 30)
    fs_tag = "fs" if cfg.get("use_flow_stats", True) else "nofs"
    if fs_tag == "fs":
        print("[train] use_flow_stats=True: the model also reads flow statistics aggregated over the "
              "whole flow (end-of-flow information). Pass --no-flow-stats for packet-only classification.")
    emb_tag = "_demb" if cfg.get("ppi_embedding", "scalar") == "discrete" else ""
    run_name = args.run_name or f"{dataset_name}_{model_name}_k{max_packets}_{fs_tag}{emb_tag}"

    ckpt_path = args.out if args.out is not None else Path("checkpoints") / f"{run_name}.pt"
    results_path = args.results_dir / f"{run_name}.json"

    result = run_training(
        cfg=cfg,
        checkpoint_path=ckpt_path,
        results_json_path=results_path,
        verbose=True,
    )

    # Verify saved checkpoint reloads cleanly
    reloaded_model, reloaded_ckpt = load_checkpoint(ckpt_path, map_location="cpu")
    reloaded_model.eval()
    with torch.no_grad():
        dummy_ppi = torch.zeros((2, 3, max_packets), dtype=torch.float32)
        dummy_fs = (
            torch.zeros((2, result["num_flow_stats"]), dtype=torch.float32)
            if result["use_flow_stats"]
            else None
        )
        dummy_out = reloaded_model(dummy_ppi, dummy_fs)
        assert torch.isfinite(dummy_out).all(), "Reloaded checkpoint produced non-finite output"

    first = result["first"]
    final = result["final"]
    best = result["best_val"]
    print(
        f"\n[Summary] {run_name} | device={result['device']} amp={result['amp']} "
        f"params={result['params']:,}"
    )
    print(
        f"  train_loss: {first['train_loss']:.4f} -> {final['train_loss']:.4f} | "
        f"final val_top1={final['val_top1']:.4f} val_top5={final['val_top5']:.4f} "
        f"val_macro_f1={final['val_macro_f1']:.4f}"
    )
    print(
        f"  best (epoch {result['best_epoch']}): val_top1={best['top1']:.4f} "
        f"val_top5={best['top5']:.4f} val_macro_f1={best['macro_f1']:.4f}"
    )
    print(
        f"  checkpoint={ckpt_path} (reloaded epoch={reloaded_ckpt['epoch']} ok) | "
        f"results={results_path}"
    )


if __name__ == "__main__":
    main()
