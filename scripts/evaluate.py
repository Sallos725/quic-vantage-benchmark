#!/usr/bin/env python3
"""Eval-only multi-period evaluation and drift measurement for saved checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Literal

from torch import nn
from torch.utils.data import DataLoader

from quic_p2s.data.cesnet import (
    CESNET_QUIC22_DEFAULT_TRAIN_PERIOD,
    default_data_root,
    load_cesnet_quic22_test_period,
)
from quic_p2s.data.synthetic import SyntheticQUICDataset, cesnet_compatible_collate
from quic_p2s.engine import evaluate, load_checkpoint, resolve_device
from quic_p2s.metrics import count_parameters
from quic_p2s.provenance import collect as collect_provenance


def _parse_int_or_all(value: str) -> int | Literal["all"]:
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
        description="Evaluate a trained quic-p2s checkpoint across one or more test periods."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to saved model checkpoint (.pt).",
    )
    parser.add_argument(
        "--dataset",
        choices=("cesnet", "synthetic"),
        default=None,
        help="Dataset backend (defaults to checkpoint's saved dataset, or 'cesnet').",
    )
    parser.add_argument(
        "--size",
        type=str,
        default=None,
        help="CESNET-QUIC22 subset size (default: from checkpoint or 'XS').",
    )
    parser.add_argument(
        "--cesnet-dataset",
        choices=("quic22", "quicext25"),
        default=None,
        help="Which CESNET dataset to score on (default: the checkpoint's, or quic22).",
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default=None,
        help="Root directory for the CESNET data (default: the dataset's standard directory).",
    )
    parser.add_argument(
        "--test-periods",
        nargs="+",
        default=["W-2022-45", "W-2022-46", "W-2022-47"],
        help="Chronological test period names to evaluate.",
    )
    parser.add_argument(
        "--test-size",
        type=_parse_int_or_all,
        default="all",
        help="Max test samples per period (integer or 'all').",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Evaluation batch size (default: 2048 for cesnet, 512 for synthetic).",
    )
    parser.add_argument(
        "--test-workers",
        type=int,
        default=1,
        help="Number of DataLoader workers for CESNET test evaluation.",
    )
    parser.add_argument(
        "--synthetic-test-samples",
        type=int,
        default=512,
        help="Samples per period when --dataset synthetic and --test-size all.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Compute device ('auto', 'cuda', 'cpu').",
    )
    parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable/disable CUDA fp16 autocast during evaluation.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for CESNET subsampling or synthetic period generation.",
    )
    parser.add_argument(
        "--per-class",
        action="store_true",
        default=False,
        help="Also store per-class precision/recall/F1/support for every period.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output JSON path (e.g. results/<name>_eval.json).",
    )
    return parser.parse_args(argv)


def _compute_drift(
    test_periods: list[str],
    periods_metrics: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    if len(test_periods) < 2:
        return {}

    baseline = test_periods[0]
    base_m = periods_metrics[baseline]
    drift: dict[str, Any] = {"baseline_period": baseline}

    for period in test_periods[1:]:
        cur_m = periods_metrics[period]
        drift[f"{baseline}_to_{period}"] = {
            "top1_drop": float(base_m["top1"] - cur_m["top1"]),
            "top5_drop": float(base_m["top5"] - cur_m["top5"]),
            "macro_f1_drop": float(base_m["macro_f1"] - cur_m["macro_f1"]),
        }

    # Also record consecutive step-to-step drops when evaluating 3+ periods
    for prev_p, cur_p in zip(test_periods[1:-1], test_periods[2:]):
        key = f"{prev_p}_to_{cur_p}"
        if key not in drift:
            prev_m = periods_metrics[prev_p]
            cur_m = periods_metrics[cur_p]
            drift[key] = {
                "top1_drop": float(prev_m["top1"] - cur_m["top1"]),
                "top5_drop": float(prev_m["top5"] - cur_m["top5"]),
                "macro_f1_drop": float(prev_m["macro_f1"] - cur_m["macro_f1"]),
            }

    return drift


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    dataset: str | None = None,
    size: str | None = None,
    data_root: str | None = None,
    test_periods: list[str] | None = None,
    test_size: int | Literal["all"] = "all",
    batch_size: int | None = None,
    test_workers: int = 1,
    synthetic_test_samples: int = 512,
    device: str = "auto",
    use_amp: bool = True,
    seed: int = 42,
    out_path: str | Path | None = None,
    verbose: bool = True,
    per_class: bool = False,
    cesnet_dataset: str | None = None,
) -> dict[str, Any]:
    """Load a checkpoint, evaluate it across ``test_periods``, and compute drift drops."""
    periods = list(test_periods or ["W-2022-45", "W-2022-46", "W-2022-47"])
    dev = resolve_device(device)
    use_amp_cuda = bool(use_amp and dev.type == "cuda")

    model, ckpt = load_checkpoint(checkpoint_path, map_location="cpu")
    model = model.to(dev)
    model.eval()

    ckpt_cfg: dict[str, Any] = ckpt.get("config", {})
    model_kwargs: dict[str, Any] = ckpt_cfg.get("model_kwargs", {})
    train_cfg: dict[str, Any] = ckpt_cfg.get("train", {})
    ckpt_class_names: list[str] | None = ckpt.get("class_names")

    dataset_name = dataset or ckpt_cfg.get("dataset") or "cesnet"
    subset_size = size or ckpt_cfg.get("size") or "XS"
    cesnet_dataset_name = cesnet_dataset or ckpt_cfg.get("cesnet_dataset") or "quic22"
    if data_root is None:
        data_root = default_data_root(cesnet_dataset_name)
    train_period_name = str(
        ckpt_cfg.get("train_period_name", CESNET_QUIC22_DEFAULT_TRAIN_PERIOD)
    )
    use_packet_histograms = bool(ckpt_cfg.get("use_packet_histograms", False))
    use_cesnet_scalers = bool(
        ckpt_cfg.get("use_cesnet_scalers", model_kwargs.get("ppi_prescaled", False))
    )
    num_classes = int(
        model_kwargs.get("num_classes", ckpt_cfg.get("num_classes", 102))
    )
    num_flow_stats = int(
        model_kwargs.get("num_flow_stats", ckpt_cfg.get("num_flow_stats", 11))
    )
    max_packets = int(model_kwargs.get("max_packets", 30))
    use_flow_stats = bool(model_kwargs.get("use_flow_stats", True))
    label_smoothing = float(train_cfg.get("label_smoothing", 0.05))
    ckpt_seed = int(train_cfg.get("seed", seed))

    eval_batch_size = batch_size if batch_size is not None else (
        2048 if dataset_name == "cesnet" else 512
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    periods_results: dict[str, dict[str, Any]] = {}
    per_class_results: dict[str, dict[str, list[float]]] = {}
    reference_class_names: list[str] | None = list(ckpt_class_names) if ckpt_class_names else None
    class_names_verified = False

    for idx, period in enumerate(periods):
        if dataset_name == "cesnet":
            loader, period_class_names, period_fs_dim = load_cesnet_quic22_test_period(
                data_root=data_root,
                test_period_name=period,
                size=subset_size,
                test_batch_size=eval_batch_size,
                test_workers=test_workers,
                test_known_size=test_size,
                use_packet_histograms=use_packet_histograms,
                use_cesnet_scalers=use_cesnet_scalers,
                class_names=reference_class_names,
                train_period_name=train_period_name,
                random_state=seed,
                silent=not verbose,
                cesnet_dataset=cesnet_dataset_name,
            )
            if use_flow_stats and period_fs_dim != num_flow_stats:
                raise ValueError(
                    f"Flowstats dim mismatch for period {period!r}: checkpoint expects "
                    f"{num_flow_stats}, dataset produced {period_fs_dim}."
                )
        elif dataset_name == "synthetic":
            n_samples = int(test_size) if test_size != "all" else int(synthetic_test_samples)
            ds = SyntheticQUICDataset(
                num_samples=n_samples,
                num_classes=num_classes,
                num_flow_stats=num_flow_stats,
                seed=ckpt_seed + 3000 + idx * 100,
                prototype_seed=ckpt_seed,
            )
            loader = DataLoader(
                ds,
                batch_size=eval_batch_size,
                shuffle=False,
                drop_last=False,
                num_workers=0,
                collate_fn=cesnet_compatible_collate,
            )
            period_class_names = [f"quic_app_{i:03d}" for i in range(num_classes)]
        else:
            raise ValueError(f"Unsupported dataset '{dataset_name}'. Expected 'cesnet' or 'synthetic'.")

        if reference_class_names is None:
            reference_class_names = list(period_class_names)
        elif period_class_names != reference_class_names:
            raise ValueError(
                f"Class index mapping mismatch in period {period!r}: "
                f"expected {len(reference_class_names)} classes matching checkpoint/previous period."
            )
        class_names_verified = True

        m = evaluate(
            model=model,
            loader=loader,
            criterion=criterion,
            device=dev,
            use_amp=use_amp_cuda,
            include_stats=True,
            include_per_class=per_class,
        )
        if per_class and "per_class" in m:
            per_class_results[period] = m["per_class"]
        periods_results[period] = {
            "top1": float(m["top1"]),
            "top5": float(m["top5"]),
            "macro_f1": float(m["macro_f1"]),
            "loss": float(m["loss"]),
            "n_samples": int(m["n_samples"]),
            "eval_time_s": float(m["eval_time_s"]),
            "flows_per_sec": float(m["flows_per_sec"]),
        }

    drift = _compute_drift(periods, periods_results)

    result: dict[str, Any] = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": int(ckpt.get("epoch", 0)),
        "model": str(ckpt_cfg.get("model", type(model).__name__)),
        "params": count_parameters(model),
        "dataset": dataset_name,
        "cesnet_dataset": cesnet_dataset_name if dataset_name == "cesnet" else None,
        "size": subset_size if dataset_name == "cesnet" else None,
        "train_period_name": train_period_name if dataset_name == "cesnet" else None,
        "max_packets": max_packets,
        "use_flow_stats": use_flow_stats,
        "num_classes": num_classes,
        "num_flow_stats": num_flow_stats,
        "device": str(dev),
        "amp": use_amp_cuda,
        "class_names_in_checkpoint": ckpt_class_names is not None,
        "class_names_verified": class_names_verified,
        "periods": periods_results,
        "drift": drift,
    }
    if per_class:
        result["class_names"] = reference_class_names
        result["per_class"] = per_class_results

    if verbose:
        print(
            f"[evaluate] checkpoint={checkpoint_path} (epoch {result['checkpoint_epoch']}) | "
            f"model={result['model']} k={max_packets} fs={use_flow_stats} | "
            f"dataset={dataset_name} device={dev} amp={use_amp_cuda}\n"
        )
        print("| Period | Top-1 | Top-5 | Macro-F1 | Loss | Samples | Time (s) | Flows/s |")
        print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for period, m in periods_results.items():
            print(
                f"| {period} | {m['top1']:.4f} | {m['top5']:.4f} | {m['macro_f1']:.4f} | "
                f"{m['loss']:.4f} | {m['n_samples']:,} | {m['eval_time_s']:.3f} | "
                f"{m['flows_per_sec']:,.0f} |"
            )
        if drift:
            print("\nDrift drops (baseline - target; positive = drop):")
            for k, v in drift.items():
                if isinstance(v, dict):
                    print(
                        f"  {k}: top1_drop={v['top1_drop']:+.4f}, "
                        f"top5_drop={v['top5_drop']:+.4f}, "
                        f"macro_f1_drop={v['macro_f1_drop']:+.4f}"
                    )

    if out_path is not None:
        result["provenance"] = collect_provenance({"checkpoint": checkpoint_path})
        out_file = Path(out_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        with out_file.open("w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2)
        if verbose:
            print(f"\nSaved evaluation JSON to {out_file}")

    return result


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    evaluate_checkpoint(
        checkpoint_path=args.checkpoint,
        dataset=args.dataset,
        size=args.size,
        data_root=args.data_root,
        test_periods=args.test_periods,
        test_size=args.test_size,
        batch_size=args.batch_size,
        test_workers=args.test_workers,
        synthetic_test_samples=args.synthetic_test_samples,
        device=args.device,
        use_amp=args.amp,
        seed=args.seed,
        out_path=args.out,
        verbose=True,
        per_class=args.per_class,
        cesnet_dataset=args.cesnet_dataset,
    )


if __name__ == "__main__":
    main()
