"""Training, evaluation, and checkpointing engine for QUIC Packet-to-Source models."""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from quic_p2s.data.preprocess import unpack_batch
from quic_p2s.metrics import compute_classification_metrics, compute_per_class_metrics
from quic_p2s.models import build_model


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str = "auto") -> torch.device:
    """Resolve ``'auto'`` to CUDA when available, otherwise CPU."""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested, but torch.cuda.is_available() is False")
    return dev


@dataclass
class TrainConfig:
    """Hyperparameters for the training & evaluation engine."""

    epochs: int = 5
    lr: float = 1e-3
    weight_decay: float = 1e-2
    grad_clip: float = 1.0
    label_smoothing: float = 0.05
    amp: bool = True
    device: str = "auto"
    seed: int = 42
    min_lr: float = 1e-5
    patience: int = 0
    max_steps_per_epoch: int = 0
    augment: str = ""
    augment_prob: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    scaler: torch.amp.GradScaler | None = None,
    use_amp: bool = True,
    grad_clip: float = 1.0,
    max_steps: int = 0,
    augment_fn: Callable[[Tensor], Tensor] | None = None,
) -> dict[str, float]:
    """Run one training epoch with optional CUDA fp16 AMP, step cap, and VRAM telemetry."""
    model.train()
    use_amp_cuda = bool(use_amp and device.type == "cuda")

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    total_loss = 0.0
    total_samples = 0
    correct = 0
    num_steps = 0

    for batch in loader:
        if max_steps > 0 and num_steps >= max_steps:
            break

        ppi, flowstats, labels = unpack_batch(batch)
        if augment_fn is not None:
            ppi = augment_fn(ppi)
        ppi = ppi.to(device, non_blocking=True)
        flowstats = flowstats.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp_cuda):
            logits = model(ppi, flowstats)
            loss = criterion(logits, labels)

        if scaler is not None and use_amp_cuda:
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        bsz = labels.size(0)
        total_loss += float(loss.detach().item()) * bsz
        correct += int((logits.detach().argmax(dim=1) == labels).sum().item())
        total_samples += bsz
        num_steps += 1

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_train_vram_mib = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        peak_reserved_mib = torch.cuda.max_memory_reserved(device) / (1024.0 * 1024.0)
    else:
        peak_train_vram_mib = 0.0
        peak_reserved_mib = 0.0

    train_time_s = time.perf_counter() - t0
    samples_per_s = (total_samples / train_time_s) if train_time_s > 0 else 0.0
    steps_per_s = (num_steps / train_time_s) if train_time_s > 0 else 0.0

    if total_samples == 0:
        return {
            "loss": 0.0,
            "top1": 0.0,
            "n_samples": 0,
            "num_steps": 0,
            "train_time_s": train_time_s,
            "train_samples_per_s": 0.0,
            "train_steps_per_s": 0.0,
            "peak_train_vram_mib": peak_train_vram_mib,
            "peak_reserved_mib": peak_reserved_mib,
        }
    return {
        "loss": total_loss / total_samples,
        "top1": correct / total_samples,
        "n_samples": total_samples,
        "num_steps": num_steps,
        "train_time_s": train_time_s,
        "train_samples_per_s": samples_per_s,
        "train_steps_per_s": steps_per_s,
        "peak_train_vram_mib": peak_train_vram_mib,
        "peak_reserved_mib": peak_reserved_mib,
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool = True,
    include_stats: bool = False,
    include_per_class: bool = False,
) -> dict[str, Any]:
    """Evaluate model loss, Top-1, Top-5, and Macro-F1 over a DataLoader.

    With ``include_per_class=True`` the result also carries ``per_class`` with
    per-class ``precision`` / ``recall`` / ``f1`` / ``support`` lists indexed by
    class id (length = number of logits).
    """
    model.eval()
    use_amp_cuda = bool(use_amp and device.type == "cuda")

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    total_loss = 0.0
    total_samples = 0
    all_logits: list[Tensor] = []
    all_targets: list[Tensor] = []

    for batch in loader:
        ppi, flowstats, labels = unpack_batch(batch)
        ppi = ppi.to(device, non_blocking=True)
        flowstats = flowstats.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp_cuda):
            logits = model(ppi, flowstats)
            loss = criterion(logits, labels)

        bsz = labels.size(0)
        total_loss += float(loss.item()) * bsz
        total_samples += bsz
        all_logits.append(logits.float().cpu())
        all_targets.append(labels.cpu())

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    eval_time_s = time.perf_counter() - t0

    if total_samples == 0:
        metrics: dict[str, Any] = {"loss": 0.0, "top1": 0.0, "top5": 0.0, "macro_f1": 0.0,
                                   "macro_f1_all_classes": 0.0, "macro_f1_classes": 0}
    else:
        logits_cat = torch.cat(all_logits, dim=0)
        targets_cat = torch.cat(all_targets, dim=0)
        metrics = compute_classification_metrics(logits_cat, targets_cat)
        metrics["loss"] = total_loss / total_samples
        if include_per_class:
            metrics["per_class"] = compute_per_class_metrics(logits_cat, targets_cat)

    if include_stats:
        metrics["n_samples"] = int(total_samples)
        metrics["eval_time_s"] = float(eval_time_s)
        metrics["flows_per_sec"] = float(total_samples / eval_time_s) if eval_time_s > 0 else 0.0

    return metrics


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    config: dict[str, Any],
    epoch: int,
    metrics: dict[str, float] | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    class_names: list[str] | None = None,
) -> Path:
    """Save model state_dict, config, epoch, metrics, and optional class_names to ``path``."""
    ckpt_path = Path(path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "config": config,
        "epoch": int(epoch),
        "metrics": dict(metrics or {}),
    }
    if class_names is not None:
        payload["class_names"] = list(class_names)
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    torch.save(payload, ckpt_path)
    return ckpt_path


def load_checkpoint(
    path: str | Path,
    model: nn.Module | None = None,
    map_location: str | torch.device = "cpu",
) -> tuple[nn.Module, dict[str, Any]]:
    """Load a saved checkpoint into ``model`` (or rebuild it from saved config)."""
    ckpt = torch.load(Path(path), map_location=map_location, weights_only=True)
    if model is None:
        cfg = ckpt["config"]
        model_name = cfg["model"]
        model_kwargs = cfg.get("model_kwargs", cfg)
        model = build_model(model_name, **model_kwargs)
    model.load_state_dict(ckpt["model_state_dict"])
    return model, ckpt


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    train_config: TrainConfig,
    model_config: dict[str, Any] | None = None,
    class_weights: Tensor | None = None,
    class_names: list[str] | None = None,
    checkpoint_path: str | Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Full training loop with AdamW, CosineAnnealingLR, AMP, telemetry, and early stopping."""
    set_seed(train_config.seed)
    device = resolve_device(train_config.device)
    model = model.to(device)

    use_amp_cuda = bool(train_config.amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=True) if use_amp_cuda else None

    weight_tensor = class_weights.to(device) if class_weights is not None else None
    criterion = nn.CrossEntropyLoss(
        weight=weight_tensor,
        label_smoothing=train_config.label_smoothing,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_config.lr,
        weight_decay=train_config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, train_config.epochs),
        eta_min=train_config.min_lr,
    )

    history: list[dict[str, float]] = []
    best_val_macro_f1 = -1.0
    best_epoch = 0
    best_val_metrics: dict[str, float] = {}
    epochs_without_improvement = 0
    early_stopped = False

    full_config = {
        **(model_config or {}),
        "train": train_config.to_dict(),
    }

    augment_fn = None
    if train_config.augment:
        from quic_p2s.data.perturb import make_augmenter

        augment_fn = make_augmenter(
            train_config.augment, train_config.augment_prob, seed=train_config.seed + 1000
        )

    fit_t0 = time.perf_counter()
    for epoch in range(1, train_config.epochs + 1):
        t0 = time.perf_counter()
        train_metrics = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            scaler=scaler,
            use_amp=use_amp_cuda,
            grad_clip=train_config.grad_clip,
            max_steps=train_config.max_steps_per_epoch,
            augment_fn=augment_fn,
        )
        val_metrics = evaluate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            use_amp=use_amp_cuda,
        )
        scheduler.step()
        elapsed = time.perf_counter() - t0

        row: dict[str, Any] = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss": train_metrics["loss"],
            "train_top1": train_metrics["top1"],
            "val_loss": val_metrics["loss"],
            "val_top1": val_metrics["top1"],
            "val_top5": val_metrics["top5"],
            "val_macro_f1": val_metrics["macro_f1"],
            "epoch_time_s": elapsed,
            "train_time_s": train_metrics["train_time_s"],
            "train_samples": int(train_metrics["n_samples"]),
            "train_steps": int(train_metrics["num_steps"]),
            "train_samples_per_s": train_metrics["train_samples_per_s"],
            "train_steps_per_s": train_metrics["train_steps_per_s"],
            "peak_train_vram_mib": train_metrics["peak_train_vram_mib"],
            "peak_reserved_mib": train_metrics["peak_reserved_mib"],
        }
        history.append(row)

        if verbose:
            print(
                f"Epoch {epoch:02d}/{train_config.epochs:02d} | "
                f"train_loss={row['train_loss']:.4f} | "
                f"val_loss={row['val_loss']:.4f} | "
                f"val_top1={row['val_top1']:.4f} | "
                f"val_top5={row['val_top5']:.4f} | "
                f"val_macro_f1={row['val_macro_f1']:.4f} | "
                f"time={elapsed:.2f}s | "
                f"{row['train_samples_per_s']:,.0f} samp/s "
                f"({row['train_steps_per_s']:.1f} step/s) | "
                f"vram={row['peak_train_vram_mib']:.1f}MiB "
                f"(res={row['peak_reserved_mib']:.1f}MiB)"
            )

        if val_metrics["macro_f1"] > best_val_macro_f1:
            best_val_macro_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            best_val_metrics = dict(val_metrics)
            epochs_without_improvement = 0
            if checkpoint_path is not None:
                save_checkpoint(
                    path=checkpoint_path,
                    model=model,
                    config=full_config,
                    epoch=epoch,
                    metrics=val_metrics,
                    class_names=class_names,
                )
        else:
            epochs_without_improvement += 1
            if train_config.patience > 0 and epochs_without_improvement >= train_config.patience:
                early_stopped = True
                if verbose:
                    print(
                        f"Early stopping triggered at epoch {epoch} "
                        f"(no val_macro_f1 improvement for {epochs_without_improvement} epochs; "
                        f"best epoch={best_epoch}, best val_macro_f1={best_val_macro_f1:.4f})"
                    )
                break

    total_time_s = time.perf_counter() - fit_t0
    max_peak_vram = max((r["peak_train_vram_mib"] for r in history), default=0.0)
    max_peak_reserved = max((r["peak_reserved_mib"] for r in history), default=0.0)

    return {
        "device": str(device),
        "amp": use_amp_cuda,
        "best_epoch": best_epoch,
        "best_val": best_val_metrics,
        "final": history[-1] if history else {},
        "first": history[0] if history else {},
        "history": history,
        "early_stopped": early_stopped,
        "epochs_completed": len(history),
        "total_time_s": total_time_s,
        "max_peak_train_vram_mib": max_peak_vram,
        "max_peak_reserved_mib": max_peak_reserved,
        "checkpoint": str(checkpoint_path) if checkpoint_path is not None else None,
    }
