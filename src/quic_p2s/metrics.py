"""Classification metrics and CUDA inference throughput / VRAM benchmarking."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
from sklearn.metrics import f1_score, precision_recall_fscore_support
from torch import Tensor, nn

from quic_p2s.data.preprocess import PPI_DIR_POS, PPI_IPT_POS, PPI_NUM_CHANNELS, PPI_SIZE_POS


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    """Count model parameters (trainable only by default)."""
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def compute_classification_metrics(
    logits: Tensor | np.ndarray,
    targets: Tensor | np.ndarray,
) -> dict[str, float]:
    """Compute Top-1 accuracy, Top-5 accuracy, and Macro-F1.

    Parameters
    ----------
    logits:
        Array or tensor of shape ``(N, C)`` containing unnormalized class scores.
    targets:
        Array or tensor of shape ``(N,)`` containing integer class labels.

    Returns
    -------
    dict with ``top1``, ``top5``, ``macro_f1``, ``macro_f1_all_classes`` (all in
    ``[0.0, 1.0]``) and ``macro_f1_classes``.

    Two Macro-F1 conventions are returned, so a comparison can say which it uses:

    * ``macro_f1``: averaged over the classes that occur in ``targets`` or in the
      predictions (scikit-learn's default). ``macro_f1_classes`` is how many that is.
      This is the value every earlier result in this repository reports.
    * ``macro_f1_all_classes``: averaged over all ``C`` logit columns; a class that is
      neither a target nor predicted counts as F1 0. Use this one when periods with
      different class coverage are compared against a fixed class list.

    The two are equal whenever every class occurs in ``targets``.
    """
    if isinstance(logits, Tensor):
        logits_t = logits.detach().cpu()
    else:
        logits_t = torch.as_tensor(logits)

    if isinstance(targets, Tensor):
        targets_t = targets.detach().cpu().long()
    else:
        targets_t = torch.as_tensor(targets, dtype=torch.long)

    if logits_t.ndim != 2:
        raise ValueError(f"Expected 2D logits [N, C], got shape {tuple(logits_t.shape)}")
    if targets_t.ndim != 1 or targets_t.shape[0] != logits_t.shape[0]:
        raise ValueError(
            f"Targets shape {tuple(targets_t.shape)} does not match logits {tuple(logits_t.shape)}"
        )
    if targets_t.shape[0] == 0:
        return {"top1": 0.0, "top5": 0.0, "macro_f1": 0.0, "macro_f1_all_classes": 0.0, "macro_f1_classes": 0}

    num_classes = logits_t.shape[1]
    k = min(5, num_classes)
    topk_indices = torch.topk(logits_t, k=k, dim=1).indices  # [N, k]

    preds = topk_indices[:, 0]
    top1 = float((preds == targets_t).float().mean().item())
    top5 = float((topk_indices == targets_t.unsqueeze(1)).any(dim=1).float().mean().item())

    y_true, y_pred = targets_t.numpy(), preds.numpy()
    present = np.union1d(y_true, y_pred)
    macro_f1 = float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0))
    macro_f1_all = float(
        f1_score(y_true, y_pred, labels=list(range(num_classes)), average="macro", zero_division=0)
    )
    return {
        "top1": top1,
        "top5": top5,
        "macro_f1": macro_f1,
        "macro_f1_all_classes": macro_f1_all,
        "macro_f1_classes": int(present.size),
    }


def compute_per_class_metrics(
    logits: Tensor | np.ndarray,
    targets: Tensor | np.ndarray,
) -> dict[str, list[float]]:
    """Compute per-class precision / recall / F1 / support for all ``C`` logit columns.

    Returns lists of length ``C`` indexed by class id. Classes absent from both
    targets and predictions get zeros (``zero_division=0``).
    """
    logits_t = logits.detach().cpu() if isinstance(logits, Tensor) else torch.as_tensor(logits)
    if isinstance(targets, Tensor):
        targets_t = targets.detach().cpu().long()
    else:
        targets_t = torch.as_tensor(targets, dtype=torch.long)
    if logits_t.ndim != 2:
        raise ValueError(f"Expected 2D logits [N, C], got shape {tuple(logits_t.shape)}")

    num_classes = logits_t.shape[1]
    preds = logits_t.argmax(dim=1)
    precision, recall, f1, support = precision_recall_fscore_support(
        targets_t.numpy(),
        preds.numpy(),
        labels=list(range(num_classes)),
        average=None,
        zero_division=0,
    )
    return {
        "precision": [float(v) for v in precision],
        "recall": [float(v) for v in recall],
        "f1": [float(v) for v in f1],
        "support": [int(v) for v in support],
    }


def benchmark_throughput(
    model: nn.Module,
    batch_size: int = 1024,
    max_packets: int = 30,
    num_flow_stats: int = 11,
    num_warmup: int = 15,
    num_iters: int = 50,
    device: str | torch.device = "cuda",
    use_amp: bool = True,
) -> dict[str, Any]:
    """Measure model inference throughput (flows/s, ms/batch) and peak VRAM.

    Uses CUDA warmup, ``torch.cuda.synchronize()``, and
    ``torch.cuda.max_memory_allocated()`` when running on a CUDA device.
    """
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested for benchmark_throughput, but CUDA is unavailable")

    model = model.to(dev)
    model.eval()

    # Realistic non-empty PPI inputs [B, 3, max_packets]
    gen = torch.Generator(device="cpu").manual_seed(0)
    ppi = torch.zeros((batch_size, PPI_NUM_CHANNELS, max_packets), dtype=torch.float32)
    ppi[:, PPI_IPT_POS, :] = torch.rand((batch_size, max_packets), generator=gen) * 500.0
    ppi[:, PPI_DIR_POS, :] = torch.where(
        torch.rand((batch_size, max_packets), generator=gen) > 0.5, 1.0, -1.0
    )
    ppi[:, PPI_SIZE_POS, :] = torch.rand((batch_size, max_packets), generator=gen) * 1400.0 + 60.0
    ppi = ppi.to(dev)

    flowstats: Tensor | None = None
    if getattr(model, "use_flow_stats", True):
        flowstats = (torch.rand((batch_size, num_flow_stats), generator=gen) * 1000.0).to(dev)

    use_amp_cuda = bool(use_amp and dev.type == "cuda")

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)

    with torch.inference_mode():
        for _ in range(num_warmup):
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp_cuda):
                _ = model(ppi, flowstats)

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
            torch.cuda.reset_peak_memory_stats(dev)

        t0 = time.perf_counter()
        for _ in range(num_iters):
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp_cuda):
                _ = model(ppi, flowstats)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        elapsed = time.perf_counter() - t0

    peak_vram_bytes = int(torch.cuda.max_memory_allocated(dev)) if dev.type == "cuda" else 0
    ms_per_batch = (elapsed / num_iters) * 1000.0
    flows_per_sec = (batch_size * num_iters) / elapsed

    return {
        "params": count_parameters(model),
        "batch_size": batch_size,
        "max_packets": max_packets,
        "use_amp": use_amp_cuda,
        "device": str(dev),
        "ms_per_batch": ms_per_batch,
        "flows_per_sec": flows_per_sec,
        "peak_vram_bytes": peak_vram_bytes,
        "peak_vram_mib": peak_vram_bytes / (1024.0 * 1024.0),
    }
