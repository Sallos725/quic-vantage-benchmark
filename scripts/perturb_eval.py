#!/usr/bin/env python3
"""Score checkpoints on CESNET test flows under simulated network conditions.

The test subsample is loaded once; every condition is applied to the same raw
PPI with a fixed random seed, so all checkpoints see identical inputs and the
comparison with the clean flows is paired. Only checkpoints that do not use
flow statistics are accepted, because those would not be perturbed.

Condition names: ``clean``, ``delay_server:<ms>``, ``delay_client:<ms>``,
``jitter:<ms>``, ``reorder:<ms>``, ``reorder_client:<ms>``, ``loss:<p>`` (also scores its matched tail
truncation as ``trunc_for_loss:<p>``), ``permute_ipt``.

Example:
    uv run python scripts/perturb_eval.py \
      --checkpoints checkpoints/cesnet_l_p2s_transformer_k30_nofs_demb_e15{,_s43,_s44}.pt \
      --test-period W-2022-45 --size XS --test-size 200000 --out results/perturb_quic22_l.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from quic_p2s.data import perturb
from quic_p2s.data.cesnet import default_data_root, load_cesnet_quic22_test_period
from quic_p2s.data.preprocess import PPI_DIR_POS, PPI_IPT_POS, PPI_SIZE_POS, unpack_batch
from quic_p2s.engine import load_checkpoint, resolve_device
from quic_p2s.metrics import compute_classification_metrics

DEFAULT_CONDITIONS = [
    "clean",
    *(f"delay_server:{d}" for d in (10, 50, 100, 300)),
    *(f"delay_client:{d}" for d in (10, 50, 100, 300)),
    *(f"jitter:{j}" for j in (1, 5, 20, 50)),
    *(f"reorder:{j}" for j in (5, 20)),
    *(f"loss:{p}" for p in (0.01, 0.02, 0.05, 0.1)),
    "permute_ipt",
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checkpoints", nargs="+", type=Path, required=True)
    parser.add_argument("--test-period", required=True)
    parser.add_argument("--size", default="XS")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--test-size", type=int, default=200_000)
    parser.add_argument("--data-seed", type=int, default=42, help="random_state of the test subsample")
    parser.add_argument("--perturb-seed", type=int, default=0)
    parser.add_argument("--conditions", nargs="+", default=DEFAULT_CONDITIONS)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--test-workers", type=int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args(argv)


def apply_condition(name: str, ppi: np.ndarray, rng: np.random.Generator) -> list[tuple[str, np.ndarray, dict]]:
    """Return ``(condition name, perturbed PPI, manipulation-check stats)`` items."""
    kind, _, arg = name.partition(":")
    if kind == "clean":
        return [(name, ppi, {})]
    if kind in ("delay_server", "delay_client"):
        out = perturb.add_turnaround_delay(ppi, float(arg), kind.split("_")[1])
        diff = out[:, PPI_IPT_POS] - ppi[:, PPI_IPT_POS]
        changed = diff != 0
        return [(name, out, {
            "gaps_changed_per_flow": round(float(changed.sum(1).mean()), 3),
            "mean_increase_on_changed_gaps_ms": round(float(diff[changed].mean()), 3) if changed.any() else 0.0,
        })]
    if kind == "jitter":
        out = perturb.jitter_keep_order(ppi, float(arg), rng)
        same_order = np.all(out[:, 1:] == ppi[:, 1:], axis=(1, 2))
        valid = perturb.valid_mask(ppi)
        return [(name, out, {
            "order_preserved_share": round(float(same_order.mean()), 4),
            "mean_abs_ipt_change_ms": round(float(np.abs(out[:, PPI_IPT_POS] - ppi[:, PPI_IPT_POS])[valid].mean()), 3),
        })]
    if kind == "reorder":
        out = perturb.jitter_reorder(ppi, float(arg), rng)
        moved = np.any(out[:, 1:] != ppi[:, 1:], axis=(1, 2))
        return [(name, out, {"order_changed_share": round(float(moved.mean()), 4)})]
    if kind == "reorder_client":
        out = perturb.jitter_reorder(ppi, float(arg), rng, only_dir=1)
        moved = np.any(out[:, 1:] != ppi[:, 1:], axis=(1, 2))
        server_same = [
            np.array_equal(o[2][o[1] < 0], p[2][p[1] < 0]) for o, p in zip(out, ppi)
        ]
        return [(name, out, {
            "order_changed_share": round(float(moved.mean()), 4),
            "server_sequence_unchanged_share": round(float(np.mean(server_same)), 4),
        })]
    if kind == "loss":
        out, removed = perturb.drop_packets(ppi, float(arg), rng)
        trunc = perturb.truncate_tail(ppi, removed)
        stats = {
            "mean_removed_per_flow": round(float(removed.mean()), 4),
            "flows_with_removal_share": round(float((removed > 0).mean()), 4),
        }
        return [(name, out, stats), (f"trunc_for_loss:{arg}", trunc, stats)]
    if kind == "permute_ipt":
        return [(name, perturb.permute_ipt(ppi, rng), {})]
    raise ValueError(f"Unknown condition {name!r}")


@torch.no_grad()
def predict(model: torch.nn.Module, ppi: np.ndarray, fs: np.ndarray, dev: torch.device, bs: int) -> torch.Tensor:
    logits = []
    for i in range(0, len(ppi), bs):
        x = torch.from_numpy(ppi[i : i + bs]).to(dev)
        f = torch.from_numpy(fs[i : i + bs]).to(dev)
        logits.append(model(x, f).float().cpu())
    return torch.cat(logits)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    dev = resolve_device(args.device)
    models, class_names, cfg = [], None, None
    for path in args.checkpoints:
        model, ckpt = load_checkpoint(path, map_location="cpu")
        if getattr(model, "use_flow_stats", True):
            raise ValueError(f"{path} uses flow statistics, which this script does not perturb")
        models.append(model.to(dev).eval())
        names = list(ckpt["class_names"])
        if class_names is not None and names != class_names:
            raise ValueError(f"{path} has a different class list")
        class_names, cfg = names, ckpt.get("config", {})
    assert class_names is not None and cfg is not None
    cesnet_dataset = cfg.get("cesnet_dataset") or "quic22"

    t0 = time.perf_counter()
    loader, _, _ = load_cesnet_quic22_test_period(
        data_root=args.data_root or default_data_root(cesnet_dataset),
        test_period_name=args.test_period,
        size=args.size,
        test_workers=args.test_workers,
        test_known_size=args.test_size,
        class_names=class_names,
        random_state=args.data_seed,
        silent=True,
        cesnet_dataset=cesnet_dataset,
    )
    ppis, fss, ys = [], [], []
    for batch in loader:
        ppi, fs, y = unpack_batch(batch)
        ppis.append(ppi.numpy())
        fss.append(fs.numpy())
        ys.append(y.numpy())
    ppi, fs, target = np.concatenate(ppis), np.concatenate(fss), torch.from_numpy(np.concatenate(ys))
    valid = perturb.valid_mask(ppi)
    data_facts = {
        "flows": int(len(ppi)),
        "load_time_s": round(time.perf_counter() - t0, 1),
        "first_ipt_zero_share": round(float((ppi[:, PPI_IPT_POS, 0] == 0).mean()), 4),
        "ipt_integer_share": round(float((ppi[:, PPI_IPT_POS] == np.round(ppi[:, PPI_IPT_POS]))[valid].mean()), 4),
        "dir_values": sorted(np.unique(ppi[:, PPI_DIR_POS]).tolist()),
        "padded_flow_share": round(float((~valid[:, -1]).mean()), 4),
        "mean_packets": round(float(valid.sum(1).mean()), 2),
        "max_size": float(ppi[:, PPI_SIZE_POS].max()),
    }
    print(json.dumps(data_facts), flush=True)

    rng = np.random.default_rng(args.perturb_seed)
    results = []
    for cond in args.conditions:
        for name, x, stats in apply_condition(cond, ppi, rng):
            changed = np.any(x != ppi, axis=(1, 2))
            row = {"condition": name, "flows_changed_share": round(float(changed.mean()), 4), "check": stats,
                   "per_checkpoint": []}
            for path, model in zip(args.checkpoints, models):
                m = compute_classification_metrics(predict(model, x, fs, dev, args.batch_size), target)
                row["per_checkpoint"].append({"checkpoint": path.name, "top1": round(100 * m["top1"], 3),
                                              "macro_f1": round(100 * m["macro_f1"], 3)})
            results.append(row)
            print(json.dumps({"condition": name, "changed": row["flows_changed_share"],
                              "top1": [c["top1"] for c in row["per_checkpoint"]], **stats}), flush=True)

    out = {"test_period": args.test_period, "test_size": args.size, "cesnet_dataset": cesnet_dataset,
           "data_seed": args.data_seed, "perturb_seed": args.perturb_seed, "data": data_facts,
           "conditions": results}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
