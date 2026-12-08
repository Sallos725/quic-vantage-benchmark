#!/usr/bin/env python3
"""Score CESNET-trained checkpoints on PPI arrays converted from local captures.

Inputs:
    - ``--ppi``: the ``.npz`` written by ``scripts/pcap_to_ppi.py``
    - labels, one of:
        * ``--manifest``: a sample manifest whose ``samples[].verified_flows`` name
          the application of some connections. A flow is identified by its
          ``reference_flow_id``, which ends in
          ``-<client port>-<server ip>-<server port>``. Applications are mapped
          to classes with ``APP_TO_CLASS``
        * ``--labels``: the CSV written by ``scripts/netlog_labels.py``, one row
          per connection with its host and CESNET class
    - ``--checkpoints``: one or more checkpoints from this repository

A flow is scored only when its label has a counterpart among the checkpoint's
classes. The other labelled flows, and the unlabelled ones, are reported with
their predictions but not scored.

``--reference-dir`` optionally compares the converted arrays with reference
arrays (``<sample id>.npz`` with a ``ppi`` array in the same row order).

The output JSON contains no IP addresses, ports or host names; only capture
names, row indices, packet counts, labels and predictions.

Example:
    uv run python scripts/score_pcap_samples.py \
      --ppi data/samples_ppi.npz --manifest data/Samples/sample_manifest.json \
      --reference-dir data/samples_reference \
      --checkpoints checkpoints/cesnet_l_p2s_transformer_k30_nofs_demb_e15.pt \
                    checkpoints/cesnet_l_p2s_transformer_k30_nofs_demb_e15_s43.pt \
                    checkpoints/cesnet_l_p2s_transformer_k30_nofs_demb_e15_s44.pt \
      --out results/pcap_samples_eval.json
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch

from quic_p2s.engine import load_checkpoint

# Manifest application -> CESNET-QUIC22 class. ``None`` means the checkpoint has
# no class for that application. Google Maps has no class of its own; the
# Google classes that exist (google-www, google-gstatic, ...) are other services.
APP_TO_CLASS: dict[str, str | None] = {
    "YouTube": "youtube",
    "Google Maps": None,
    "GitHub": None,
    "Twitch": None,
    "Shopify Blog": None,
    "Cloudflare Docs": None,
}

TOP_K = 3


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--ppi", type=Path, required=True, help=".npz from pcap_to_ppi.py")
    labels = parser.add_mutually_exclusive_group(required=True)
    labels.add_argument("--manifest", type=Path, help="Sample manifest JSON.")
    labels.add_argument("--labels", type=Path, help="CSV from netlog_labels.py.")
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--reference-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True, help="Output JSON path.")
    return parser.parse_args(argv)


def parse_reference_flow_id(flow_id: str) -> tuple[int, str, int]:
    """Return ``(client port, server ip, server port)`` from a ``reference_flow_id``."""
    head, client_port, server_ip, server_port = flow_id.rsplit("-", 3)
    if not head:
        raise ValueError(f"Unexpected reference_flow_id: {flow_id!r}")
    return int(client_port), server_ip, int(server_port)


def _split_endpoint(endpoint: str) -> tuple[str, int]:
    host, port = endpoint.rsplit(":", 1)
    return host.strip("[]"), int(port)


def capture_id(sample: dict[str, Any]) -> str:
    return Path(sample["path"]).name


def _rows_for(
    rows: np.ndarray, client: np.ndarray, server: np.ndarray, client_port: int, server_ip: str, server_port: int
) -> list[int]:
    return [
        int(i)
        for i in rows
        if _split_endpoint(str(client[i]))[1] == client_port
        and _split_endpoint(str(server[i])) == (server_ip, server_port)
    ]


def match_labeled_flows(
    manifest: dict[str, Any],
    capture: np.ndarray,
    client: np.ndarray,
    server: np.ndarray,
) -> dict[int, dict[str, str]]:
    """Map row index -> ``{"sample", "application", "network_condition"}``.

    Every verified flow must match exactly one converted row of its capture.
    """
    labels: dict[int, dict[str, str]] = {}
    for sample in manifest["samples"]:
        rows = np.flatnonzero(capture == capture_id(sample))
        for flow in sample["verified_flows"]:
            hits = _rows_for(rows, client, server, *parse_reference_flow_id(flow["reference_flow_id"]))
            if len(hits) != 1:
                raise ValueError(
                    f"{sample['id']}: verified flow {flow['reference_flow_id']!r} "
                    f"matched {len(hits)} converted rows"
                )
            if hits[0] in labels:
                raise ValueError(f"{sample['id']}: row {hits[0]} is labelled twice")
            labels[hits[0]] = {
                "sample": sample["id"],
                "application": flow["application"],
                "network_condition": sample["network_condition"],
            }
    return labels


def match_csv_labels(
    path: Path, capture: np.ndarray, client: np.ndarray, server: np.ndarray
) -> tuple[dict[int, dict[str, str]], int]:
    """Map row index -> ``{"application": class or "", "netlog"}`` from a labels CSV.

    Returns the labels and the number of CSV rows with no converted flow (for
    example connections shorter than ``--min-packets``). A CSV row that matches
    more than one converted flow is an error.
    """
    labels: dict[int, dict[str, str]] = {}
    unmatched = 0
    all_rows = np.arange(len(capture))
    with path.open(newline="", encoding="utf-8") as f:
        for rec in csv.DictReader(f):
            hits = _rows_for(all_rows, client, server, int(rec["client_port"]), rec["server_ip"], int(rec["server_port"]))
            if not hits:
                unmatched += 1
                continue
            if len(hits) > 1:
                raise ValueError(f"Label row {rec} matched {len(hits)} converted rows")
            if hits[0] in labels and labels[hits[0]]["application"] != rec["class"]:
                raise ValueError(f"Row {hits[0]} has conflicting labels")
            labels[hits[0]] = {"application": rec["class"], "netlog": rec["netlog"]}
    return labels, unmatched


def compare_with_reference(
    manifest: dict[str, Any], capture: np.ndarray, ppi: np.ndarray, reference_dir: Path
) -> list[dict[str, Any]]:
    out = []
    for sample in manifest["samples"]:
        rows = np.flatnonzero(capture == capture_id(sample))
        ref_path = reference_dir / f"{sample['id']}.npz"
        entry: dict[str, Any] = {"sample": sample["id"], "converted_rows": int(len(rows))}
        if ref_path.exists():
            ref = np.load(ref_path, allow_pickle=False)["ppi"]
            entry["reference_rows"] = int(len(ref))
            entry["identical"] = bool(ref.shape == ppi[rows].shape and np.array_equal(ref, ppi[rows]))
        else:
            entry["reference_rows"] = None
            entry["identical"] = None
        out.append(entry)
    return out


def predict(checkpoint: Path, ppi: np.ndarray) -> tuple[np.ndarray, list[str]]:
    model, ckpt = load_checkpoint(checkpoint, map_location="cpu")
    model.eval()
    with torch.inference_mode():
        probs = torch.softmax(model(torch.from_numpy(ppi).float()), dim=-1).numpy()
    return probs, list(ckpt["class_names"])


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    data = np.load(args.ppi, allow_pickle=False)
    ppi, capture = data["ppi"], data["capture"]

    class_names: list[str] | None = None
    all_probs = []
    for ckpt_path in args.checkpoints:
        probs, names = predict(ckpt_path, ppi)
        if class_names is not None and names != class_names:
            raise ValueError(f"{ckpt_path} has a different class list")
        class_names = names
        all_probs.append(probs)
    assert class_names is not None
    probs = np.stack(all_probs)  # (checkpoints, flows, classes)
    top1 = probs.argmax(-1)

    manifest: dict[str, Any] | None = None
    conditions: dict[str, str] = {}
    unmatched_label_rows: int | None = None
    if args.manifest is not None:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        labels = match_labeled_flows(manifest, capture, data["client"], data["server"])
        conditions = {capture_id(s): s["network_condition"] for s in manifest["samples"]}
        unknown_apps = sorted({lab["application"] for lab in labels.values()} - APP_TO_CLASS.keys())
        if unknown_apps:
            raise ValueError(f"Add these applications to APP_TO_CLASS: {unknown_apps}")
        for cls in APP_TO_CLASS.values():
            if cls is not None and cls not in class_names:
                raise ValueError(f"Class {cls!r} is not in the checkpoint")
        targets = {i: APP_TO_CLASS[lab["application"]] for i, lab in labels.items()}
    else:
        labels, unmatched_label_rows = match_csv_labels(args.labels, capture, data["client"], data["server"])
        targets = {i: (lab["application"] if lab["application"] in class_names else None) for i, lab in labels.items()}

    flows = []
    for i in range(len(ppi)):
        label = labels.get(i)
        preds = []
        for c in range(len(args.checkpoints)):
            order = np.argsort(-probs[c, i])[:TOP_K]
            preds.append([{"class": class_names[j], "prob": round(float(probs[c, i, j]), 4)} for j in order])
        flows.append(
            {
                "capture": str(capture[i]),
                "row": int(data["row"][i]),
                "network_condition": conditions.get(str(capture[i])),
                "packet_count": int(data["packet_count"][i]),
                "application": (label["application"] or None) if label else None,
                "target_class": targets.get(i),
                "seeds_agree_top1": bool((top1[:, i] == top1[0, i]).all()),
                "top_predictions": preds,
            }
        )

    scored = [i for i in range(len(ppi)) if flows[i]["target_class"] is not None]
    target_ids = {i: class_names.index(flows[i]["target_class"]) for i in scored}
    unscored_labelled = [i for i in labels if i not in target_ids]
    per_class: dict[str, dict[str, Any]] = {}
    for cls, n in sorted(Counter(flows[i]["target_class"] for i in scored).items()):
        rows = [i for i in scored if flows[i]["target_class"] == cls]
        per_class[cls] = {
            "flows": n,
            "top1_correct_per_checkpoint": [
                int(sum(top1[c, i] == target_ids[i] for i in rows)) for c in range(len(args.checkpoints))
            ],
        }
    summary = {
        "flows": len(ppi),
        "labelled_flows": len(labels),
        "scored_flows": len(scored),
        "labelled_without_class": len(unscored_labelled),
        "top1_correct_per_checkpoint": [
            int(sum(top1[c, i] == target_ids[i] for i in scored)) for c in range(len(args.checkpoints))
        ],
        "flows_where_all_checkpoints_agree_top1": int((top1 == top1[0]).all(0).sum()),
        "mean_max_prob": {
            "scored": round(float(probs[:, scored].max(-1).mean()), 4) if scored else None,
            "labelled_without_class": round(float(probs[:, unscored_labelled].max(-1).mean()), 4)
            if unscored_labelled
            else None,
            "all": round(float(probs.max(-1).mean()), 4),
        },
        "per_class": per_class,
    }
    if unmatched_label_rows is not None:
        summary["label_rows_without_converted_flow"] = unmatched_label_rows

    result: dict[str, Any] = {
        "ppi": str(args.ppi),
        "labels": str(args.manifest or args.labels),
        "checkpoints": [p.name for p in args.checkpoints],
        "summary": summary,
        "flows": flows,
    }
    if manifest is not None:
        result["manifest_selection_note"] = manifest.get("selection_note")
        result["app_to_class"] = APP_TO_CLASS
        if args.reference_dir is not None:
            result["converter_check"] = compare_with_reference(manifest, capture, ppi, args.reference_dir)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if "converter_check" in result:
        print("converter_check identical:", [e["identical"] for e in result["converter_check"]])
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
