#!/usr/bin/env python3
"""Convert packet captures into one PPI array file, one row per QUIC connection.

Each input is a pcap/pcapng file or a directory of them. Eligibility rules and
the meaning of the three channels are documented in ``quic_p2s.data.pcap``.

Writes two files:
    - ``--out`` (``.npz``): ``ppi`` float32 ``(N, 3, 30)`` in ``[IPT, DIR, SIZE]``
      order, raw and unscaled, plus per-row ``capture`` (file name, or path relative to the input
      directory), ``row``
      (index within that capture), ``client``, ``server``, ``packet_count`` and
      ``start_time_ns``
    - a ``.json`` report next to it: per-capture packet totals and every
      rejected flow with its reasons

The outputs contain the IP addresses seen in the captures, so keep them out of
version control.

Example:
    uv run python scripts/pcap_to_ppi.py data/captures --out data/captures_ppi.npz
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from quic_p2s.data.pcap import extract_flows
from quic_p2s.data.preprocess import PPI_MAX_LEN, PPI_NUM_CHANNELS

CAPTURE_SUFFIXES = {".pcap", ".pcapng", ".cap"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert pcap/pcapng captures to PPI arrays.")
    parser.add_argument("inputs", nargs="+", type=Path, help="Capture files or directories.")
    parser.add_argument("--out", type=Path, required=True, help="Output .npz path.")
    parser.add_argument(
        "--min-packets",
        type=int,
        default=PPI_MAX_LEN,
        help="Shortest flow to keep; below 30 the array is zero-padded (default: 30).",
    )
    return parser.parse_args(argv)


def collect_captures(inputs: list[Path]) -> list[tuple[str, Path]]:
    """Return ``(capture id, path)`` pairs; ids are unique across all inputs.

    A file given directly is identified by its name, a file found in a directory
    by its path relative to that directory, so same-named captures in different
    subfolders stay distinguishable.
    """
    captures: list[tuple[str, Path]] = []
    for item in inputs:
        if item.is_dir():
            found = sorted(p for p in item.rglob("*") if p.suffix.lower() in CAPTURE_SUFFIXES)
            captures += [(p.relative_to(item).as_posix(), p) for p in found]
        elif item.is_file():
            captures.append((item.name, item))
        else:
            raise FileNotFoundError(item)
    names = [name for name, _ in captures]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise SystemExit(f"Capture ids are not unique across inputs: {duplicates}")
    return captures


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    captures = collect_captures(args.inputs)
    if not captures:
        raise SystemExit("No capture files found.")

    arrays, rows, report = [], [], []
    for name, path in captures:
        result = extract_flows(path, min_packets=args.min_packets)
        arrays.append(result.ppi())
        for i, flow in enumerate(result.flows):
            rows.append(
                (
                    name,
                    i,
                    f"{flow.client[0]}:{flow.client[1]}",
                    f"{flow.server[0]}:{flow.server[1]}",
                    flow.packet_count,
                    flow.start_time_ns,
                )
            )
        report.append(
            {
                "capture": name,
                "total_packets": result.total_packets,
                "non_udp_packets": result.non_udp_packets,
                "undecodable_packets": result.undecodable_packets,
                "eligible_flows": len(result.flows),
                "skipped_flows": [asdict(s) for s in result.skipped],
            }
        )
        quic_skipped = sum(s.quic_initial_seen for s in result.skipped)
        print(f"{name}: {len(result.flows)} flows kept, {quic_skipped} QUIC flows skipped")

    ppi = np.concatenate(arrays) if arrays else np.empty((0, PPI_NUM_CHANNELS, PPI_MAX_LEN), np.float32)
    columns = list(zip(*rows)) if rows else [[]] * 6
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        ppi=ppi,
        capture=np.array(columns[0], dtype=str),
        row=np.array(columns[1], dtype=np.int64),
        client=np.array(columns[2], dtype=str),
        server=np.array(columns[3], dtype=str),
        packet_count=np.array(columns[4], dtype=np.int64),
        start_time_ns=np.array(columns[5], dtype=np.int64),
    )
    report_path = args.out.with_suffix(".json")
    report_path.write_text(json.dumps({"min_packets": args.min_packets, "captures": report}, indent=2))
    print(f"Wrote {len(ppi)} flows from {len(captures)} captures to {args.out} (report: {report_path})")


if __name__ == "__main__":
    main()
