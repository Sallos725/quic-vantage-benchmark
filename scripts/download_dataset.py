#!/usr/bin/env python3
"""Download a CESNET QUIC dataset subset into <data-root>/<size>/ via cesnet-datazoo."""

from __future__ import annotations

import argparse
from pathlib import Path

# dataset key -> (cesnet-datazoo class name, default data root)
DATASETS = {
    "quic22": ("CESNET_QUIC22", "data/cesnet-quic22"),
    "quicext25": ("CESNET_QUICEXT_25", "data/cesnet-quicext25"),
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download a CESNET QUIC dataset subset via cesnet-datazoo."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="quic22",
        choices=tuple(DATASETS),
        help="Which dataset to download: quic22 (CESNET-QUIC22) or quicext25 (CESNET-QUICEXT-25).",
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default=None,
        help="Root directory for the dataset (default: data/cesnet-quic22 or data/cesnet-quicext25).",
    )
    parser.add_argument(
        "--size",
        type=str,
        default="XS",
        choices=("XS", "S", "M", "L", "ORIG"),
        help="Subset size (default: XS). ORIG exists only for quic22.",
    )
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    import cesnet_datazoo.datasets as datazoo_datasets

    class_name, default_root = DATASETS[args.dataset]
    if args.data_root is None:
        args.data_root = default_root
    if args.dataset == "quicext25" and args.size == "ORIG":
        raise SystemExit("CESNET-QUICEXT-25 is published in sizes XS, S, M and L only.")
    dataset_cls = getattr(datazoo_datasets, class_name)

    print(
        f"[download_dataset] Initializing {class_name}(data_root={args.data_root!r}, size={args.size!r})...",
        flush=True,
    )
    dataset_cls(data_root=args.data_root, size=args.size)

    root_dir = Path(args.data_root)
    subset_dir = root_dir / args.size
    print(f"[download_dataset] Done. Files under {root_dir}:", flush=True)
    for target in (root_dir, subset_dir):
        if target.exists():
            for entry in sorted(target.iterdir()):
                if entry.is_file():
                    size_bytes = entry.stat().st_size
                    size_mib = size_bytes / (1024 * 1024)
                    print(f"  {entry}  ({size_bytes:,} bytes, {size_mib:.2f} MiB)", flush=True)


if __name__ == "__main__":
    main()
