#!/usr/bin/env python3
"""Label QUIC connections from Chromium NetLogs with CESNET-QUIC22 classes.

For every QUIC session in a NetLog the browser records the host it asked for
(the SNI it sent) and, on each received packet, its own and the server's
address. That gives one row per connection: client port, server address,
host. The host is mapped to a class with the dataset's ``servicemap.csv``, the
same domain list CESNET used to label its flows. A ``*.example.com`` pattern
matches ``example.com`` and every name under it; hosts that match no pattern
get an empty class.

The output CSV holds host names and addresses, so keep it out of version
control.

Example:
    uv run python scripts/netlog_labels.py data/captures/run1/netlog/*.json \
      --servicemap data/cesnet-quic22/XS/servicemap.csv --out data/captures/run1/labels.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

FIELDS = ["netlog", "client_port", "server_ip", "server_port", "host", "class"]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("netlogs", nargs="+", type=Path)
    parser.add_argument("--servicemap", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args(argv)


def load_servicemap(path: Path) -> list[tuple[str, str]]:
    """Return ``(pattern, class)`` pairs, exact names before wildcards."""
    pairs = []
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            for domain in row["Domains"].split(","):
                domain = domain.strip().lower()
                if domain:
                    pairs.append((domain, row["Tag"]))
    return sorted(pairs, key=lambda p: p[0].startswith("*."))


def host_class(host: str, servicemap: list[tuple[str, str]]) -> str | None:
    host = host.lower().rstrip(".")
    for pattern, tag in servicemap:
        if pattern.startswith("*."):
            base = pattern[2:]
            if host == base or host.endswith("." + base):
                return tag
        elif host == pattern:
            return tag
    return None


def _split(address: str) -> tuple[str, int]:
    host, port = address.rsplit(":", 1)
    return host.strip("[]"), int(port)


def quic_connections(netlog: dict) -> list[dict]:
    """One dict per (host, client address, server address) seen in a NetLog."""
    constants = netlog["constants"]
    event_types = {v: k for k, v in constants["logEventTypes"].items()}
    hosts: dict[int, str] = {}
    seen: dict[tuple, dict] = {}
    for event in netlog["events"]:
        etype = event_types.get(event["type"])
        params = event.get("params", {})
        source = event["source"]["id"]
        if etype == "QUIC_SESSION" and "host" in params:
            hosts[source] = params["host"]
        elif etype == "QUIC_SESSION_PACKET_RECEIVED" and source in hosts:
            _, client_port = _split(params["self_address"])
            server_ip, server_port = _split(params["peer_address"])
            key = (hosts[source], client_port, server_ip, server_port)
            seen.setdefault(
                key,
                {"host": key[0], "client_port": client_port, "server_ip": server_ip, "server_port": server_port},
            )
    return list(seen.values())


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    servicemap = load_servicemap(args.servicemap)
    rows = []
    for path in args.netlogs:
        netlog = json.loads(path.read_text(encoding="utf-8"))
        for conn in quic_connections(netlog):
            rows.append({"netlog": path.name, **conn, "class": host_class(conn["host"], servicemap) or ""})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    labelled = sum(bool(r["class"]) for r in rows)
    print(f"{len(rows)} QUIC connections, {labelled} with a class -> {args.out}")


if __name__ == "__main__":
    main()
