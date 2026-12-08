#!/usr/bin/env python3
"""Label the QUIC flows of a controlled-capture phase.

For every finished session of a phase directory (``schedule.json`` + session directories):

1. QUIC connections from the session's NetLog: host, client port, server address
   (``scripts/netlog_labels.py``).
2. QUIC flows from the capture (``n.pcap`` by default, the primary capture point) with the
   repository's converter, keeping flows of any length so short ones can be counted.
3. Join on (client port, server IP, server port). A flow gets the session's app as its label
   only when its host is on that app's unique-host list. Flows to another app's unique host,
   to a shared host, or without a NetLog match are left out and counted.

Writes ``<phase>/flows_<side>.npz`` (all joined flows with their packet count; the
classifier uses those with 30 or more) and prints the per-app counts the pilot looks at
before any accuracy is computed. The npz holds host names; it stays under ``data/``.

    uv run python scripts/controlled_labels.py data/controlled/gate
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from netlog_labels import quic_connections  # noqa: E402

from quic_p2s.data.pcap import extract_flows  # noqa: E402
from quic_p2s.data.preprocess import PPI_MAX_LEN  # noqa: E402

APPS = ("youtube", "google-drive", "google-docs", "spotify", "discord")
# docs/CONTROLLED_CAPTURE.md 3.2: the domain patterns of these five classes in CESNET-QUICEXT-25's
# servicemap.csv, copied verbatim, so the labels follow the dataset's own rule and are not picked
# from the captures. "*.x" matches x and every name under it. Gmail was dropped after the gate
# counts (its own host mail.google.com never used QUIC here); see 3.2.
APP_HOSTS = {
    "youtube": (
        "*.googlevideo.com", "*.video.google.com", "*.youtu.be", "*.youtube-nocookie.com",
        "*.youtube-ui.l.google.com", "*.youtube.com", "*.youtube.googleapis.com", "*.youtubeeducation.com",
        "*.youtubei.googleapis.com", "*.yt3.ggpht.com", "*.ytimg.com",
    ),
    "google-drive": ("*.drive.google.com",),
    "google-docs": ("*.docs.google.com",),
    "spotify": ("*.spotify.com",),
    "discord": ("*.discord.com", "*.discord.gg", "*.discord.media", "*.discordapp.com", "*.discordapp.net", "*.discordstatus.com"),
}  # fmt: skip


def host_app(host: str) -> str | None:
    host = host.lower().rstrip(".")
    for app, patterns in APP_HOSTS.items():
        for pattern in patterns:
            if pattern.startswith("*."):
                base = pattern[2:]
                if host == base or host.endswith("." + base):
                    return app
            elif host == pattern:
                return app
    return None


def netlog_protocols(netlog: dict) -> collections.Counter:
    """Sessions per (protocol, app of the host) from the NetLog: how the app's own hosts were reached."""
    types = {v: k for k, v in netlog["constants"]["logEventTypes"].items()}
    out: collections.Counter = collections.Counter()
    for event in netlog["events"]:
        etype = types.get(event["type"])
        params = event.get("params") or {}
        if event.get("phase") != 1 or "host" not in params:
            continue
        if etype == "QUIC_SESSION":
            out[("quic", host_app(params["host"]))] += 1
        elif etype == "HTTP2_SESSION":
            out[("h2", host_app(params["host"].rsplit(":", 1)[0]))] += 1
    return out


def label_session(task: tuple[dict, str, str]) -> dict:
    session, session_dir, side = task
    d = Path(session_dir)
    log = json.loads((d / "session.json").read_text(encoding="utf-8"))
    if log.get("failed"):
        return {"session": session, "failed": True}
    netlog = json.loads((d / "netlog.json").read_text(encoding="utf-8", errors="replace"))
    by_endpoint: dict[tuple, str] = {}
    for conn in quic_connections(netlog):
        by_endpoint[(conn["client_port"], conn["server_ip"], conn["server_port"])] = conn["host"]
    result = extract_flows(d / f"{side}.pcap", min_packets=1)
    rows, reasons = [], collections.Counter()
    for flow in result.flows:
        host = by_endpoint.get((flow.client[1], flow.server[0], flow.server[1]))
        app = host_app(host) if host else None
        if host is None:
            reasons["no NetLog match"] += 1
        elif app is None:
            reasons["shared or unknown host"] += 1
        elif app != session["app"]:
            reasons["another app's host"] += 1
        else:
            rows.append({"ppi": flow.ppi, "packets": flow.packet_count, "host": host})
    return {
        "session": session,
        "failed": False,
        "rows": rows,
        "reasons": reasons,
        "netlog_quic": len(by_endpoint),
        "pcap_quic": len(result.flows),
        "pcap_rejected": len(result.skipped),
        "protocols": netlog_protocols(netlog),
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("phase_dir", type=Path)
    p.add_argument("--side", choices=("n", "c"), default="n")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args(argv)

    schedule = json.loads((args.phase_dir / "schedule.json").read_text(encoding="utf-8"))
    # Sessions of apps no longer in APPS (Gmail in the gate phase) are not used.
    tasks = [(s, str(args.phase_dir / s["dir"]), args.side) for s in schedule["sessions"]
             if s["app"] in APPS and (args.phase_dir / s["dir"] / "session.json").exists()]
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(label_session, tasks))

    arrays: dict[str, list] = collections.defaultdict(list)
    per_app: dict[str, collections.Counter] = {a: collections.Counter() for a in APPS}
    reasons: collections.Counter = collections.Counter()
    protocols: dict[str, collections.Counter] = {a: collections.Counter() for a in APPS}
    for r in results:
        s = r["session"]
        c = per_app[s["app"]]
        c["sessions"] += 1
        if r["failed"]:
            c["failed sessions"] += 1
            continue
        reasons.update(r["reasons"])
        c["netlog QUIC connections"] += r["netlog_quic"]
        c["pcap QUIC flows (any length)"] += r["pcap_quic"]
        for (proto, app), n in r["protocols"].items():
            if app == s["app"]:
                protocols[s["app"]][proto] += n
        for row in r["rows"]:
            long_enough = row["packets"] >= PPI_MAX_LEN
            c["labelled flows"] += 1
            c["labelled flows >= 30 packets"] += long_enough
            arrays["ppi"].append(row["ppi"])
            arrays["packets"].append(row["packets"])
            arrays["host"].append(row["host"])
            arrays["app"].append(APPS.index(s["app"]))
            for key in ("round", "slot", "condition", "role", "dir"):
                arrays[key].append(s[key])

    out = args.phase_dir / f"flows_{args.side}.npz"
    np.savez_compressed(
        out,
        ppi=np.stack(arrays["ppi"]).astype(np.float32),
        packets=np.asarray(arrays["packets"], np.int64),
        app=np.asarray(arrays["app"], np.int64),
        round=np.asarray(arrays["round"], np.int64),
        slot=np.asarray(arrays["slot"], np.int64),
        condition=np.asarray(arrays["condition"], dtype=str),
        role=np.asarray(arrays["role"], dtype=str),
        dir=np.asarray(arrays["dir"], dtype=str),
        host=np.asarray(arrays["host"], dtype=str),
        apps=np.asarray(APPS, dtype=str),
    )

    print(f"{args.phase_dir} (capture {args.side}) -> {out}")
    print(f"{'app':13s} {'sess':>4s} {'NetLog QUIC':>11s} {'pcap QUIC':>9s} {'labelled':>8s} {'>=30 pkts':>9s} {'per session':>11s}  own hosts by protocol (NetLog sessions)")
    for app in APPS:
        c = per_app[app]
        n = max(c["sessions"] - c["failed sessions"], 1)
        proto = ", ".join(f"{k} {v}" for k, v in sorted(protocols[app].items()))
        print(f"{app:13s} {c['sessions']:4d} {c['netlog QUIC connections']:11d} {c['pcap QUIC flows (any length)']:9d} "
              f"{c['labelled flows']:8d} {c['labelled flows >= 30 packets']:9d} {c['labelled flows >= 30 packets'] / n:11.2f}  {proto}")
    print("left out:", dict(reasons))


if __name__ == "__main__":
    main()
