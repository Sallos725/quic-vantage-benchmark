#!/usr/bin/env python3
"""Manipulation check for a controlled-capture phase.

The two capture points sit on either side of the impaired link (capture C on the client's
veth, capture N on the host's), so every packet that crosses the link is seen twice with the
same IP payload. Packets are matched across the two captures by a hash of protocol, addresses
and layer-4 bytes (identical copies, such as TCP retransmissions, are paired in order). Per
session and direction:

- one-way delay across the link: median and 10th/90th percentile of (later side - earlier side);
- loss: share of packets seen on the sending side and never on the receiving side;
- reordering: share of matched packets that arrive before one sent earlier, over the whole
  direction and, separately, inside each QUIC (UDP/443) flow (docs/CONTROLLED_PREREG.md 1.2);
- the highest 1-second rate on the receiving side (IP bytes, Mbit/s).

"up" is client -> internet (sent at C, received at N), "down" the reverse. Both captures use
the host's clock, so the delays need no clock alignment. Prints one line per condition (medians
over its sessions) and writes the per-session numbers to ``<phase>/manipulation.json``.

    uv run python scripts/controlled_manipulation.py data/controlled/pilot
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import struct
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from quic_p2s.data.pcap import _ip_packet, read_capture


def packets(path: Path):
    """(time, direction, hash, IP length, QUIC flow) for every IPv4 packet of a capture.

    The QUIC flow is (client address, client port, server address, server port) for UDP
    packets to or from port 443 and None otherwise.
    """
    for t_ns, linktype, _cap, _orig, frame in read_capture(path):
        t = t_ns / 1e9
        ip = _ip_packet(linktype, frame)
        if ip is None or ip[0] >> 4 != 4:
            continue
        ihl = (ip[0] & 15) * 4
        src, dst = ip[12:16], ip[16:20]
        # The client side of the lab is 10.77.1.0/24; NAT happens behind capture N, so both
        # captures carry the client's own address.
        direction = "up" if src[:3] == bytes((10, 77, 1)) else "down" if dst[:3] == bytes((10, 77, 1)) else None
        if direction is None:
            continue
        flow = None
        if ip[9] == 17 and len(ip) >= ihl + 4:
            sport, dport = struct.unpack_from("!HH", ip, ihl)
            if (dport if direction == "up" else sport) == 443:
                flow = (src, sport, dst, dport) if direction == "up" else (dst, dport, src, sport)
        key = hashlib.blake2b(bytes([ip[9]]) + src + dst + ip[ihl:], digest_size=12).digest()
        yield t, direction, key, struct.unpack_from("!H", ip, 2)[0], flow


def check_session(task: tuple[dict, str]) -> dict:
    session, session_dir = task
    d = Path(session_dir)
    sides = {"c": collections.defaultdict(list), "n": collections.defaultdict(list)}
    for side in "cn":
        for t, direction, key, length, flow in packets(d / f"{side}.pcap"):
            sides[side][direction].append((t, key, length, flow))
    out = {"dir": session["dir"], "app": session["app"], "condition": session["condition"], "role": session["role"]}
    for direction, (snd, rcv) in (("up", ("c", "n")), ("down", ("n", "c"))):
        sent, received = sides[snd][direction], sides[rcv][direction]
        arrivals: dict[bytes, collections.deque] = collections.defaultdict(collections.deque)
        for t, key, _, _ in received:
            arrivals[key].append(t)
        delays, order = [], []
        # docs/CONTROLLED_PREREG.md 1.2: reordering inside one QUIC flow, the unit the classifier sees
        flow_latest: dict[tuple, float] = {}
        quic_matched = quic_reordered = 0
        for t, key, _, flow in sent:  # captures are in time order, so "sent" is in send order
            if arrivals[key]:
                t_rcv = arrivals[key].popleft()
                delays.append(t_rcv - t)
                order.append(t_rcv)
                if flow is not None:
                    quic_matched += 1
                    if t_rcv < flow_latest.get(flow, -np.inf):
                        quic_reordered += 1
                    else:
                        flow_latest[flow] = t_rcv
        order_arr = np.asarray(order)
        reordered = int((order_arr[1:] < np.maximum.accumulate(order_arr)[:-1]).sum()) if len(order) > 1 else 0
        rate = 0.0
        if received:
            times = np.asarray([r[0] for r in received])
            sizes = np.asarray([r[2] for r in received], dtype=np.float64)
            bins = np.floor(times - times[0]).astype(np.int64)
            rate = float(np.bincount(bins, weights=sizes).max() * 8 / 1e6)
        ms = np.asarray(delays) * 1000
        out[direction] = {
            "sent": len(sent),
            "received": len(received),
            "matched": len(delays),
            "loss": 1 - len(delays) / len(sent) if sent else 0.0,
            "delay_ms_p10": float(np.percentile(ms, 10)) if len(ms) else None,
            "delay_ms_p50": float(np.median(ms)) if len(ms) else None,
            "delay_ms_p90": float(np.percentile(ms, 90)) if len(ms) else None,
            "reordered": reordered / len(delays) if delays else 0.0,
            "quic_matched": quic_matched,
            "quic_flow_reordered": quic_reordered / quic_matched if quic_matched else 0.0,
            "max_1s_mbit": rate,
        }
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("phase_dir", type=Path)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args(argv)

    schedule = json.loads((args.phase_dir / "schedule.json").read_text(encoding="utf-8"))
    tasks = [(s, str(args.phase_dir / s["dir"])) for s in schedule["sessions"]
             if (args.phase_dir / s["dir"] / "c.pcap").exists() and (args.phase_dir / s["dir"] / "n.pcap").exists()]
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(check_session, tasks))
    (args.phase_dir / "manipulation.json").write_text(json.dumps(results, indent=1), encoding="utf-8")

    by_cond: dict[str, list] = collections.defaultdict(list)
    for r in results:
        by_cond[r["condition"]].append(r)
    print(f"{args.phase_dir}: {len(results)} sessions; medians over the sessions of each condition")
    print(f"{'cond':8s} {'n':>3s} | {'up delay p10/p50/p90 ms':>24s} {'loss':>6s} {'reord':>6s} {'in-flow':>7s} | "
          f"{'down delay p10/p50/p90 ms':>25s} {'loss':>6s} {'reord':>6s} {'in-flow':>7s} {'max down Mbit/s':>16s}")
    for cond in sorted(by_cond):
        rs = by_cond[cond]

        def med(direction: str, key: str) -> float:
            vals = [r[direction][key] for r in rs if r[direction][key] is not None]
            return float(np.median(vals)) if vals else float("nan")

        def delays(direction: str) -> str:
            return "/".join(f"{med(direction, f'delay_ms_p{q}'):.1f}" for q in (10, 50, 90))

        print(f"{cond:8s} {len(rs):3d} | {delays('up'):>24s} {med('up', 'loss'):6.2%} {med('up', 'reordered'):6.2%} "
              f"{med('up', 'quic_flow_reordered'):7.2%} | "
              f"{delays('down'):>25s} {med('down', 'loss'):6.2%} {med('down', 'reordered'):6.2%} "
              f"{med('down', 'quic_flow_reordered'):7.2%} "
              f"{med('down', 'max_1s_mbit'):7.2f} (max {max(r['down']['max_1s_mbit'] for r in rs):6.2f})")


if __name__ == "__main__":
    main()
