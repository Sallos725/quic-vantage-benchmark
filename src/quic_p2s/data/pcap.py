"""Turn packet captures into CESNET-style PPI arrays, one row per QUIC connection.

A capture is read with the standard library only (classic pcap and pcapng), UDP
datagrams are grouped by their endpoint pair and split into connections (below),
and every connection that passes the eligibility rules below becomes one
``(3, 30)`` array with the channel order
``[IPT, DIR, SIZE]`` used everywhere else in this package:

    * IPT: time since the previous datagram of the flow, in ms (0 for the first)
    * DIR: +1 client -> server, -1 server -> client
    * SIZE: UDP payload length in bytes (the UDP length field minus 8)

Connections.  Within one endpoint pair, a client Initial addressed to a
Destination Connection ID that the connection has not used starts a new
connection. A client addresses a connection with the ID of its first Initial or,
once the server has answered, with an ID the server sent in a long-header packet
(Initial, Handshake, Retry); a new connection on the same addresses and ports
picks a fresh random ID. (Keying on the client's own Source Connection ID would
not work: Chrome sends it empty.) Before 2026-11-28 a whole endpoint pair was
one flow.

Eligibility is decided from packet headers alone; nothing is decrypted. A flow
is kept when all of these hold:

    * its first datagram is a QUIC Initial of at least 1200 bytes with a
      supported version (v1 or v2); the sender of that datagram is the client
    * it has at least ``min_packets`` datagrams (30 by default, so no padding)
    * among its first 30 datagrams (the ones that go into the array):
        - every long-header datagram carries a supported version
        - both endpoints send at least one datagram
        - none is truncated by the capture or IP-fragmented, and none has an
          empty payload
        - the timestamps do not go backwards

Only the datagrams an early classifier would have seen are checked, so a flow is
not selected on what happens after its 30th datagram; only the datagram count
looks at the whole flow. (Until 2026-11-28 the version, direction, truncation,
fragment and payload checks covered the whole flow.)

Not handled, because it needs a QUIC dissector: the first Initial is not
decrypted to confirm a ClientHello, and connection migration (a connection that
moves to new addresses or ports) is not followed, so a migrated connection ends
at the old endpoint pair and its continuation is a separate endpoint pair whose
first datagram is not an Initial. Every rejected flow is returned with its reasons.
"""

from __future__ import annotations

import ipaddress
import struct
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from quic_p2s.data.preprocess import (
    PPI_DIR_POS,
    PPI_IPT_POS,
    PPI_MAX_LEN,
    PPI_NUM_CHANNELS,
    PPI_SIZE_POS,
)

QUIC_V1 = 0x00000001
QUIC_V2 = 0x6B3343CF
MIN_INITIAL_DATAGRAM = 1200

# Long-header packet type bits (0x30 of the first byte) that mean "Initial".
_INITIAL_TYPE_BITS = {QUIC_V1: 0x00, QUIC_V2: 0x10}
# Bytes of UDP payload kept per datagram: first byte, 4-byte version, then the two
# length-prefixed connection IDs of a long header (at most 20 bytes each).
_HEAD_BYTES = 1 + 4 + 1 + 20 + 1 + 20

_LINKTYPE_ETHERNET = 1
_LINKTYPE_RAW = 101
_LINKTYPE_LINUX_SLL = 113
_LINKTYPE_IPV4 = 228
_LINKTYPE_IPV6 = 229
_LINKTYPE_LINUX_SLL2 = 276

Endpoint = tuple[str, int]


@dataclass(frozen=True)
class Flow:
    """One eligible connection and its first-30-datagram array."""

    client: Endpoint
    server: Endpoint
    packet_count: int
    start_time_ns: int
    ppi: np.ndarray  # float32, shape (3, 30)


@dataclass(frozen=True)
class SkippedFlow:
    """One endpoint pair that was not converted, and why."""

    endpoints: tuple[Endpoint, Endpoint]
    packet_count: int
    quic_initial_seen: bool
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class CaptureResult:
    flows: list[Flow]
    skipped: list[SkippedFlow]
    total_packets: int
    non_udp_packets: int
    undecodable_packets: int

    def ppi(self) -> np.ndarray:
        """All eligible flows stacked as ``(N, 3, 30)`` float32, in capture order."""
        if not self.flows:
            return np.empty((0, PPI_NUM_CHANNELS, PPI_MAX_LEN), np.float32)
        return np.stack([f.ppi for f in self.flows])


@dataclass(frozen=True)
class _Datagram:
    time_ns: int
    src: tuple[bytes, int]
    length: int  # UDP payload length from the UDP header
    head: bytes  # first bytes of the payload
    complete: bool
    fragment: bool


# --------------------------------------------------------------------------- #
# Capture file readers
# --------------------------------------------------------------------------- #

def read_capture(path: str | Path) -> Iterator[tuple[int, int, int, int, bytes]]:
    """Yield ``(time_ns, linktype, captured_len, original_len, frame)`` per packet."""
    data = Path(path).read_bytes()
    magic = data[:4]
    if magic == b"\x0a\x0d\x0d\x0a":
        yield from _read_pcapng(data)
        return
    for order in ("<", ">"):
        number = struct.unpack(order + "I", magic)[0] if len(magic) == 4 else None
        if number in (0xA1B2C3D4, 0xA1B23C4D):
            yield from _read_pcap(data, order, 1_000 if number == 0xA1B2C3D4 else 1)
            return
    raise ValueError(f"{path}: not a pcap or pcapng capture")


def _read_pcap(data: bytes, order: str, ns_per_unit: int) -> Iterator[tuple[int, int, int, int, bytes]]:
    linktype = struct.unpack(order + "I", data[20:24])[0] & 0x0FFFFFFF
    record = struct.Struct(order + "IIII")
    offset = 24
    while offset + record.size <= len(data):
        seconds, fraction, captured, original = record.unpack_from(data, offset)
        offset += record.size
        frame = data[offset : offset + captured]
        if len(frame) < captured:
            raise ValueError("capture file ends inside a packet record")
        offset += captured
        yield seconds * 1_000_000_000 + fraction * ns_per_unit, linktype, captured, original, frame


def _read_pcapng(data: bytes) -> Iterator[tuple[int, int, int, int, bytes]]:
    order = "<"
    interfaces: list[tuple[int, int]] = []  # (linktype, timestamp units per second)
    offset = 0
    while offset + 12 <= len(data):
        block_type = struct.unpack_from(order + "I", data, offset)[0]
        if block_type == 0x0A0D0D0A:  # section header: fixes byte order
            order = "<" if data[offset + 8 : offset + 12] == b"\x4d\x3c\x2b\x1a" else ">"
            interfaces = []
        block_len = struct.unpack_from(order + "I", data, offset + 4)[0]
        if block_len < 12 or offset + block_len > len(data):
            raise ValueError("capture file has a malformed pcapng block")
        body = data[offset + 8 : offset + block_len - 4]
        offset += block_len
        if block_type == 1:  # interface description
            linktype = struct.unpack_from(order + "H", body, 0)[0]
            interfaces.append((linktype, _pcapng_units_per_second(body[8:], order)))
        elif block_type == 6:  # enhanced packet
            interface, high, low, captured, original = struct.unpack_from(order + "IIIII", body, 0)
            linktype, units = interfaces[interface]
            time_ns = ((high << 32) | low) * 1_000_000_000 // units
            yield time_ns, linktype, captured, original, body[20 : 20 + captured]
        elif block_type == 3:  # simple packet: no timestamp
            raise ValueError("pcapng simple packet blocks carry no timestamps")


def _pcapng_units_per_second(options: bytes, order: str) -> int:
    offset = 0
    while offset + 4 <= len(options):
        code, length = struct.unpack_from(order + "HH", options, offset)
        offset += 4
        if code == 0:
            break
        if code == 9 and length == 1:  # if_tsresol
            value = options[offset]
            return 2 ** (value & 0x7F) if value & 0x80 else 10**value
        offset += (length + 3) & ~3
    return 1_000_000


# --------------------------------------------------------------------------- #
# Link / IP / UDP decoding
# --------------------------------------------------------------------------- #

def _ip_packet(linktype: int, frame: bytes) -> bytes | None:
    """Strip the link layer; return the IP packet or None if it is not IP."""
    if linktype == _LINKTYPE_ETHERNET:
        offset = 12
        while frame[offset : offset + 2] in (b"\x81\x00", b"\x88\xa8"):  # VLAN tags
            offset += 4
        ethertype, start = frame[offset : offset + 2], offset + 2
    elif linktype == _LINKTYPE_LINUX_SLL:
        ethertype, start = frame[14:16], 16
    elif linktype == _LINKTYPE_LINUX_SLL2:
        ethertype, start = frame[0:2], 20
    elif linktype in (_LINKTYPE_RAW, _LINKTYPE_IPV4, _LINKTYPE_IPV6):
        return frame
    else:
        raise ValueError(f"unsupported capture link type {linktype}")
    return frame[start:] if ethertype in (b"\x08\x00", b"\x86\xdd") else None


def _udp_datagram(ip: bytes) -> tuple[bytes, bytes, bytes, bool] | None | bool:
    """Return ``(src_ip, dst_ip, udp_segment, fragment)``.

    ``None`` means "not UDP"; ``False`` means "UDP-related but not decodable"
    (a non-first fragment, or a header cut off by the capture).
    """
    if not ip:
        return False
    version = ip[0] >> 4
    if version == 4:
        if len(ip) < 20:
            return False
        header_len = (ip[0] & 0x0F) * 4
        flags_offset = struct.unpack_from("!H", ip, 6)[0]
        more, frag_offset = bool(flags_offset & 0x2000), flags_offset & 0x1FFF
        if ip[9] != 17:
            return None
        if frag_offset:
            return False
        return ip[12:16], ip[16:20], ip[header_len:], more
    if version == 6:
        if len(ip) < 40:
            return False
        next_header, offset, fragment = ip[6], 40, False
        while next_header in (0, 43, 44, 60):  # hop-by-hop, routing, fragment, destination
            if len(ip) < offset + 8:
                return False
            if next_header == 44:
                frag = struct.unpack_from("!H", ip, offset + 2)[0]
                if frag >> 3:
                    return False
                fragment = fragment or bool(frag & 1)
                step = 8
            else:
                step = (ip[offset + 1] + 1) * 8
            next_header, offset = ip[offset], offset + step
        if next_header != 17:
            return None
        return ip[8:24], ip[24:40], ip[offset:], fragment
    return None


# --------------------------------------------------------------------------- #
# Flow assembly
# --------------------------------------------------------------------------- #

def _long_header_version(head: bytes) -> int | None:
    if len(head) < 5 or not head[0] & 0x80:
        return None
    return int.from_bytes(head[1:5], "big")


def _long_header_cids(datagram: _Datagram) -> tuple[bytes, bytes] | None:
    """(Destination, Source) Connection IDs of a v1/v2 long-header packet, or None."""
    head = datagram.head
    if _long_header_version(head) not in _INITIAL_TYPE_BITS or len(head) < 6:
        return None
    scid_at = 6 + head[5]
    if len(head) <= scid_at:
        return None
    scid_end = scid_at + 1 + head[scid_at]
    if len(head) < scid_end:
        return None
    return bytes(head[6:scid_at]), bytes(head[scid_at + 1 : scid_end])


def _connections(packets: list[_Datagram]) -> list[list[_Datagram]]:
    """Split one endpoint pair's datagrams where the client starts a new connection.

    The client addresses a connection with the Destination Connection ID of its first
    Initial, and later with an ID the server gave it in a long-header packet (the
    Source Connection ID of its Initial, Handshake or Retry). A client Initial with a
    Destination Connection ID outside that set starts a new connection.
    """
    client = packets[0].src
    out: list[list[_Datagram]] = [[]]
    known: set[bytes] = set()
    for p in packets:
        cids = _long_header_cids(p)
        if cids is not None:
            dcid, scid = cids
            if p.src == client and _is_initial(p):
                if known and dcid not in known and out[-1]:
                    out.append([])
                    known = set()
                known.add(dcid)
            elif p.src != client:
                known.add(scid)
        out[-1].append(p)
    return out


def _is_initial(datagram: _Datagram) -> bool:
    version = _long_header_version(datagram.head)
    return (
        datagram.length >= MIN_INITIAL_DATAGRAM
        and version in _INITIAL_TYPE_BITS
        and datagram.head[0] & 0x30 == _INITIAL_TYPE_BITS[version]
    )


def _endpoint(raw: tuple[bytes, int]) -> Endpoint:
    return str(ipaddress.ip_address(raw[0])), raw[1]


def extract_flows(path: str | Path, min_packets: int = PPI_MAX_LEN) -> CaptureResult:
    """Convert one capture file. See the module docstring for the rules.

    ``min_packets`` below 30 keeps shorter flows and zero-pads them, which is
    how CESNET-QUIC22 stores short flows; the default keeps only full arrays.
    """
    if not 1 <= min_packets <= PPI_MAX_LEN:
        raise ValueError(f"min_packets must be in [1, {PPI_MAX_LEN}], got {min_packets}")

    groups: dict[tuple, list[_Datagram]] = {}
    order: dict[int, int] = {}  # id(first datagram of a connection) -> capture position
    total = non_udp = undecodable = 0
    for time_ns, linktype, captured, original, frame in read_capture(path):
        total += 1
        ip = _ip_packet(linktype, frame)
        decoded = _udp_datagram(ip) if ip is not None else None
        if decoded is None:
            non_udp += 1
            continue
        if decoded is False or len(decoded[2]) < 8:
            undecodable += 1
            continue
        src_ip, dst_ip, udp, fragment = decoded
        src_port, dst_port, udp_length = struct.unpack_from("!HHH", udp, 0)
        payload_length = udp_length - 8
        src, dst = (src_ip, src_port), (dst_ip, dst_port)
        datagram = _Datagram(
            time_ns=time_ns,
            src=src,
            length=payload_length,
            head=udp[8 : 8 + _HEAD_BYTES],
            complete=captured == original and len(udp) - 8 >= payload_length,
            fragment=fragment,
        )
        order[id(datagram)] = total
        groups.setdefault(tuple(sorted((src, dst))), []).append(datagram)

    connections = [(key, c) for key, packets in groups.items() for c in _connections(packets)]
    connections.sort(key=lambda kc: order[id(kc[1][0])])  # capture order of first datagrams

    flows: list[Flow] = []
    skipped: list[SkippedFlow] = []
    for key, packets in connections:
        first, head = packets[0], packets[:PPI_MAX_LEN]
        initial_seen = any(_is_initial(p) for p in packets)
        reasons = []
        if not _is_initial(first):
            reasons.append("first datagram is not a QUIC v1/v2 Initial of at least 1200 bytes")
        versions = {_long_header_version(p.head) for p in head} - {None, 0}
        if _is_initial(first) and versions - set(_INITIAL_TYPE_BITS):
            reasons.append("unsupported QUIC version")
        if len({p.src for p in head}) < 2:
            reasons.append("not bidirectional")
        if len(packets) < min_packets:
            reasons.append(f"fewer than {min_packets} UDP datagrams")
        if any(not p.complete or p.fragment for p in head):
            reasons.append("truncated or fragmented datagrams")
        if any(b.time_ns < a.time_ns for a, b in zip(head, head[1:])):
            reasons.append("nonmonotonic first-30 timestamps")
        if any(p.length <= 0 for p in head):
            reasons.append("invalid UDP payload size")
        if reasons:
            skipped.append(
                SkippedFlow(
                    endpoints=(_endpoint(key[0]), _endpoint(key[1])),
                    packet_count=len(packets),
                    quic_initial_seen=initial_seen,
                    reasons=tuple(reasons),
                )
            )
            continue

        ppi = np.zeros((PPI_NUM_CHANNELS, PPI_MAX_LEN), np.float32)
        previous = first.time_ns
        for i, p in enumerate(head):
            ppi[PPI_IPT_POS, i] = (p.time_ns - previous) / 1_000_000
            ppi[PPI_DIR_POS, i] = 1.0 if p.src == first.src else -1.0
            ppi[PPI_SIZE_POS, i] = p.length
            previous = p.time_ns
        flows.append(
            Flow(
                client=_endpoint(first.src),
                server=_endpoint(next(e for e in key if e != first.src)),
                packet_count=len(packets),
                start_time_ns=first.time_ns,
                ppi=ppi,
            )
        )
    return CaptureResult(
        flows=flows,
        skipped=skipped,
        total_packets=total,
        non_udp_packets=non_udp,
        undecodable_packets=undecodable,
    )
