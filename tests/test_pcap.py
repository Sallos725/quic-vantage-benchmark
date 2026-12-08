"""Tests for the pcap -> PPI converter, on captures built in memory."""

from __future__ import annotations

import struct

import numpy as np
import pytest

from quic_p2s.data import PPI_DIR_POS, PPI_IPT_POS, PPI_SIZE_POS
from quic_p2s.data.pcap import extract_flows

CLIENT = ("10.0.0.2", 50000)
SERVER = ("192.0.2.10", 443)
V1 = bytes.fromhex("00000001")
V2 = bytes.fromhex("6b3343cf")


def initial(size: int = 1200, version: bytes = V1, type_bits: int = 0x00) -> bytes:
    return (bytes([0xC0 | type_bits]) + version).ljust(size, b"\x00")


def short(size: int) -> bytes:
    return b"\x40".ljust(size, b"\x00")


def ipv4_udp(src, dst, payload: bytes, more_fragments: bool = False) -> bytes:
    udp = struct.pack("!HHHH", src[1], dst[1], 8 + len(payload), 0) + payload
    ip = struct.pack(
        "!BBHHHBBH4s4s",
        0x45, 0, 20 + len(udp), 0, 0x2000 if more_fragments else 0, 64, 17, 0,
        bytes(map(int, src[0].split("."))), bytes(map(int, dst[0].split("."))),
    )
    return b"\x00" * 12 + b"\x08\x00" + ip + udp


def ipv6_udp(src_port: int, dst_port: int, payload: bytes, src: int, dst: int) -> bytes:
    udp = struct.pack("!HHHH", src_port, dst_port, 8 + len(payload), 0) + payload
    ip = struct.pack("!IHBB", 0x60000000, len(udp), 17, 64) + src.to_bytes(16, "big") + dst.to_bytes(16, "big")
    return b"\x00" * 12 + b"\x86\xdd" + ip + udp


def pcap(records, magic: int = 0xA1B2C3D4, order: str = "<") -> bytes:
    """records: (seconds, fraction, frame) or (seconds, fraction, frame, original_len)."""
    out = struct.pack(order + "IHHiIII", magic, 2, 4, 0, 0, 65535, 1)
    for seconds, fraction, frame, *original in records:
        out += struct.pack(order + "IIII", seconds, fraction, len(frame), original[0] if original else len(frame))
        out += frame
    return out


def pcapng(records) -> bytes:
    def block(kind: int, body: bytes) -> bytes:
        body += b"\x00" * (-len(body) % 4)
        length = struct.pack("<I", len(body) + 12)
        return struct.pack("<I", kind) + length + body + length

    out = block(0x0A0D0D0A, struct.pack("<IHHq", 0x1A2B3C4D, 1, 0, -1))
    out += block(1, struct.pack("<HHI", 1, 0, 65535))  # Ethernet, default microseconds
    for seconds, micros, frame in records:
        stamp = seconds * 1_000_000 + micros
        out += block(6, struct.pack("<IIIII", 0, stamp >> 32, stamp & 0xFFFFFFFF, len(frame), len(frame)) + frame)
    return out


def quic_flow(client=CLIENT, server=SERVER, n: int = 32, start_us: int = 0, step_us: int = 1500):
    """Client Initial, then alternating server/client datagrams of distinct sizes."""
    records = []
    for i in range(n):
        stamp = start_us + i * step_us
        if i == 0:
            frame = ipv4_udp(client, server, initial())
        elif i % 2:
            frame = ipv4_udp(server, client, short(100 + i))
        else:
            frame = ipv4_udp(client, server, short(100 + i))
        records.append((1_700_000_000 + stamp // 1_000_000, stamp % 1_000_000, frame))
    return records


def write(tmp_path, data: bytes, name: str = "capture.pcap"):
    path = tmp_path / name
    path.write_bytes(data)
    return path


def only_skip_reasons(result) -> tuple[str, ...]:
    assert not result.flows and len(result.skipped) == 1
    return result.skipped[0].reasons


def test_eligible_flow_becomes_one_row(tmp_path):
    result = extract_flows(write(tmp_path, pcap(quic_flow())))

    assert len(result.flows) == 1 and not result.skipped
    flow = result.flows[0]
    assert (flow.client, flow.server, flow.packet_count) == (CLIENT, SERVER, 32)
    ppi = result.ppi()
    assert ppi.shape == (1, 3, 30) and ppi.dtype == np.float32
    assert ppi[0, PPI_IPT_POS, 0] == 0
    np.testing.assert_array_equal(ppi[0, PPI_IPT_POS, 1:], np.float32(1.5))
    np.testing.assert_array_equal(ppi[0, PPI_DIR_POS], [1.0] + [-1.0, 1.0] * 14 + [-1.0])
    np.testing.assert_array_equal(ppi[0, PPI_SIZE_POS], [1200] + [100 + i for i in range(1, 30)])


def test_rows_follow_first_appearance_and_non_udp_is_counted(tmp_path):
    other_client = ("10.0.0.2", 50001)
    a, b = quic_flow(start_us=10), quic_flow(client=other_client, start_us=0)
    tcp = b"\x00" * 12 + b"\x08\x00" + bytes([0x45]) + b"\x00" * 8 + bytes([6]) + b"\x00" * 30
    records = [a[0], b[0], (1_700_000_000, 20, tcp)] + [r for pair in zip(a[1:], b[1:]) for r in pair]

    result = extract_flows(write(tmp_path, pcap(records)))

    assert [f.client for f in result.flows] == [CLIENT, other_client]
    assert (result.total_packets, result.non_udp_packets) == (65, 1)


def test_nanosecond_big_endian_pcap_and_pcapng_agree_with_microsecond_pcap(tmp_path):
    records = quic_flow()
    expected = extract_flows(write(tmp_path, pcap(records))).ppi()

    nanos = [(s, f * 1000, frame) for s, f, frame in records]
    as_ns = extract_flows(write(tmp_path, pcap(nanos, magic=0xA1B23C4D, order=">"), "ns.pcap")).ppi()
    as_ng = extract_flows(write(tmp_path, pcapng(records), "capture.pcapng")).ppi()

    np.testing.assert_array_equal(as_ns, expected)
    np.testing.assert_array_equal(as_ng, expected)


def test_ipv6_and_quic_v2_flow(tmp_path):
    records = []
    for i in range(30):
        payload = initial(version=V2, type_bits=0x10) if i == 0 else short(50)
        ports, addrs = ((50000, 443), (1, 2)) if i % 2 == 0 else ((443, 50000), (2, 1))
        records.append((1_700_000_000, i, ipv6_udp(*ports, payload, *addrs)))

    result = extract_flows(write(tmp_path, pcap(records)))

    assert [(f.client, f.server) for f in result.flows] == [(("::1", 50000), ("::2", 443))]


def test_short_flow_is_skipped_by_default_and_padded_on_request(tmp_path):
    path = write(tmp_path, pcap(quic_flow(n=12)))

    assert only_skip_reasons(extract_flows(path)) == ("fewer than 30 UDP datagrams",)
    assert extract_flows(path).skipped[0].quic_initial_seen

    ppi = extract_flows(path, min_packets=10).ppi()
    assert ppi.shape == (1, 3, 30)
    assert (ppi[0, :, 12:] == 0).all() and (ppi[0, PPI_SIZE_POS, :12] > 0).all()


@pytest.mark.parametrize(
    ("first_payload", "reason"),
    [
        (short(1200), "first datagram is not a QUIC v1/v2 Initial of at least 1200 bytes"),
        (initial(size=1199), "first datagram is not a QUIC v1/v2 Initial of at least 1200 bytes"),
        (initial(type_bits=0x20), "first datagram is not a QUIC v1/v2 Initial of at least 1200 bytes"),
        (initial(version=bytes.fromhex("ff00001d")), "first datagram is not a QUIC v1/v2 Initial of at least 1200 bytes"),
    ],
)
def test_flow_must_start_with_a_supported_initial(tmp_path, first_payload, reason):
    records = quic_flow()
    records[0] = (*records[0][:2], ipv4_udp(CLIENT, SERVER, first_payload))

    assert only_skip_reasons(extract_flows(write(tmp_path, pcap(records)))) == (reason,)


def test_checks_look_only_at_the_first_30_datagrams(tmp_path):
    def with_datagram(index, frame, *original):
        records = quic_flow(n=40)
        records[index] = (*records[index][:2], frame, *original)
        return extract_flows(write(tmp_path, pcap(records)))

    whole = ipv4_udp(SERVER, CLIENT, short(300))
    fragment = ipv4_udp(SERVER, CLIENT, short(300), more_fragments=True)
    empty = ipv4_udp(SERVER, CLIENT, b"")
    other_version = ipv4_udp(SERVER, CLIENT, initial(size=60, version=bytes.fromhex("ff00001d")))
    # After the 30th datagram nothing an early classifier sees has changed: the flow is kept.
    for late in ((whole[:200], len(whole)), (fragment,), (empty,), (other_version,)):
        result = with_datagram(-1, *late)
        assert len(result.flows) == 1 and result.flows[0].packet_count == 40
    # Inside the first 30 the same datagrams reject the flow.
    assert only_skip_reasons(with_datagram(9, whole[:200], len(whole))) == ("truncated or fragmented datagrams",)
    assert only_skip_reasons(with_datagram(9, fragment)) == ("truncated or fragmented datagrams",)
    assert only_skip_reasons(with_datagram(9, empty)) == ("invalid UDP payload size",)
    assert only_skip_reasons(with_datagram(9, other_version)) == ("unsupported QUIC version",)


def long_header(dcid: bytes, scid: bytes, size: int, type_bits: int = 0x00) -> bytes:
    return (bytes([0xC0 | type_bits]) + V1 + bytes([len(dcid)]) + dcid + bytes([len(scid)]) + scid).ljust(size, b"\x00")


def connection(first_dcid: bytes, server_cid: bytes, start_us: int, n: int = 32):
    """Chrome-like: empty client ID; after the server's Initial the client uses the server's ID."""
    records = quic_flow(n=n, start_us=start_us)
    records[0] = (*records[0][:2], ipv4_udp(CLIENT, SERVER, long_header(first_dcid, b"", 1250)))
    records[1] = (*records[1][:2], ipv4_udp(SERVER, CLIENT, long_header(b"", server_cid, 1200)))
    records[2] = (*records[2][:2], ipv4_udp(CLIENT, SERVER, long_header(server_cid, b"", 1250)))
    return records


def test_a_new_client_connection_on_the_same_endpoint_pair_is_a_separate_flow(tmp_path):
    first = connection(b"\x11" * 8, b"\xaa" * 8, 0)
    second = connection(b"\x22" * 8, b"\xbb" * 8, 1_000_000)
    result = extract_flows(write(tmp_path, pcap(first + second)))

    assert [f.packet_count for f in result.flows] == [32, 32] and not result.skipped
    assert result.flows[0].start_time_ns < result.flows[1].start_time_ns
    np.testing.assert_array_equal(result.ppi()[0], result.ppi()[1])


def test_client_initials_to_known_ids_stay_in_one_connection(tmp_path):
    records = connection(b"\x11" * 8, b"\xaa" * 8, 0, n=40)
    # A retransmitted first Initial and a later Initial to the server's ID are the same connection.
    records[4] = (*records[4][:2], ipv4_udp(CLIENT, SERVER, long_header(b"\x11" * 8, b"", 1250)))
    records[6] = (*records[6][:2], ipv4_udp(CLIENT, SERVER, long_header(b"\xaa" * 8, b"", 1250)))
    result = extract_flows(write(tmp_path, pcap(records)))

    assert [f.packet_count for f in result.flows] == [40]


def test_one_way_and_time_reversed_flows_are_skipped(tmp_path):
    one_way = [(1_700_000_000, i, ipv4_udp(CLIENT, SERVER, initial() if i == 0 else short(80))) for i in range(30)]
    assert only_skip_reasons(extract_flows(write(tmp_path, pcap(one_way)))) == ("not bidirectional",)

    reversed_time = quic_flow()
    reversed_time[5] = (reversed_time[5][0], 0, reversed_time[5][2])
    assert only_skip_reasons(extract_flows(write(tmp_path, pcap(reversed_time)))) == (
        "nonmonotonic first-30 timestamps",
    )


def test_rejects_files_that_are_not_captures(tmp_path):
    with pytest.raises(ValueError, match="not a pcap or pcapng capture"):
        extract_flows(write(tmp_path, b"not a capture file"))
