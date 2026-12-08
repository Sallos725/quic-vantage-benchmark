"""Tests for scripts/netlog_labels.py and the CSV label path of score_pcap_samples.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, _SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


labels = _load("netlog_labels")
score = _load("score_pcap_samples")


@pytest.fixture
def servicemap(tmp_path: Path) -> list[tuple[str, str]]:
    path = tmp_path / "servicemap.csv"
    path.write_text(
        "Service,Service Provider,Tag,Service Category,Domains\n"
        'Youtube,google,youtube,Streaming media,"*.youtube.com, *.ytimg.com"\n'
        'Google Search,google,google-www,Search,"www.google.com"\n'
        "Exact,,exact-www,Other,www.youtube.com\n",
        encoding="utf-8",
    )
    return labels.load_servicemap(path)


def test_host_class_wildcards_and_exact(servicemap):
    assert labels.host_class("i.ytimg.com", servicemap) == "youtube"
    assert labels.host_class("ytimg.com", servicemap) == "youtube"
    assert labels.host_class("www.google.com", servicemap) == "google-www"
    assert labels.host_class("www.google.co.kr", servicemap) is None
    assert labels.host_class("notytimg.com", servicemap) is None
    # An exact entry wins over a wildcard that also matches.
    assert labels.host_class("WWW.YOUTUBE.COM.", servicemap) == "exact-www"


def test_quic_connections_pairs_host_with_addresses():
    netlog = {
        "constants": {"logEventTypes": {"QUIC_SESSION": 1, "QUIC_SESSION_PACKET_RECEIVED": 2, "OTHER": 3}},
        "events": [
            {"type": 1, "source": {"id": 7}, "params": {"host": "www.youtube.com", "port": 443}},
            {"type": 2, "source": {"id": 7}, "params": {"self_address": "10.0.0.2:5000", "peer_address": "192.0.2.1:443"}},
            {"type": 2, "source": {"id": 7}, "params": {"self_address": "10.0.0.2:5000", "peer_address": "192.0.2.1:443"}},
            {"type": 2, "source": {"id": 8}, "params": {"self_address": "10.0.0.2:6000", "peer_address": "192.0.2.9:443"}},
            {"type": 1, "source": {"id": 9}, "params": {"host": "v6.example", "port": 443}},
            {"type": 2, "source": {"id": 9}, "params": {"self_address": "[fd00::2]:7000", "peer_address": "[2001:db8::1]:443"}},
        ],
    }
    conns = labels.quic_connections(netlog)
    assert conns == [
        {"host": "www.youtube.com", "client_port": 5000, "server_ip": "192.0.2.1", "server_port": 443},
        {"host": "v6.example", "client_port": 7000, "server_ip": "2001:db8::1", "server_port": 443},
    ]


def test_match_csv_labels(tmp_path: Path):
    csv_path = tmp_path / "labels.csv"
    csv_path.write_text(
        "netlog,client_port,server_ip,server_port,host,class\n"
        "youtube.json,5001,192.0.2.1,443,www.youtube.com,youtube\n"
        "youtube.json,5009,192.0.2.1,443,short.example,\n",
        encoding="utf-8",
    )
    capture = np.array(["capture.pcap", "capture.pcap"])
    client = np.array(["10.0.0.2:5000", "10.0.0.2:5001"])
    server = np.array(["192.0.2.1:443", "192.0.2.1:443"])
    got, unmatched = score.match_csv_labels(csv_path, capture, client, server)
    assert got == {1: {"application": "youtube", "netlog": "youtube.json"}}
    assert unmatched == 1
