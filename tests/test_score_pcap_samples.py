"""Tests for the label matching in scripts/score_pcap_samples.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "score_pcap_samples.py"
_spec = importlib.util.spec_from_file_location("score_pcap_samples", _SCRIPT)
assert _spec is not None and _spec.loader is not None
score = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(score)


def _manifest(flow_ids: list[str]) -> dict:
    return {
        "samples": [
            {
                "id": "sample_01",
                "path": "examples/sample_01.pcap",
                "network_condition": "BASE",
                "verified_flows": [{"application": "YouTube", "reference_flow_id": f} for f in flow_ids],
            }
        ]
    }


def test_parse_reference_flow_id():
    assert score.parse_reference_flow_id("primary-1-yt-02-BASE-b71f67-39874-142.251.156.4-443") == (
        39874,
        "142.251.156.4",
        443,
    )


def test_match_uses_capture_client_port_and_server():
    capture = np.array(["sample_01.pcap", "sample_01.pcap", "other.pcap"])
    client = np.array(["10.0.0.2:5000", "10.0.0.2:5001", "10.0.0.2:5000"])
    server = np.array(["192.0.2.1:443", "192.0.2.1:443", "192.0.2.1:443"])
    labels = score.match_labeled_flows(_manifest(["w-x-5001-192.0.2.1-443"]), capture, client, server)
    assert labels == {1: {"sample": "sample_01", "application": "YouTube", "network_condition": "BASE"}}


def test_match_rejects_missing_flow():
    capture = np.array(["sample_01.pcap"])
    client = np.array(["10.0.0.2:5000"])
    server = np.array(["192.0.2.1:443"])
    with pytest.raises(ValueError, match="matched 0"):
        score.match_labeled_flows(_manifest(["w-x-5000-192.0.2.9-443"]), capture, client, server)


def test_match_does_not_confuse_port_prefixes():
    # A substring match would pair client port 500 with 5000.
    capture = np.array(["sample_01.pcap"])
    client = np.array(["10.0.0.2:5000"])
    server = np.array(["192.0.2.1:443"])
    with pytest.raises(ValueError, match="matched 0"):
        score.match_labeled_flows(_manifest(["w-x-500-192.0.2.1-443"]), capture, client, server)
