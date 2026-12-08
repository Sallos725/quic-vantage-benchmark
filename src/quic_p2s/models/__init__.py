"""Model registry and factory for Packet-to-Source QUIC traffic classifiers."""

from __future__ import annotations

import inspect
from typing import Any

from torch import nn

from quic_p2s.models.baseline_cnn import BaselineCNN1D, CESNETMMV2Wrapper
from quic_p2s.models.packet2source import Packet2SourceTransformer
from quic_p2s.models.sota_baselines import (
    DeepFingerprinting1D,
    FSNetBiGRU,
    ResNet1DClassifier,
    TCNet30PktClassifier,
)

MODEL_REGISTRY: dict[str, type[nn.Module]] = {
    "p2s_transformer": Packet2SourceTransformer,
    "cnn1d": BaselineCNN1D,
    "mm_cesnet_v2": CESNETMMV2Wrapper,
    "tcnet_30pkt": TCNet30PktClassifier,
    "df_net": DeepFingerprinting1D,
    "fs_net": FSNetBiGRU,
    "resnet1d": ResNet1DClassifier,
}


def build_model(name: str, **kwargs: Any) -> nn.Module:
    """Instantiate a model by registry name (``p2s_transformer``, ``cnn1d``, ``mm_cesnet_v2``).

    Any extra keyword arguments not accepted by the chosen model class (e.g.
    transformer-specific ``n_heads`` / ``n_layers`` when building ``cnn1d`` from
    a shared config dictionary) are cleanly filtered out.
    """
    key = name.lower().strip()
    if key not in MODEL_REGISTRY:
        available = ", ".join(sorted(MODEL_REGISTRY))
        raise ValueError(f"Unknown model '{name}'. Available models: {available}")

    cls = MODEL_REGISTRY[key]
    sig = inspect.signature(cls.__init__)
    valid_params = set(sig.parameters.keys()) - {"self"}
    filtered_kwargs = {k: v for k, v in kwargs.items() if k in valid_params}
    return cls(**filtered_kwargs)


__all__ = [
    "MODEL_REGISTRY",
    "BaselineCNN1D",
    "CESNETMMV2Wrapper",
    "DeepFingerprinting1D",
    "FSNetBiGRU",
    "Packet2SourceTransformer",
    "ResNet1DClassifier",
    "TCNet30PktClassifier",
    "build_model",
]
