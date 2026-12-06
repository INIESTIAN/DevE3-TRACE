from __future__ import annotations

from torch import nn
from dataclasses import replace

from device_encoder.models.cgcnn import CGCNNEncoderConfig, DeviceMEGNet


def build_encoder(
    name: str = "megnet", *, model_size: str = "base", use_bias_film: bool = True
) -> nn.Module:
    """Build the encoder for this experiment."""
    if name != "megnet":
        raise ValueError(f"Expected encoder megnet, got {name!r}")
    config = replace(
        CGCNNEncoderConfig.from_preset(model_size), use_bias_film=use_bias_film
    )
    return DeviceMEGNet(config)
