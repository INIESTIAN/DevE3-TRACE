from __future__ import annotations

from torch import nn
from dataclasses import replace

from device_encoder.models.cgcnn import CGCNNEncoderConfig, DeviceAdaptedCGCNN


def build_encoder(
    name: str = "device_adapted_cgcnn",
    *,
    model_size: str = "base",
    use_bias_film: bool = True,
) -> nn.Module:
    """Build the encoder for this experiment."""
    if name != "device_adapted_cgcnn":
        raise ValueError(f"Expected encoder device_adapted_cgcnn, got {name!r}")
    config = replace(
        CGCNNEncoderConfig.from_preset(model_size), use_bias_film=use_bias_film
    )
    return DeviceAdaptedCGCNN(config)
