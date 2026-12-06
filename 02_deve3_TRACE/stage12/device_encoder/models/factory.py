from __future__ import annotations

from torch import nn
from device_encoder.models.encoder import DeviceE3NNEncoder, make_device_encoder_config


def build_encoder(
    name: str = "proposed", *, model_size: str = "base", use_bias_film: bool = True
) -> nn.Module:
    """Build the encoder for this experiment."""
    if name != "proposed":
        raise ValueError(f"Expected encoder proposed, got {name!r}")
    return DeviceE3NNEncoder(make_device_encoder_config(model_size))
