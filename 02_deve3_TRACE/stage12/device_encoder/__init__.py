"""Device encoder package."""

from device_encoder.graph import DeviceGraphBuilder, DeviceGraphBuilderConfig

__all__ = [
    "DeviceE3NNEncoder",
    "DeviceE3NNEncoderConfig",
    "DeviceGraphBuilder",
    "DeviceGraphBuilderConfig",
    "build_encoder",
    "make_device_encoder_config",
]


def __getattr__(name: str):
    if name in {"DeviceE3NNEncoder", "DeviceE3NNEncoderConfig", "build_encoder", "make_device_encoder_config"}:
        from device_encoder.models import DeviceE3NNEncoder, DeviceE3NNEncoderConfig, build_encoder, make_device_encoder_config

        values = {
            "DeviceE3NNEncoder": DeviceE3NNEncoder,
            "DeviceE3NNEncoderConfig": DeviceE3NNEncoderConfig,
            "build_encoder": build_encoder,
            "make_device_encoder_config": make_device_encoder_config,
        }
        return values[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
