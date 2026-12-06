from __future__ import annotations

from dataclasses import dataclass, field

import torch
from e3nn import o3
from torch import nn

from device_encoder.graph.types import BatchedDeviceGraph, NODE_TYPES
from device_encoder.models.layers import AtomStem, HeteroDeviceBlock, ScalarStem
from device_encoder.models.readout import SpectrumHead, TransportAxisReadout, TransportReadoutConfig


@dataclass(frozen=True)
class DeviceE3NNEncoderConfig:
    hidden_irreps: str = "64x0e + 32x1o + 16x2e"
    atom_feature_dim: int = 7
    dielectric_feature_dim: int = 4
    gate_feature_dim: int = 2
    electrode_feature_dim: int = 4
    stem_hidden_dim: int = 128
    element_embedding_dim: int = 32
    use_element_descriptors: bool = True
    element_feature_mode: str = "embedding_plus_descriptors"
    sh_lmax: int = 2
    radial_basis: int = 16
    num_blocks: int = 4
    egsa_heads: int = 4
    egsa_head_dim: int = 32
    egsa_dropout: float = 0.05
    ffn_expansion: int = 2
    egsa_layer_scale_init: float = 1.0e-2
    transmission_channels: int = 1
    readout: TransportReadoutConfig = field(default_factory=TransportReadoutConfig)
    energy_frequencies: int = 24
    energy_min_frequency: float = 1.0
    energy_max_frequency: float = 32.0
    energy_log_spacing: bool = True
    spectrum_hidden_dim: int = 256
    default_energy_min: float = -1.0
    default_energy_max: float = 1.0
    default_energy_points: int = 201

    @classmethod
    def from_preset(cls, name: str) -> "DeviceE3NNEncoderConfig":
        key = name.lower()
        if key == "lite":
            return cls(
                hidden_irreps="16x0e + 8x1o + 4x2e",
                stem_hidden_dim=64,
                radial_basis=8,
                num_blocks=3,
                egsa_heads=2,
                egsa_head_dim=16,
                readout=TransportReadoutConfig(
                    num_relative_bins=40,
                    token_dim=96,
                    transformer_layers=1,
                    transformer_heads=4,
                ),
                energy_frequencies=12,
                energy_max_frequency=16.0,
                spectrum_hidden_dim=128,
            )
        if key == "base":
            return cls(
                hidden_irreps="32x0e + 16x1o + 8x2e",
                stem_hidden_dim=96,
                radial_basis=12,
                num_blocks=4,
                egsa_heads=4,
                egsa_head_dim=16,
                readout=TransportReadoutConfig(
                    num_relative_bins=48,
                    token_dim=128,
                    transformer_layers=1,
                    transformer_heads=4,
                ),
                energy_frequencies=16,
                energy_max_frequency=24.0,
                spectrum_hidden_dim=192,
            )
        if key == "large":
            return cls(
                hidden_irreps="48x0e + 24x1o + 12x2e",
                stem_hidden_dim=128,
                radial_basis=16,
                num_blocks=5,
                egsa_heads=4,
                egsa_head_dim=24,
                readout=TransportReadoutConfig(
                    num_relative_bins=64,
                    token_dim=192,
                    transformer_layers=2,
                    transformer_heads=4,
                ),
                energy_frequencies=24,
                energy_max_frequency=32.0,
                spectrum_hidden_dim=256,
            )
        raise ValueError(f"Unknown model preset: {name}")


class DeviceE3NNEncoder(nn.Module):
    """e3nn local-conv + EGSA-lite encoder with an energy-conditioned spectrum head."""

    def __init__(self, config: DeviceE3NNEncoderConfig | None = None) -> None:
        super().__init__()
        self.config = config or DeviceE3NNEncoderConfig()
        self.hidden_irreps = o3.Irreps(self.config.hidden_irreps).simplify()
        self.atom_stem = AtomStem(
            self.config.atom_feature_dim,
            self.hidden_irreps,
            element_dim=self.config.element_embedding_dim,
            hidden_dim=self.config.stem_hidden_dim,
            use_element_descriptors=self.config.use_element_descriptors,
            element_feature_mode=self.config.element_feature_mode,
        )
        self.stems = nn.ModuleDict(
            {
                "dielectric_slab": ScalarStem(
                    self.config.dielectric_feature_dim,
                    self.hidden_irreps,
                    self.config.stem_hidden_dim,
                ),
                "gate_slab": ScalarStem(
                    self.config.gate_feature_dim,
                    self.hidden_irreps,
                    self.config.stem_hidden_dim,
                ),
                "electrode": ScalarStem(
                    self.config.electrode_feature_dim,
                    self.hidden_irreps,
                    self.config.stem_hidden_dim,
                ),
            }
        )
        self.blocks = nn.ModuleList(
            [
                HeteroDeviceBlock(
                    self.hidden_irreps,
                    block_index=i,
                    sh_lmax=self.config.sh_lmax,
                    radial_basis=self.config.radial_basis,
                    egsa_heads=self.config.egsa_heads,
                    egsa_head_dim=self.config.egsa_head_dim,
                    egsa_dropout=self.config.egsa_dropout,
                    ffn_expansion=self.config.ffn_expansion,
                    layer_scale_init=self.config.egsa_layer_scale_init,
                )
                for i in range(self.config.num_blocks)
            ]
        )
        self.readout = TransportAxisReadout(self.hidden_irreps, self.config.readout)
        self.spectrum_head = SpectrumHead(
            self.config.readout.token_dim,
            out_channels=self.config.transmission_channels,
            energy_frequencies=self.config.energy_frequencies,
            energy_min_frequency=self.config.energy_min_frequency,
            energy_max_frequency=self.config.energy_max_frequency,
            energy_log_spacing=self.config.energy_log_spacing,
            hidden_dim=self.config.spectrum_hidden_dim,
        )
        default_energy = torch.linspace(
            self.config.default_energy_min,
            self.config.default_energy_max,
            self.config.default_energy_points,
        )
        self.register_buffer("default_energy_grid", default_energy)

    def encode_graph(self, batch: BatchedDeviceGraph) -> torch.Tensor:
        h = self.encode_nodes(batch)
        for block in self.blocks:
            h = block(h, batch.edge_index, batch.edge_vec, batch.batch)
        return self.readout(h, batch)

    def encode_behavior(self, batch: BatchedDeviceGraph) -> torch.Tensor:
        """Return the single behavior embedding used by operator-prior stages."""

        return self.encode_graph(batch)

    def forward(self, batch: BatchedDeviceGraph, energy_eV: torch.Tensor | None = None) -> torch.Tensor:
        graph_emb = self.encode_behavior(batch)
        if energy_eV is None:
            if batch.energy_eV is not None:
                energy_eV = batch.energy_eV
            else:
                energy_eV = self.default_energy_grid.unsqueeze(0).expand(batch.num_graphs, -1)
        return self.spectrum_head(graph_emb, energy_eV)

    def encode_nodes(self, batch: BatchedDeviceGraph) -> dict[str, torch.Tensor]:
        device = next(self.parameters()).device
        h = {
            "atom": self.atom_stem(
                batch.atomic_numbers.to(device),
                batch.x["atom"].to(device),
            )
        }
        for node_type in NODE_TYPES:
            if node_type == "atom":
                continue
            h[node_type] = self.stems[node_type](batch.x[node_type].to(device))
        return h


def make_device_encoder_config(name: str = "base") -> DeviceE3NNEncoderConfig:
    return DeviceE3NNEncoderConfig.from_preset(name)
