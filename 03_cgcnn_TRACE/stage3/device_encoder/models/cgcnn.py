from __future__ import annotations

from dataclasses import dataclass
from math import pi

import torch
from torch import nn
from torch.nn import functional as F

from device_encoder.graph.types import (
    EDGE_TYPES,
    NODE_TYPES,
    BatchedDeviceGraph,
    EdgeType,
)
from device_encoder.models.readout import SpectrumHead


@dataclass(frozen=True)
class CGCNNEncoderConfig:
    atom_feature_dim: int = 6
    dielectric_feature_dim: int = 4
    gate_feature_dim: int = 2
    electrode_feature_dim: int = 4
    hidden_dim: int = 192
    element_embedding_dim: int = 48
    node_type_embedding_dim: int = len(NODE_TYPES)
    radial_basis: int = 24
    cutoff: float = 6.0
    num_layers: int = 4
    structure_feature_dim: int = 20
    structure_hidden_dim: int = 96
    use_bias_film: bool = True
    transmission_channels: int = 1
    energy_frequencies: int = 24
    energy_min_frequency: float = 1.0
    energy_max_frequency: float = 32.0
    energy_log_spacing: bool = True
    spectrum_hidden_dim: int = 256
    line_graph_max_pairs_per_node: int = 32
    default_energy_min: float = -1.0
    default_energy_max: float = 1.0
    default_energy_points: int = 200

    @classmethod
    def from_preset(cls, name: str) -> "CGCNNEncoderConfig":
        key = name.lower()
        if key == "lite":
            return cls(
                hidden_dim=128,
                element_embedding_dim=32,
                radial_basis=16,
                num_layers=3,
                spectrum_hidden_dim=192,
            )
        if key == "base":
            return cls()
        if key == "large":
            return cls(
                hidden_dim=256,
                element_embedding_dim=64,
                radial_basis=32,
                num_layers=6,
                spectrum_hidden_dim=384,
            )
        raise ValueError(f"Unknown CGCNN preset: {name}")


class GaussianDistanceExpansion(nn.Module):
    def __init__(self, cutoff: float, num_basis: int) -> None:
        super().__init__()
        self.cutoff = float(cutoff)
        self.gamma = float(num_basis**2 / max(cutoff, 1.0e-6) ** 2)
        self.register_buffer("centers", torch.linspace(0.0, cutoff, num_basis))

    def forward(self, edge_len: torch.Tensor) -> torch.Tensor:
        d = edge_len.view(-1, 1).clamp_min(0.0)
        basis = torch.exp(-self.gamma * (d - self.centers.view(1, -1)) ** 2)
        envelope = 0.5 * (torch.cos(torch.clamp(d / self.cutoff, max=1.0) * pi) + 1.0)
        return basis * envelope


class ScalarCGCNNLayer(nn.Module):
    """Scalar CGCNN-style gated convolution with residual normalization."""

    def __init__(self, hidden_dim: int, edge_dim: int) -> None:
        super().__init__()
        self.message = nn.Linear(2 * hidden_dim + edge_dim, 2 * hidden_dim)
        self.norm_msg = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, 2 * hidden_dim),
            nn.SiLU(),
            nn.Linear(2 * hidden_dim, hidden_dim),
        )
        self.norm_ffn = nn.LayerNorm(hidden_dim)

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor
    ) -> torch.Tensor:
        if edge_index.numel() == 0:
            return self.norm_ffn(x + self.ffn(x))
        src, dst = edge_index
        pair = torch.cat(
            [x.index_select(0, src), x.index_select(0, dst), edge_attr], dim=-1
        )
        gate, core = self.message(pair).chunk(2, dim=-1)
        msg = (torch.sigmoid(gate) * F.softplus(core)).to(x.dtype)
        agg = x.new_zeros(x.shape)
        agg.index_add_(0, dst, msg)
        degree = (
            torch.bincount(dst, minlength=x.shape[0])
            .to(x.dtype)
            .clamp_min(1.0)
            .unsqueeze(-1)
        )
        x = self.norm_msg(x + agg / degree)
        return self.norm_ffn(x + self.ffn(x))


class BiasFiLM(nn.Module):
    def __init__(self, graph_dim: int, hidden_dim: int | None = None) -> None:
        super().__init__()
        hidden = hidden_dim or max(32, graph_dim // 2)
        self.net = nn.Sequential(
            nn.Linear(2, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2 * graph_dim),
        )
        # Start as an exact identity transform so staged training does not
        # expose the encoder to a fixed, randomly distorted representation.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, graph_emb: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.net(bias.to(graph_emb.device)).chunk(2, dim=-1)
        return graph_emb * (1.0 + torch.tanh(gamma)) + beta


class DeviceAdaptedCGCNN(nn.Module):
    """Homogenized full-device CGCNN baseline with ordinary global pooling."""

    encoder_kind = "device_adapted_cgcnn"
    readout_kind = "global_mean_pool"
    forbidden_modules = ("e3nn", "EGSA", "TransportAxisReadout")

    def __init__(self, config: CGCNNEncoderConfig | None = None) -> None:
        super().__init__()
        self.config = config or CGCNNEncoderConfig()
        self.element_embedding = nn.Embedding(119, self.config.element_embedding_dim)
        type_hidden = self.config.hidden_dim - self.config.node_type_embedding_dim
        if type_hidden <= 0:
            raise ValueError("hidden_dim must be larger than node_type_embedding_dim")
        self.node_projs = nn.ModuleDict(
            {
                "atom": _node_projector(
                    self.config.element_embedding_dim + self.config.atom_feature_dim,
                    type_hidden,
                ),
                "dielectric_slab": _node_projector(
                    self.config.dielectric_feature_dim, type_hidden
                ),
                "gate_slab": _node_projector(self.config.gate_feature_dim, type_hidden),
                "electrode": _node_projector(
                    self.config.electrode_feature_dim, type_hidden
                ),
            }
        )
        self.type_fuse = nn.Sequential(
            nn.Linear(self.config.hidden_dim, self.config.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.config.hidden_dim, self.config.hidden_dim),
        )
        self.radial = GaussianDistanceExpansion(
            self.config.cutoff, self.config.radial_basis
        )
        edge_dim = self.config.radial_basis + len(EDGE_TYPES)
        self.layers = nn.ModuleList(
            [
                ScalarCGCNNLayer(self.config.hidden_dim, edge_dim)
                for _ in range(self.config.num_layers)
            ]
        )
        self.graph_proj = nn.Sequential(
            nn.Linear(2 * self.config.hidden_dim, self.config.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.config.hidden_dim, self.config.hidden_dim),
        )
        self.bias_film = (
            BiasFiLM(self.config.hidden_dim) if self.config.use_bias_film else None
        )
        self.spectrum_head = _make_spectrum_head(self.config, self.config.hidden_dim)
        self.register_buffer(
            "default_energy_grid",
            torch.linspace(
                self.config.default_energy_min,
                self.config.default_energy_max,
                self.config.default_energy_points,
            ),
        )

    def encode_behavior(self, batch: BatchedDeviceGraph) -> torch.Tensor:
        node_x, node_batch, offsets = self._homogeneous_nodes(batch)
        edge_index, edge_attr = self._homogeneous_edges(batch, offsets, node_x.device)
        h = node_x
        for layer in self.layers:
            h = layer(h, edge_index, edge_attr)
        mean_pool = _global_mean_pool(h, node_batch, batch.num_graphs)
        sum_pool = _global_sum_pool(h, node_batch, batch.num_graphs)
        graph_emb = self.graph_proj(
            torch.cat(
                [
                    mean_pool,
                    sum_pool
                    / torch.sqrt(_node_counts(node_batch, batch.num_graphs, h.dtype)),
                ],
                dim=-1,
            )
        )
        if self.bias_film is not None:
            graph_emb = self.bias_film(graph_emb, extract_bias_features(batch))
        return graph_emb

    def forward(
        self, batch: BatchedDeviceGraph, energy_eV: torch.Tensor | None = None
    ) -> torch.Tensor:
        graph_emb = self.encode_behavior(batch)
        if energy_eV is None:
            energy_eV = _default_energy(batch, self.default_energy_grid)
        return self.spectrum_head(graph_emb, energy_eV)

    def _homogeneous_nodes(
        self, batch: BatchedDeviceGraph
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, int]]:
        pieces: list[torch.Tensor] = []
        batch_pieces: list[torch.Tensor] = []
        offsets: dict[str, int] = {}
        offset = 0
        device = batch.lattice.device
        for type_id, node_type in enumerate(NODE_TYPES):
            offsets[node_type] = offset
            x = _sanitized_node_features(batch, node_type).to(device)
            if node_type == "atom":
                z = batch.atomic_numbers.to(device).clamp(min=0, max=118)
                x = torch.cat([self.element_embedding(z), x], dim=-1)
            projected = self.node_projs[node_type](x)
            type_one_hot = projected.new_zeros((projected.shape[0], len(NODE_TYPES)))
            if projected.shape[0]:
                type_one_hot[:, type_id] = 1.0
            pieces.append(self.type_fuse(torch.cat([projected, type_one_hot], dim=-1)))
            batch_pieces.append(batch.batch[node_type].to(device))
            offset += int(projected.shape[0])
        return torch.cat(pieces, dim=0), torch.cat(batch_pieces, dim=0), offsets

    def _homogeneous_edges(
        self,
        batch: BatchedDeviceGraph,
        offsets: dict[str, int],
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        edge_indices: list[torch.Tensor] = []
        edge_attrs: list[torch.Tensor] = []
        for type_id, edge_type in enumerate(EDGE_TYPES):
            src_type, _, dst_type = edge_type
            ei = batch.edge_index[edge_type].to(device)
            if ei.numel() == 0:
                continue
            adjusted = ei.clone()
            adjusted[0] += offsets[src_type]
            adjusted[1] += offsets[dst_type]
            if edge_type in _GEOMETRIC_EDGE_TYPES:
                edge_len = torch.linalg.norm(
                    batch.edge_vec[edge_type].to(device), dim=-1
                )
            else:
                edge_len = torch.zeros(
                    (ei.shape[1],), dtype=torch.float32, device=device
                )
            radial = self.radial(edge_len)
            edge_type_one_hot = radial.new_zeros((radial.shape[0], len(EDGE_TYPES)))
            edge_type_one_hot[:, type_id] = 1.0
            edge_indices.append(adjusted)
            edge_attrs.append(torch.cat([radial, edge_type_one_hot], dim=-1))
        if not edge_indices:
            return (
                torch.empty((2, 0), dtype=torch.long, device=device),
                torch.empty(
                    (0, self.config.radial_basis + len(EDGE_TYPES)),
                    dtype=torch.float32,
                    device=device,
                ),
            )
        return torch.cat(edge_indices, dim=1), torch.cat(edge_attrs, dim=0)


def extract_bias_features(batch: BatchedDeviceGraph) -> torch.Tensor:
    """Return per-graph [Vgs, Vds] from existing graph tensors without modifying them."""

    device = batch.lattice.device
    out = torch.zeros((batch.num_graphs, 2), dtype=torch.float32, device=device)
    gate_x = batch.x["gate_slab"].to(device)
    if gate_x.numel() and gate_x.shape[1] >= 2:
        out[:, 0] = _global_mean_pool(
            gate_x[:, 1:2], batch.batch["gate_slab"].to(device), batch.num_graphs
        ).squeeze(-1)
    electrode_x = batch.x["electrode"].to(device)
    if electrode_x.numel() and electrode_x.shape[1] >= 3:
        electrode_batch = batch.batch["electrode"].to(device)
        for graph_id in range(batch.num_graphs):
            ids = torch.nonzero(electrode_batch == graph_id, as_tuple=False).flatten()
            if ids.numel() == 0:
                continue
            local = electrode_x.index_select(0, ids)
            source_mask = local[:, 0] >= local[:, 1]
            drain_mask = local[:, 1] > local[:, 0]
            source = (
                local[source_mask, 2].mean() if source_mask.any() else local[:, 2].min()
            )
            drain = (
                local[drain_mask, 2].mean() if drain_mask.any() else local[:, 2].max()
            )
            out[graph_id, 1] = drain - source
    return out


def _make_spectrum_head(config: CGCNNEncoderConfig, graph_dim: int) -> SpectrumHead:
    return SpectrumHead(
        graph_dim,
        out_channels=config.transmission_channels,
        energy_frequencies=config.energy_frequencies,
        energy_min_frequency=config.energy_min_frequency,
        energy_max_frequency=config.energy_max_frequency,
        energy_log_spacing=config.energy_log_spacing,
        hidden_dim=config.spectrum_hidden_dim,
    )


def _node_projector(in_dim: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, out_dim), nn.SiLU(), nn.Linear(out_dim, out_dim)
    )


def _default_energy(
    batch: BatchedDeviceGraph, default_energy_grid: torch.Tensor
) -> torch.Tensor:
    if batch.energy_eV is not None:
        return batch.energy_eV
    return default_energy_grid.unsqueeze(0).expand(batch.num_graphs, -1)


def _atom_features_without_vds(batch: BatchedDeviceGraph) -> torch.Tensor:
    atom_x = batch.x["atom"]
    if atom_x.shape[1] < 6:
        raise ValueError(
            f"Expected atom features to have at least 6 columns, got {atom_x.shape[1]}"
        )
    return atom_x[:, :6]


def _sanitized_node_features(batch: BatchedDeviceGraph, node_type: str) -> torch.Tensor:
    x = batch.x[node_type]
    if node_type == "atom":
        return _atom_features_without_vds(batch)
    if node_type == "gate_slab" and x.shape[1] >= 2:
        x = x.clone()
        x[:, 1] = 0.0
        return x
    if node_type == "electrode" and x.shape[1] >= 3:
        x = x.clone()
        x[:, 2] = 0.0
        return x
    return x


def _global_mean_pool(
    x: torch.Tensor, batch: torch.Tensor, num_graphs: int
) -> torch.Tensor:
    if x.numel() == 0:
        return x.new_zeros((num_graphs, x.shape[-1]))
    summed = _global_sum_pool(x, batch, num_graphs)
    count = _node_counts(batch, num_graphs, x.dtype)
    return summed / count


def _global_sum_pool(
    x: torch.Tensor, batch: torch.Tensor, num_graphs: int
) -> torch.Tensor:
    out = x.new_zeros((num_graphs, x.shape[-1]))
    if x.numel():
        out.index_add_(0, batch, x)
    return out


def _node_counts(
    batch: torch.Tensor, num_graphs: int, dtype: torch.dtype
) -> torch.Tensor:
    return _counts(batch, num_graphs, dtype).clamp_min(1.0).unsqueeze(-1)


def _counts(batch: torch.Tensor, num_graphs: int, dtype: torch.dtype) -> torch.Tensor:
    if batch.numel() == 0:
        return torch.zeros((num_graphs,), dtype=dtype, device=batch.device)
    return torch.bincount(batch, minlength=num_graphs).to(dtype=dtype)


_GEOMETRIC_EDGE_TYPES: set[EdgeType] = {
    ("atom", "atom_pbc", "atom"),
    ("atom", "to_dielectric", "dielectric_slab"),
    ("dielectric_slab", "to_atom", "atom"),
    ("electrode", "to_atom", "atom"),
    ("atom", "to_electrode", "electrode"),
}
