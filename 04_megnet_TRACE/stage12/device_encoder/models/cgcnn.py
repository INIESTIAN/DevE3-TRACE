from __future__ import annotations

from dataclasses import dataclass
from math import pi

import torch
from torch import nn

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


class MEGNetBlock(nn.Module):
    """MEGNet-style edge/node/global update block for homogeneous device graphs."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.residual_scale = 0.1
        self.edge_mlp = nn.Sequential(
            nn.Linear(4 * hidden_dim, 2 * hidden_dim),
            nn.SiLU(),
            nn.Linear(2 * hidden_dim, hidden_dim),
        )
        self.edge_norm = nn.LayerNorm(hidden_dim)
        self.node_mlp = nn.Sequential(
            nn.Linear(3 * hidden_dim, 2 * hidden_dim),
            nn.SiLU(),
            nn.Linear(2 * hidden_dim, hidden_dim),
        )
        self.node_norm = nn.LayerNorm(hidden_dim)
        self.global_mlp = nn.Sequential(
            nn.Linear(3 * hidden_dim, 2 * hidden_dim),
            nn.SiLU(),
            nn.Linear(2 * hidden_dim, hidden_dim),
        )
        self.global_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_h: torch.Tensor,
        node_batch: torch.Tensor,
        edge_batch: torch.Tensor,
        graph_h: torch.Tensor,
        num_graphs: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out_dtype = x.dtype
        edge_dtype = edge_h.dtype
        graph_dtype = graph_h.dtype
        with torch.amp.autocast(x.device.type, enabled=False):
            x = x.float()
            edge_h = edge_h.float()
            graph_h = graph_h.float()
            if edge_index.numel():
                src, dst = edge_index
                edge_update = self.edge_mlp(
                    torch.cat(
                        [
                            x.index_select(0, src),
                            x.index_select(0, dst),
                            edge_h,
                            graph_h.index_select(0, edge_batch),
                        ],
                        dim=-1,
                    )
                )
                edge_h = self.edge_norm(edge_h + self.residual_scale * edge_update)
                agg = x.new_zeros(x.shape)
                agg.index_add_(0, dst, edge_h)
                degree = (
                    torch.bincount(dst, minlength=x.shape[0])
                    .to(x.dtype)
                    .clamp_min(1.0)
                    .unsqueeze(-1)
                )
                msg = agg / degree
            else:
                msg = x.new_zeros(x.shape)
            node_update = self.node_mlp(
                torch.cat([x, msg, graph_h.index_select(0, node_batch)], dim=-1)
            )
            x = self.node_norm(x + self.residual_scale * node_update)
            node_mean = _global_mean_pool(x, node_batch, num_graphs)
            edge_mean = (
                _global_mean_pool(edge_h, edge_batch, num_graphs)
                if edge_h.numel()
                else graph_h.new_zeros(graph_h.shape)
            )
            graph_update = self.global_mlp(
                torch.cat([graph_h, node_mean, edge_mean], dim=-1)
            )
            graph_h = self.global_norm(graph_h + self.residual_scale * graph_update)
        return x.to(out_dtype), edge_h.to(edge_dtype), graph_h.to(graph_dtype)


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


class DeviceMEGNet(nn.Module):
    """MEGNet-style baseline on the same homogenized full-device graph."""

    encoder_kind = "megnet"
    readout_kind = "global_state_pool"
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
        self.edge_proj = nn.Sequential(
            nn.Linear(edge_dim, self.config.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.config.hidden_dim, self.config.hidden_dim),
        )
        self.global_proj = nn.Sequential(
            nn.Linear(self.config.structure_feature_dim, self.config.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.config.hidden_dim, self.config.hidden_dim),
        )
        self.layers = nn.ModuleList(
            [MEGNetBlock(self.config.hidden_dim) for _ in range(self.config.num_layers)]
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
        node_x, node_batch, offsets = _homogeneous_nodes(self, batch)
        edge_index, edge_attr, _ = _homogeneous_edges_with_vectors(
            self, batch, offsets, node_x.device
        )
        edge_h = self.edge_proj(edge_attr)
        edge_batch = (
            node_batch.index_select(0, edge_index[1])
            if edge_index.numel()
            else node_batch.new_empty((0,))
        )
        graph_h = self.global_proj(_structure_features(batch).to(node_x.device))
        h = node_x
        for layer in self.layers:
            h, edge_h, graph_h = layer(
                h, edge_index, edge_h, node_batch, edge_batch, graph_h, batch.num_graphs
            )
        graph_emb = self.graph_proj(
            torch.cat(
                [graph_h, _global_mean_pool(h, node_batch, batch.num_graphs)], dim=-1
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


def _homogeneous_nodes(
    model: nn.Module, batch: BatchedDeviceGraph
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
            x = torch.cat([model.element_embedding(z), x], dim=-1)
        projected = model.node_projs[node_type](x)
        type_one_hot = projected.new_zeros((projected.shape[0], len(NODE_TYPES)))
        if projected.shape[0]:
            type_one_hot[:, type_id] = 1.0
        pieces.append(model.type_fuse(torch.cat([projected, type_one_hot], dim=-1)))
        batch_pieces.append(batch.batch[node_type].to(device))
        offset += int(projected.shape[0])
    return torch.cat(pieces, dim=0), torch.cat(batch_pieces, dim=0), offsets


def _homogeneous_edges_with_vectors(
    model: nn.Module,
    batch: BatchedDeviceGraph,
    offsets: dict[str, int],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    edge_indices: list[torch.Tensor] = []
    edge_attrs: list[torch.Tensor] = []
    edge_vecs: list[torch.Tensor] = []
    for type_id, edge_type in enumerate(EDGE_TYPES):
        src_type, _, dst_type = edge_type
        ei = batch.edge_index[edge_type].to(device)
        if ei.numel() == 0:
            continue
        adjusted = ei.clone()
        adjusted[0] += offsets[src_type]
        adjusted[1] += offsets[dst_type]
        if edge_type in _GEOMETRIC_EDGE_TYPES:
            vec = batch.edge_vec[edge_type].to(device)
            edge_len = torch.linalg.norm(vec, dim=-1)
        else:
            vec = torch.zeros((ei.shape[1], 3), dtype=torch.float32, device=device)
            edge_len = torch.zeros((ei.shape[1],), dtype=torch.float32, device=device)
        radial = model.radial(edge_len)
        edge_type_one_hot = radial.new_zeros((radial.shape[0], len(EDGE_TYPES)))
        edge_type_one_hot[:, type_id] = 1.0
        edge_indices.append(adjusted)
        edge_attrs.append(torch.cat([radial, edge_type_one_hot], dim=-1))
        edge_vecs.append(vec)
    edge_dim = model.config.radial_basis + len(EDGE_TYPES)
    if not edge_indices:
        return (
            torch.empty((2, 0), dtype=torch.long, device=device),
            torch.empty((0, edge_dim), dtype=torch.float32, device=device),
            torch.empty((0, 3), dtype=torch.float32, device=device),
        )
    return (
        torch.cat(edge_indices, dim=1),
        torch.cat(edge_attrs, dim=0),
        torch.cat(edge_vecs, dim=0),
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


def _structure_features(batch: BatchedDeviceGraph) -> torch.Tensor:
    device = batch.lattice.device
    dtype = torch.float32
    lattice_lengths = torch.linalg.norm(batch.lattice.to(device), dim=-1)
    a_len = lattice_lengths[:, 0]
    b_len = lattice_lengths[:, 1]
    c_len = lattice_lengths[:, 2]
    atom_count = _counts(batch.batch["atom"].to(device), batch.num_graphs, dtype)
    dielectric_count = _counts(
        batch.batch["dielectric_slab"].to(device), batch.num_graphs, dtype
    )
    gate_count = _counts(batch.batch["gate_slab"].to(device), batch.num_graphs, dtype)

    dielectric_x = batch.x["dielectric_slab"].to(device)
    dielectric_batch = batch.batch["dielectric_slab"].to(device)
    dielectric_mean = _safe_feature_mean(
        dielectric_x, dielectric_batch, batch.num_graphs, 4
    )
    eot_min, eot_max = _safe_min_max(
        dielectric_x[:, 0] if dielectric_x.shape[1] else dielectric_x.new_empty((0,)),
        dielectric_batch,
        batch.num_graphs,
    )

    gate_x = batch.x["gate_slab"].to(device)
    gate_batch = batch.batch["gate_slab"].to(device)
    gate_dz_mean = _safe_feature_mean(
        gate_x[:, :1] if gate_x.shape[1] else gate_x.new_empty((0, 1)),
        gate_batch,
        batch.num_graphs,
        1,
    )
    gate_dz_sum = _global_sum_pool(
        gate_x[:, :1] if gate_x.shape[1] else gate_x.new_empty((0, 1)),
        gate_batch,
        batch.num_graphs,
    )

    electrode_x = batch.x["electrode"].to(device)
    electrode_batch = batch.batch["electrode"].to(device)
    electrode_qacc = _safe_electrode_qacc(
        electrode_x, electrode_batch, batch.num_graphs
    )

    atom_x = batch.x["atom"].to(device)
    atom_doped = (
        _global_mean_pool(
            atom_x[:, 3:4], batch.batch["atom"].to(device), batch.num_graphs
        )
        if atom_x.shape[1] >= 4
        else atom_x.new_zeros((batch.num_graphs, 1))
    )
    atom_log_q = (
        _global_mean_pool(
            atom_x[:, 4:5], batch.batch["atom"].to(device), batch.num_graphs
        )
        if atom_x.shape[1] >= 5
        else atom_x.new_zeros((batch.num_graphs, 1))
    )

    return torch.cat(
        [
            a_len.unsqueeze(-1),
            b_len.unsqueeze(-1),
            c_len.unsqueeze(-1),
            (c_len / a_len.clamp_min(1.0e-6)).unsqueeze(-1),
            torch.log1p(c_len).unsqueeze(-1),
            torch.log1p(atom_count).unsqueeze(-1),
            torch.log1p(dielectric_count).unsqueeze(-1),
            torch.log1p(gate_count).unsqueeze(-1),
            dielectric_mean,
            eot_min.unsqueeze(-1),
            eot_max.unsqueeze(-1),
            gate_dz_mean,
            gate_dz_sum,
            electrode_qacc,
            atom_doped,
            atom_log_q,
        ],
        dim=-1,
    )


def _safe_electrode_qacc(
    electrode_x: torch.Tensor, electrode_batch: torch.Tensor, num_graphs: int
) -> torch.Tensor:
    out = electrode_x.new_zeros((num_graphs, 2))
    if electrode_x.numel() == 0 or electrode_x.shape[1] < 4:
        return out
    for graph_id in range(num_graphs):
        ids = torch.nonzero(electrode_batch == graph_id, as_tuple=False).flatten()
        if ids.numel() == 0:
            continue
        local = electrode_x.index_select(0, ids)
        source_mask = local[:, 0] >= local[:, 1]
        drain_mask = local[:, 1] > local[:, 0]
        if source_mask.any():
            out[graph_id, 0] = local[source_mask, 3].mean()
        if drain_mask.any():
            out[graph_id, 1] = local[drain_mask, 3].mean()
    return out


def _safe_feature_mean(
    x: torch.Tensor, batch: torch.Tensor, num_graphs: int, width: int
) -> torch.Tensor:
    if x.numel() == 0:
        return x.new_zeros((num_graphs, width))
    return _global_mean_pool(x, batch, num_graphs)


def _safe_min_max(
    x: torch.Tensor, batch: torch.Tensor, num_graphs: int
) -> tuple[torch.Tensor, torch.Tensor]:
    mins = x.new_zeros((num_graphs,))
    maxs = x.new_zeros((num_graphs,))
    if x.numel() == 0:
        return mins, maxs
    for graph_id in range(num_graphs):
        values = x[batch == graph_id]
        if values.numel():
            mins[graph_id] = values.min()
            maxs[graph_id] = values.max()
    return mins, maxs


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
