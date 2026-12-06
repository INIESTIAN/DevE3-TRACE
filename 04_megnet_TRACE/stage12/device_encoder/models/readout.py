from __future__ import annotations

from dataclasses import dataclass
from math import pi, sqrt

import torch
from e3nn import o3
from torch import nn
from torch.nn import functional as F

from device_encoder.graph.types import BatchedDeviceGraph
from device_encoder.models.irreps_utils import extract_scalars, scalar_indices
from device_encoder.models.layers import MLP


@dataclass(frozen=True)
class TransportReadoutConfig:
    dz_bin: float = 5.0
    bin_mode: str = "relative"
    num_relative_bins: int = 64
    token_dim: int = 192
    transformer_layers: int = 2
    transformer_heads: int = 4
    dropout: float = 0.05
    position_encoding: str = "relative_alibi"


class TransportAxisReadout(nn.Module):
    def __init__(self, hidden_irreps: o3.Irreps, config: TransportReadoutConfig) -> None:
        super().__init__()
        self.config = config
        if config.bin_mode not in {"relative", "absolute"}:
            raise ValueError(f"Unknown bin_mode: {config.bin_mode}")
        if config.position_encoding != "relative_alibi":
            raise ValueError(f"Unknown position_encoding: {config.position_encoding}")
        self.register_buffer("scalar_idx", scalar_indices(hidden_irreps), persistent=False)
        scalar_dim = int(self.scalar_idx.numel())
        self.bin_aux_dim = 8
        self.bin_proj = MLP([6 * scalar_dim + self.bin_aux_dim, config.token_dim, config.token_dim])
        self.electrode_proj = MLP([scalar_dim, config.token_dim, config.token_dim])
        self.position_proj = MLP([2, config.token_dim, config.token_dim])
        self.encoder = RelativePositionTransformer(
            token_dim=config.token_dim,
            num_heads=config.transformer_heads,
            num_layers=config.transformer_layers,
            dropout=config.dropout,
        )

    def forward(self, h: dict[str, torch.Tensor], batch_graph: BatchedDeviceGraph) -> torch.Tensor:
        scalar_h = {node_type: extract_scalars(value, self.scalar_idx) for node_type, value in h.items()}
        if self.config.bin_mode == "relative":
            return self._forward_relative_batched(scalar_h, batch_graph)
        return self._forward_loop(scalar_h, batch_graph)

    def _forward_loop(self, scalar_h: dict[str, torch.Tensor], batch_graph: BatchedDeviceGraph) -> torch.Tensor:
        token_lists: list[torch.Tensor] = []
        position_lists: list[torch.Tensor] = []
        for graph_id in range(batch_graph.num_graphs):
            tokens, positions = self._tokens_for_graph(graph_id, scalar_h, batch_graph)
            token_lists.append(tokens)
            position_lists.append(positions)

        max_tokens = max(int(t.shape[0]) for t in token_lists)
        token_dim = token_lists[0].shape[1]
        padded = token_lists[0].new_zeros((len(token_lists), max_tokens, token_dim))
        positions = token_lists[0].new_zeros((len(token_lists), max_tokens))
        mask = torch.zeros((len(token_lists), max_tokens), dtype=torch.bool, device=padded.device)
        for i, tokens in enumerate(token_lists):
            n = int(tokens.shape[0])
            padded[i, :n] = tokens
            positions[i, :n] = position_lists[i].to(padded.device)
            mask[i, :n] = True
        encoded = self.encoder(padded, positions, mask)
        denom = mask.sum(dim=1).clamp_min(1).unsqueeze(-1)
        return (encoded * mask.unsqueeze(-1)).sum(dim=1) / denom

    def _forward_relative_batched(
        self,
        scalar_h: dict[str, torch.Tensor],
        batch_graph: BatchedDeviceGraph,
    ) -> torch.Tensor:
        batch_size = batch_graph.num_graphs
        n_bins = max(1, int(self.config.num_relative_bins))
        scalar_dim = int(self.scalar_idx.numel())
        device = batch_graph.lattice.device
        dtype = scalar_h["atom"].dtype
        c_vec = batch_graph.lattice[:, 2].to(device=device, dtype=dtype)
        c_length = torch.linalg.norm(c_vec, dim=-1).clamp_min(1.0e-6)
        c_hat = c_vec / c_length.unsqueeze(-1)

        pooled_parts: list[torch.Tensor] = []
        occupancy_parts: list[torch.Tensor] = []
        flat_bins = batch_size * n_bins
        for node_type in ("atom", "gate_slab", "dielectric_slab"):
            values = scalar_h[node_type]
            node_batch = batch_graph.batch[node_type].to(device)
            sums = values.new_zeros((flat_bins, scalar_dim))
            counts = values.new_zeros((flat_bins,))
            if values.shape[0] > 0:
                positions = batch_graph.pos[node_type].to(device=device, dtype=dtype)
                node_c_hat = c_hat.index_select(0, node_batch)
                node_length = c_length.index_select(0, node_batch)
                relative = ((positions * node_c_hat).sum(dim=-1) / node_length).clamp(0.0, 1.0)
                bin_ids = torch.floor(relative * n_bins).long().clamp(max=n_bins - 1)
                flat_index = node_batch * n_bins + bin_ids
                sums.index_add_(0, flat_index, values)
                counts.index_add_(0, flat_index, torch.ones_like(relative))
            means = sums / counts.clamp_min(1.0).unsqueeze(-1)
            means = means.reshape(batch_size, n_bins, scalar_dim)
            sums = sums.reshape(batch_size, n_bins, scalar_dim)
            counts = counts.reshape(batch_size, n_bins)
            pooled_parts.extend([means, sums])
            occupancy_parts.extend([(counts > 0).to(dtype), torch.log1p(counts)])

        centers = (torch.arange(n_bins, device=device, dtype=dtype) + 0.5) / n_bins
        center_grid = centers.unsqueeze(0).expand(batch_size, -1)
        width_grid = (c_length / n_bins).unsqueeze(1).expand(-1, n_bins)
        aux = torch.stack([center_grid, width_grid, *occupancy_parts], dim=-1)
        bin_input = torch.cat([*pooled_parts, aux], dim=-1)
        bin_tokens = self.bin_proj(bin_input.reshape(flat_bins, -1)).reshape(batch_size, n_bins, -1)

        electrode_values = scalar_h["electrode"]
        electrode_batch = batch_graph.batch["electrode"].to(device)
        if electrode_values.shape[0] > 0:
            electrode_counts = torch.bincount(electrode_batch, minlength=batch_size)
            electrode_offsets = torch.cumsum(electrode_counts, dim=0) - electrode_counts
            source_index = electrode_offsets.clamp(max=electrode_values.shape[0] - 1)
            drain_index = (electrode_offsets + 1).clamp(max=electrode_values.shape[0] - 1)
            source_values = electrode_values.index_select(0, source_index)
            drain_values = electrode_values.index_select(0, drain_index)
            complete_pair = (electrode_counts >= 2).to(dtype).unsqueeze(-1)
            source_values = source_values * complete_pair
            drain_values = drain_values * complete_pair
        else:
            source_values = scalar_h["atom"].new_zeros((batch_size, scalar_dim))
            drain_values = scalar_h["atom"].new_zeros((batch_size, scalar_dim))
        source_token = self.electrode_proj(source_values).unsqueeze(1)
        drain_token = self.electrode_proj(drain_values).unsqueeze(1)

        tokens = torch.cat([source_token, bin_tokens, drain_token], dim=1)
        token_positions = torch.cat(
            [
                tokens.new_zeros((1,)),
                centers,
                tokens.new_ones((1,)),
            ]
        ).unsqueeze(0).expand(batch_size, -1)
        widths = tokens.new_zeros(token_positions.shape)
        widths[:, 1:-1] = width_grid
        tokens = tokens + self.position_proj(torch.stack([token_positions, widths], dim=-1))
        mask = torch.ones(token_positions.shape, dtype=torch.bool, device=device)
        encoded = self.encoder(tokens, token_positions, mask)
        return encoded.mean(dim=1)

    def _tokens_for_graph(
        self,
        graph_id: int,
        scalar_h: dict[str, torch.Tensor],
        batch_graph: BatchedDeviceGraph,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = batch_graph.lattice.device
        c_vec = batch_graph.lattice[graph_id, 2].to(device)
        c_length = torch.linalg.norm(c_vec).clamp_min(1.0e-6)
        c_hat = c_vec / c_length
        if self.config.bin_mode == "relative":
            n_bins = max(1, int(self.config.num_relative_bins))
        else:
            n_bins = max(1, int(torch.ceil(c_length.detach().cpu() / self.config.dz_bin).item()))
        scalar_dim = int(self.scalar_idx.numel())

        electrode_ids = torch.nonzero(batch_graph.batch["electrode"] == graph_id, as_tuple=False).flatten()
        if electrode_ids.numel() >= 2:
            source_token = self.electrode_proj(scalar_h["electrode"][electrode_ids[0]].unsqueeze(0))
            drain_token = self.electrode_proj(scalar_h["electrode"][electrode_ids[1]].unsqueeze(0))
        else:
            zero = scalar_h["atom"].new_zeros((1, scalar_dim))
            source_token = self.electrode_proj(zero)
            drain_token = self.electrode_proj(zero)

        bin_tokens = []
        for bin_id in range(n_bins):
            if self.config.bin_mode == "relative":
                start_rel = bin_id / n_bins
                end_rel = (bin_id + 1) / n_bins
                center_rel = scalar_h["atom"].new_tensor(0.5 * (start_rel + end_rel))
                start = c_length * start_rel
                end = c_length * end_rel
                bin_width_ang = c_length / n_bins
            else:
                start = scalar_h["atom"].new_tensor(bin_id * self.config.dz_bin)
                end = torch.minimum(
                    scalar_h["atom"].new_tensor((bin_id + 1) * self.config.dz_bin),
                    c_length + 1.0e-6,
                )
                bin_width_ang = (end - start).clamp_min(1.0e-6)
                center_rel = 0.5 * (start + end) / c_length
            pooled_parts = []
            occupancy_parts = []
            for node_type in ("atom", "gate_slab", "dielectric_slab"):
                ids = torch.nonzero(batch_graph.batch[node_type] == graph_id, as_tuple=False).flatten()
                if ids.numel() == 0:
                    pooled_parts.extend(
                        [
                            scalar_h["atom"].new_zeros((scalar_dim,)),
                            scalar_h["atom"].new_zeros((scalar_dim,)),
                        ]
                    )
                    occupancy_parts.extend([scalar_h["atom"].new_zeros(()), scalar_h["atom"].new_zeros(())])
                    continue
                pos = batch_graph.pos[node_type][ids].to(device)
                z_proj = torch.minimum((pos @ c_hat).clamp(min=0.0), c_length)
                inside = (z_proj >= start) & (z_proj < end)
                if bin_id == n_bins - 1:
                    inside = (z_proj >= start) & (z_proj <= end + 1.0e-6)
                selected = ids[inside]
                if selected.numel() == 0:
                    pooled_parts.extend(
                        [
                            scalar_h["atom"].new_zeros((scalar_dim,)),
                            scalar_h["atom"].new_zeros((scalar_dim,)),
                        ]
                    )
                    occupancy_parts.extend([scalar_h["atom"].new_zeros(()), scalar_h["atom"].new_zeros(())])
                    continue
                values = scalar_h[node_type][selected]
                pooled_parts.extend([values.mean(dim=0), values.sum(dim=0)])
                count = values.new_tensor(float(selected.numel()))
                occupancy_parts.extend([values.new_ones(()), torch.log1p(count)])
            aux = torch.stack([center_rel.to(scalar_h["atom"].dtype), bin_width_ang.to(scalar_h["atom"].dtype), *occupancy_parts])
            bin_tokens.append(self.bin_proj(torch.cat([torch.cat(pooled_parts), aux]).unsqueeze(0)))
        tokens = torch.cat([source_token, *bin_tokens, drain_token], dim=0)
        token_positions = torch.cat(
            [
                tokens.new_zeros((1,)),
                (torch.arange(n_bins, device=tokens.device, dtype=tokens.dtype) + 0.5) / n_bins,
                tokens.new_ones((1,)),
            ]
        )
        widths = tokens.new_zeros(token_positions.shape)
        widths[1:-1] = c_length.to(tokens.dtype) / n_bins
        tokens = tokens + self.position_proj(torch.stack([token_positions, widths], dim=-1))
        return tokens, token_positions


class FourierEnergyFeatures(nn.Module):
    def __init__(
        self,
        num_frequencies: int = 16,
        min_frequency: float = 1.0,
        max_frequency: float = 16.0,
        log_spacing: bool = True,
    ) -> None:
        super().__init__()
        if num_frequencies <= 0:
            frequencies = torch.empty((0,), dtype=torch.float32)
        elif log_spacing:
            frequencies = torch.logspace(
                torch.log10(torch.tensor(float(min_frequency))),
                torch.log10(torch.tensor(float(max_frequency))),
                num_frequencies,
            )
        else:
            frequencies = torch.linspace(float(min_frequency), float(max_frequency), num_frequencies)
        self.register_buffer("frequencies", frequencies)

    @property
    def out_dim(self) -> int:
        return 1 + 2 * int(self.frequencies.numel())

    def forward(self, energy_eV: torch.Tensor) -> torch.Tensor:
        e = energy_eV.unsqueeze(-1)
        phase = 2.0 * pi * e * self.frequencies.view(1, 1, -1)
        return torch.cat([e, torch.sin(phase), torch.cos(phase)], dim=-1)


class SpectrumHead(nn.Module):
    def __init__(
        self,
        graph_dim: int,
        *,
        out_channels: int = 1,
        energy_frequencies: int = 24,
        energy_min_frequency: float = 1.0,
        energy_max_frequency: float = 32.0,
        energy_log_spacing: bool = True,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.energy_features = FourierEnergyFeatures(
            num_frequencies=energy_frequencies,
            min_frequency=energy_min_frequency,
            max_frequency=energy_max_frequency,
            log_spacing=energy_log_spacing,
        )
        self.head = MLP([graph_dim + self.energy_features.out_dim, hidden_dim, hidden_dim, out_channels])

    def forward(self, graph_emb: torch.Tensor, energy_eV: torch.Tensor) -> torch.Tensor:
        energy_feat = self.energy_features(energy_eV.to(graph_emb.device))
        graph_feat = graph_emb.unsqueeze(1).expand(-1, energy_feat.shape[1], -1)
        return self.head(torch.cat([graph_feat, energy_feat], dim=-1))


class RelativePositionTransformer(nn.Module):
    def __init__(self, *, token_dim: int, num_heads: int, num_layers: int, dropout: float) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                RelativePositionTransformerLayer(
                    token_dim=token_dim,
                    num_heads=num_heads,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(self, x: torch.Tensor, positions: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, positions, valid_mask)
        return x


class RelativePositionTransformerLayer(nn.Module):
    def __init__(self, *, token_dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        if token_dim % num_heads != 0:
            raise ValueError("token_dim must be divisible by num_heads")
        self.token_dim = token_dim
        self.num_heads = num_heads
        self.head_dim = token_dim // num_heads
        self.qkv = nn.Linear(token_dim, 3 * token_dim)
        self.out = nn.Linear(token_dim, token_dim)
        self.norm1 = nn.LayerNorm(token_dim)
        self.norm2 = nn.LayerNorm(token_dim)
        self.dropout = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.Linear(token_dim, 4 * token_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * token_dim, token_dim),
        )
        slopes = torch.linspace(1.0, 0.25, num_heads)
        self.register_buffer("alibi_slopes", slopes, persistent=False)

    def forward(self, x: torch.Tensor, positions: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        residual = x
        y = self.norm1(x)
        batch, tokens, _ = y.shape
        qkv = self.qkv(y).view(batch, tokens, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        distance = torch.abs(positions.unsqueeze(-1) - positions.unsqueeze(-2))
        bias = -self.alibi_slopes.view(1, self.num_heads, 1, 1) * distance.unsqueeze(1)
        attention_bias = bias.masked_fill(~valid_mask[:, None, None, :], torch.finfo(q.dtype).min).to(q.dtype)
        if hasattr(F, "scaled_dot_product_attention"):
            attended = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attention_bias,
                dropout_p=self.dropout.p if self.training else 0.0,
                is_causal=False,
            )
        else:
            logits = q @ k.transpose(-2, -1) / sqrt(self.head_dim)
            attn = F.softmax(logits + attention_bias, dim=-1)
            attended = self.dropout(attn) @ v
        update = attended.transpose(1, 2).contiguous().view(batch, tokens, self.token_dim)
        x = residual + self.dropout(self.out(update))
        x = x + self.dropout(self.ffn(self.norm2(x)))
        return x
