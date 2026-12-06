from __future__ import annotations

from math import sqrt

import torch
from e3nn import o3
from e3nn.nn import BatchNorm, Gate
from torch import nn
from torch.nn import functional as F

from device_encoder.graph.types import EDGE_TYPES, NODE_TYPES, EdgeType
from device_encoder.models.element_descriptors import DESCRIPTOR_DIM, build_element_descriptor_table
from device_encoder.models.irreps_utils import (
    embed_scalars_as_irreps,
    extract_scalars,
    non_scalar_irreps,
    scalar_indices,
    scalar_irreps,
)


class MLP(nn.Module):
    def __init__(self, dims: list[int], activation: nn.Module | None = None) -> None:
        super().__init__()
        if len(dims) < 2:
            raise ValueError("MLP needs at least input and output dimensions")
        activation = activation or nn.SiLU()
        layers: list[nn.Module] = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(activation)
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GaussianRadialBasis(nn.Module):
    def __init__(self, cutoff: float, num_basis: int) -> None:
        super().__init__()
        centers = torch.linspace(0.0, cutoff, num_basis)
        self.register_buffer("centers", centers)
        self.gamma = float(num_basis**2 / max(cutoff, 1.0e-6) ** 2)
        self.cutoff = float(cutoff)

    def forward(self, edge_len: torch.Tensor) -> torch.Tensor:
        d = edge_len.view(-1, 1)
        basis = torch.exp(-self.gamma * (d - self.centers.view(1, -1)) ** 2)
        envelope = 0.5 * (torch.cos(torch.clamp(d / self.cutoff, max=1.0) * torch.pi) + 1.0)
        return basis * envelope


class ScalarStem(nn.Module):
    def __init__(self, in_dim: int, irreps: o3.Irreps, hidden_dim: int = 128) -> None:
        super().__init__()
        self.irreps = irreps
        self.register_buffer("scalar_idx", scalar_indices(irreps), persistent=False)
        scalar_dim = int(self.scalar_idx.numel())
        self.mlp = MLP([in_dim, hidden_dim, scalar_dim])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scalars = self.mlp(x)
        return embed_scalars_as_irreps(scalars, self.irreps, self.scalar_idx)


class AtomStem(nn.Module):
    def __init__(
        self,
        atom_feature_dim: int,
        irreps: o3.Irreps,
        element_dim: int = 32,
        hidden_dim: int = 128,
        use_element_descriptors: bool = True,
        element_feature_mode: str = "embedding_plus_descriptors",
    ) -> None:
        super().__init__()
        if element_feature_mode not in {"embedding_only", "descriptors_only", "embedding_plus_descriptors"}:
            raise ValueError(f"Unknown element_feature_mode: {element_feature_mode}")
        self.use_embedding = element_feature_mode in {"embedding_only", "embedding_plus_descriptors"}
        self.use_descriptors = use_element_descriptors and element_feature_mode in {
            "descriptors_only",
            "embedding_plus_descriptors",
        }
        self.embedding = nn.Embedding(119, element_dim) if self.use_embedding else None
        self.register_buffer("descriptor_table", build_element_descriptor_table(), persistent=False)
        element_in_dim = (element_dim if self.use_embedding else 0) + (DESCRIPTOR_DIM if self.use_descriptors else 0)
        self.stem = ScalarStem(atom_feature_dim + element_in_dim, irreps, hidden_dim)

    def forward(self, atomic_numbers: torch.Tensor, atom_x: torch.Tensor) -> torch.Tensor:
        z = atomic_numbers.clamp(min=0, max=118)
        pieces = []
        if self.embedding is not None:
            pieces.append(self.embedding(z))
        if self.use_descriptors:
            pieces.append(self.descriptor_table.to(atom_x.device).index_select(0, z.to(atom_x.device)))
        pieces.append(atom_x)
        return self.stem(torch.cat(pieces, dim=-1))


class HeteroEquivariantNorm(nn.Module):
    def __init__(self, irreps: o3.Irreps) -> None:
        super().__init__()
        self.norms = nn.ModuleDict({node_type: BatchNorm(irreps, normalization="component") for node_type in NODE_TYPES})

    def forward(self, h: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        out = {}
        for node_type, value in h.items():
            out[node_type] = value if value.shape[0] == 0 else self.norms[node_type](value)
        return out


class LocalRelationE3NNConv(nn.Module):
    def __init__(
        self,
        hidden_irreps: o3.Irreps,
        *,
        sh_lmax: int = 2,
        radial_basis: int = 16,
        radial_hidden: int = 64,
        cutoff: float = 8.0,
        electrostatic_cutoff: float = 64.0,
    ) -> None:
        super().__init__()
        self.hidden_irreps = hidden_irreps
        self.sh_irreps = o3.Irreps.spherical_harmonics(sh_lmax)
        self.tps = nn.ModuleDict()
        self.radials = nn.ModuleDict()
        self.relation_out = nn.ModuleDict()
        self.scalar_relations = nn.ModuleDict()
        for edge_type in EDGE_TYPES:
            key = _edge_key(edge_type)
            if edge_type in _SCALAR_ELECTROSTATIC_EDGE_TYPES:
                self.scalar_relations[key] = ScalarElectrostaticRelation(
                    hidden_irreps,
                    radial_basis=radial_basis,
                    cutoff=electrostatic_cutoff,
                )
                continue
            tp = o3.FullyConnectedTensorProduct(
                hidden_irreps,
                self.sh_irreps,
                hidden_irreps,
                shared_weights=False,
            )
            self.tps[key] = tp
            self.radials[key] = nn.Sequential(
                GaussianRadialBasis(cutoff=cutoff, num_basis=radial_basis),
                MLP([radial_basis, radial_hidden, tp.weight_numel]),
            )
            self.relation_out[key] = o3.Linear(hidden_irreps, hidden_irreps)

    def forward(
        self,
        h: dict[str, torch.Tensor],
        edge_index: dict[EdgeType, torch.Tensor],
        edge_vec: dict[EdgeType, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        out = {node_type: value.new_zeros(value.shape) for node_type, value in h.items()}
        for edge_type in EDGE_TYPES:
            src_type, _, dst_type = edge_type
            ei = edge_index[edge_type].to(h[src_type].device)
            ev = edge_vec[edge_type].to(h[src_type].device)
            if ei.numel() == 0:
                continue
            key = _edge_key(edge_type)
            src = ei[0]
            dst = ei[1]
            if key in self.scalar_relations:
                msg = self.scalar_relations[key](h[src_type].index_select(0, src), ev)
                degree = torch.bincount(dst, minlength=h[dst_type].shape[0]).to(msg.dtype).clamp_min(1.0)
                scale = torch.rsqrt(degree.index_select(0, dst)).unsqueeze(-1)
                aggregated = h[dst_type].new_zeros(h[dst_type].shape)
                aggregated.index_add_(0, dst, msg * scale)
                out[dst_type] = out[dst_type] + aggregated
                continue
            src_h = h[src_type].index_select(0, src)
            sh = o3.spherical_harmonics(self.sh_irreps, ev, normalize=True, normalization="component")
            edge_len = torch.linalg.norm(ev, dim=-1).clamp_min(1.0e-6)
            weights = self.radials[key](edge_len)
            msg = self.tps[key](src_h, sh, weights)
            degree = torch.bincount(dst, minlength=h[dst_type].shape[0]).to(msg.dtype).clamp_min(1.0)
            scale = torch.rsqrt(degree.index_select(0, dst)).unsqueeze(-1)
            aggregated = h[dst_type].new_zeros(h[dst_type].shape)
            aggregated.index_add_(0, dst, msg * scale)
            out[dst_type] = out[dst_type] + self.relation_out[key](aggregated)
        return out


class ScalarElectrostaticRelation(nn.Module):
    """Scalar-only message used for dielectric-atom electrostatic coupling."""

    def __init__(
        self,
        hidden_irreps: o3.Irreps,
        *,
        radial_basis: int = 16,
        radial_hidden: int = 64,
        cutoff: float = 8.0,
    ) -> None:
        super().__init__()
        self.hidden_irreps = hidden_irreps
        self.register_buffer("scalar_idx", scalar_indices(hidden_irreps), persistent=False)
        scalar_dim = int(self.scalar_idx.numel())
        self.radial = GaussianRadialBasis(cutoff=cutoff, num_basis=radial_basis)
        self.source = nn.Linear(scalar_dim, scalar_dim)
        self.gate = MLP([radial_basis, radial_hidden, scalar_dim])
        self.bias = MLP([radial_basis, radial_hidden, scalar_dim])
        self.out = nn.Linear(scalar_dim, scalar_dim)

    def forward(self, src_h: torch.Tensor, edge_vec: torch.Tensor) -> torch.Tensor:
        src_scalar = extract_scalars(src_h, self.scalar_idx)
        edge_len = torch.linalg.norm(edge_vec, dim=-1).clamp_min(1.0e-6)
        radial = self.radial(edge_len)
        msg_scalar = self.source(src_scalar) * torch.sigmoid(self.gate(radial)) + self.bias(radial)
        msg_scalar = self.out(msg_scalar)
        return embed_scalars_as_irreps(msg_scalar, self.hidden_irreps, self.scalar_idx)


class EGSALite(nn.Module):
    def __init__(
        self,
        hidden_irreps: o3.Irreps,
        *,
        num_heads: int = 4,
        head_dim: int = 32,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.hidden_irreps = hidden_irreps
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("scalar_idx", scalar_indices(hidden_irreps), persistent=False)
        scalar_dim = int(self.scalar_idx.numel())
        self.type_in = nn.ModuleDict({node_type: o3.Linear(hidden_irreps, hidden_irreps) for node_type in NODE_TYPES})
        self.type_out = nn.ModuleDict({node_type: o3.Linear(hidden_irreps, hidden_irreps) for node_type in NODE_TYPES})
        self.q = nn.Linear(scalar_dim, num_heads * head_dim)
        self.k = nn.Linear(scalar_dim, num_heads * head_dim)
        self.values = nn.ModuleList([o3.Linear(hidden_irreps, hidden_irreps) for _ in range(num_heads)])
        self.out = o3.Linear(hidden_irreps, hidden_irreps)
        self.type_pair_bias = nn.Parameter(torch.zeros(num_heads, len(NODE_TYPES), len(NODE_TYPES)))

    def forward(self, h: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        pieces = []
        batch_pieces = []
        type_pieces = []
        spans: dict[str, tuple[int, int]] = {}
        offset = 0
        for type_id, node_type in enumerate(NODE_TYPES):
            value = self.type_in[node_type](h[node_type]) if h[node_type].shape[0] else h[node_type]
            pieces.append(value)
            batch_pieces.append(batch[node_type].to(value.device))
            type_pieces.append(torch.full((value.shape[0],), type_id, dtype=torch.long, device=value.device))
            spans[node_type] = (offset, offset + value.shape[0])
            offset += value.shape[0]
        if offset == 0:
            return h

        h_all = torch.cat(pieces, dim=0)
        batch_all = torch.cat(batch_pieces, dim=0)
        type_all = torch.cat(type_pieces, dim=0)
        scalars = extract_scalars(h_all, self.scalar_idx)
        q = self.q(scalars).view(-1, self.num_heads, self.head_dim)
        k = self.k(scalars).view(-1, self.num_heads, self.head_dim)
        values = [value_proj(h_all) for value_proj in self.values]
        out_all = h_all.new_zeros(h_all.shape)

        for graph_id in torch.unique(batch_all).tolist():
            ids = torch.nonzero(batch_all == int(graph_id), as_tuple=False).flatten()
            if ids.numel() == 0:
                continue
            q_g = q.index_select(0, ids)
            k_g = k.index_select(0, ids)
            type_g = type_all.index_select(0, ids)
            head_sum = h_all.new_zeros((ids.numel(), h_all.shape[1]))
            for head in range(self.num_heads):
                logits = q_g[:, head] @ k_g[:, head].t()
                logits = logits / sqrt(self.head_dim)
                logits = logits + self.type_pair_bias[head][type_g][:, type_g]
                alpha = torch.softmax(logits, dim=-1)
                alpha = self.dropout(alpha)
                v_g = values[head].index_select(0, ids)
                head_sum = head_sum + alpha @ v_g
            out_all.index_copy_(0, ids, self.out(head_sum / float(self.num_heads)))

        out: dict[str, torch.Tensor] = {}
        for node_type in NODE_TYPES:
            start, end = spans[node_type]
            value = out_all[start:end]
            out[node_type] = self.type_out[node_type](value) if value.shape[0] else value
        return out


class EquivariantGatedFFN(nn.Module):
    def __init__(self, hidden_irreps: o3.Irreps, expansion: int = 2) -> None:
        super().__init__()
        scalar = scalar_irreps(hidden_irreps)
        gated = non_scalar_irreps(hidden_irreps)
        if gated.num_irreps == 0:
            expanded = o3.Irreps([(mul * expansion, ir) for mul, ir in scalar]).simplify()
            self.net = nn.Sequential(
                o3.Linear(hidden_irreps, expanded),
                _ScalarActivation(expanded),
                o3.Linear(expanded, hidden_irreps),
            )
            return

        expanded_scalars = o3.Irreps([(mul * expansion, ir) for mul, ir in scalar]).simplify()
        expanded_gated = o3.Irreps([(mul * expansion, ir) for mul, ir in gated]).simplify()
        gate_irreps = o3.Irreps(f"{expanded_gated.num_irreps}x0e")
        self.gate = Gate(
            expanded_scalars,
            [F.silu for _ in expanded_scalars],
            gate_irreps,
            [torch.sigmoid for _ in gate_irreps],
            expanded_gated,
        )
        self.net = nn.Sequential(
            o3.Linear(hidden_irreps, self.gate.irreps_in),
            self.gate,
            o3.Linear(self.gate.irreps_out, hidden_irreps),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class HeteroFFN(nn.Module):
    def __init__(self, hidden_irreps: o3.Irreps, expansion: int = 2) -> None:
        super().__init__()
        self.ffn = nn.ModuleDict({node_type: EquivariantGatedFFN(hidden_irreps, expansion) for node_type in NODE_TYPES})

    def forward(self, h: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {node_type: value if value.shape[0] == 0 else self.ffn[node_type](value) for node_type, value in h.items()}


class HeteroDeviceBlock(nn.Module):
    def __init__(
        self,
        hidden_irreps: o3.Irreps,
        *,
        block_index: int,
        sh_lmax: int = 2,
        radial_basis: int = 16,
        egsa_heads: int = 4,
        egsa_head_dim: int = 32,
        egsa_dropout: float = 0.05,
        ffn_expansion: int = 2,
        layer_scale_init: float = 1.0e-2,
    ) -> None:
        super().__init__()
        self.norm1 = HeteroEquivariantNorm(hidden_irreps)
        self.local = LocalRelationE3NNConv(hidden_irreps, sh_lmax=sh_lmax, radial_basis=radial_basis)
        self.norm2 = HeteroEquivariantNorm(hidden_irreps)
        self.egsa = EGSALite(hidden_irreps, num_heads=egsa_heads, head_dim=egsa_head_dim, dropout=egsa_dropout)
        self.norm3 = HeteroEquivariantNorm(hidden_irreps)
        self.ffn = HeteroFFN(hidden_irreps, expansion=ffn_expansion)
        init = 1.0e-3 if block_index == 0 else layer_scale_init
        self.gamma_global = nn.Parameter(torch.full((1,), init))

    def forward(
        self,
        h: dict[str, torch.Tensor],
        edge_index: dict[EdgeType, torch.Tensor],
        edge_vec: dict[EdgeType, torch.Tensor],
        batch: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        local = self.local(self.norm1(h), edge_index, edge_vec)
        h = {node_type: h[node_type] + local[node_type] for node_type in NODE_TYPES}
        global_update = self.egsa(self.norm2(h), batch)
        h = {node_type: h[node_type] + self.gamma_global * global_update[node_type] for node_type in NODE_TYPES}
        ffn = self.ffn(self.norm3(h))
        return {node_type: h[node_type] + ffn[node_type] for node_type in NODE_TYPES}


class _ScalarActivation(nn.Module):
    def __init__(self, irreps: o3.Irreps) -> None:
        super().__init__()
        self.irreps = irreps
        self.register_buffer("scalar_idx", scalar_indices(irreps), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x.clone()
        idx = self.scalar_idx.to(x.device)
        out[:, idx] = F.silu(out[:, idx])
        return out


def _edge_key(edge_type: EdgeType) -> str:
    return "__".join(edge_type)


_SCALAR_ELECTROSTATIC_EDGE_TYPES: set[EdgeType] = {
    ("atom", "to_dielectric", "dielectric_slab"),
    ("dielectric_slab", "to_atom", "atom"),
}
