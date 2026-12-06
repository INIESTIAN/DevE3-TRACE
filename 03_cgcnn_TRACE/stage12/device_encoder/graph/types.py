from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

NodeType = str
EdgeType = tuple[str, str, str]

NODE_TYPES: tuple[NodeType, ...] = (
    "atom",
    "dielectric_slab",
    "gate_slab",
    "electrode",
)

EDGE_TYPES: tuple[EdgeType, ...] = (
    ("atom", "atom_pbc", "atom"),
    ("atom", "to_dielectric", "dielectric_slab"),
    ("dielectric_slab", "to_atom", "atom"),
    ("gate_slab", "to_dielectric", "dielectric_slab"),
    ("dielectric_slab", "to_gate", "gate_slab"),
    ("dielectric_slab", "chain", "dielectric_slab"),
    ("gate_slab", "chain", "gate_slab"),
    ("electrode", "to_atom", "atom"),
    ("atom", "to_electrode", "electrode"),
)


@dataclass
class DeviceGraph:
    """One bias point represented as a heterogeneous device graph."""

    x: dict[NodeType, torch.Tensor]
    pos: dict[NodeType, torch.Tensor]
    edge_index: dict[EdgeType, torch.Tensor]
    edge_vec: dict[EdgeType, torch.Tensor]
    atomic_numbers: torch.Tensor
    lattice: torch.Tensor
    energy_eV: torch.Tensor | None = None
    target_transmission: torch.Tensor | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def num_nodes(self, node_type: NodeType) -> int:
        return int(self.x[node_type].shape[0])


@dataclass
class BatchedDeviceGraph:
    """A batch of `DeviceGraph` objects with concatenated node and edge stores."""

    x: dict[NodeType, torch.Tensor]
    pos: dict[NodeType, torch.Tensor]
    batch: dict[NodeType, torch.Tensor]
    edge_index: dict[EdgeType, torch.Tensor]
    edge_vec: dict[EdgeType, torch.Tensor]
    atomic_numbers: torch.Tensor
    atom_graph_index: torch.Tensor
    lattice: torch.Tensor
    energy_eV: torch.Tensor | None
    energy_mask: torch.Tensor | None
    target_transmission: torch.Tensor | None
    target_mask: torch.Tensor | None
    metadata: list[dict[str, Any]]

    @property
    def num_graphs(self) -> int:
        return int(self.lattice.shape[0])

    def pin_memory(self) -> "BatchedDeviceGraph":
        for store_name in ("x", "pos", "batch", "edge_index", "edge_vec"):
            store = getattr(self, store_name)
            for key, value in store.items():
                store[key] = value.pin_memory()
        for name in (
            "atomic_numbers",
            "atom_graph_index",
            "lattice",
            "energy_eV",
            "energy_mask",
            "target_transmission",
            "target_mask",
        ):
            value = getattr(self, name)
            if value is not None:
                setattr(self, name, value.pin_memory())
        return self
