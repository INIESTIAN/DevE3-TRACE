from __future__ import annotations

import torch

from device_encoder.graph.types import EDGE_TYPES, NODE_TYPES, BatchedDeviceGraph, DeviceGraph


def _cat_or_empty(items: list[torch.Tensor], shape_tail: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    non_empty = [x for x in items if x.numel() > 0]
    if non_empty:
        return torch.cat(items, dim=0)
    return torch.empty((0, *shape_tail), dtype=dtype)


def _pad_1d(items: list[torch.Tensor | None]) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    valid = [x for x in items if x is not None]
    if not valid:
        return None, None
    max_len = max(int(x.shape[0]) for x in valid)
    out = valid[0].new_zeros((len(items), max_len))
    mask = torch.zeros((len(items), max_len), dtype=torch.bool)
    for i, item in enumerate(items):
        if item is None:
            continue
        n = int(item.shape[0])
        out[i, :n] = item
        mask[i, :n] = True
    return out, mask


def _pad_2d(items: list[torch.Tensor | None]) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    valid = [x for x in items if x is not None]
    if not valid:
        return None, None
    max_len = max(int(x.shape[0]) for x in valid)
    channels = int(valid[0].shape[1])
    out = valid[0].new_zeros((len(items), max_len, channels))
    mask = torch.zeros((len(items), max_len), dtype=torch.bool)
    for i, item in enumerate(items):
        if item is None:
            continue
        n = int(item.shape[0])
        out[i, :n] = item
        mask[i, :n] = True
    return out, mask


def collate_device_graphs(graphs: list[DeviceGraph]) -> BatchedDeviceGraph:
    """Concatenate graphs without depending on PyG."""

    if not graphs:
        raise ValueError("collate_device_graphs requires at least one graph")

    x: dict[str, torch.Tensor] = {}
    pos: dict[str, torch.Tensor] = {}
    batch: dict[str, torch.Tensor] = {}
    node_offsets: dict[str, list[int]] = {node_type: [] for node_type in NODE_TYPES}

    for node_type in NODE_TYPES:
        offset = 0
        xs = []
        ps = []
        bs = []
        for graph_idx, graph in enumerate(graphs):
            node_offsets[node_type].append(offset)
            xs.append(graph.x[node_type])
            ps.append(graph.pos[node_type])
            n = graph.num_nodes(node_type)
            bs.append(torch.full((n,), graph_idx, dtype=torch.long))
            offset += n
        x[node_type] = _cat_or_empty(xs, (graphs[0].x[node_type].shape[1],), torch.float32)
        pos[node_type] = _cat_or_empty(ps, (3,), torch.float32)
        batch[node_type] = torch.cat(bs, dim=0) if bs else torch.empty((0,), dtype=torch.long)

    edge_index: dict[tuple[str, str, str], torch.Tensor] = {}
    edge_vec: dict[tuple[str, str, str], torch.Tensor] = {}
    for edge_type in EDGE_TYPES:
        src_type, _, dst_type = edge_type
        indices = []
        vectors = []
        for graph_idx, graph in enumerate(graphs):
            ei = graph.edge_index[edge_type]
            ev = graph.edge_vec[edge_type]
            if ei.numel() == 0:
                continue
            adjusted = ei.clone()
            adjusted[0] += node_offsets[src_type][graph_idx]
            adjusted[1] += node_offsets[dst_type][graph_idx]
            indices.append(adjusted)
            vectors.append(ev)
        if indices:
            edge_index[edge_type] = torch.cat(indices, dim=1)
            edge_vec[edge_type] = torch.cat(vectors, dim=0)
        else:
            edge_index[edge_type] = torch.empty((2, 0), dtype=torch.long)
            edge_vec[edge_type] = torch.empty((0, 3), dtype=torch.float32)

    atomic_numbers = torch.cat([g.atomic_numbers for g in graphs], dim=0)
    atom_graph_index = batch["atom"].clone()
    lattice = torch.stack([g.lattice for g in graphs], dim=0)
    energy, energy_mask = _pad_1d([g.energy_eV for g in graphs])
    target, target_mask = _pad_2d([g.target_transmission for g in graphs])

    return BatchedDeviceGraph(
        x=x,
        pos=pos,
        batch=batch,
        edge_index=edge_index,
        edge_vec=edge_vec,
        atomic_numbers=atomic_numbers,
        atom_graph_index=atom_graph_index,
        lattice=lattice,
        energy_eV=energy,
        energy_mask=energy_mask,
        target_transmission=target,
        target_mask=target_mask,
        metadata=[g.metadata for g in graphs],
    )
