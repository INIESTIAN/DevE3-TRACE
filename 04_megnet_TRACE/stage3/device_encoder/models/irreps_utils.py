from __future__ import annotations

import torch
from e3nn import o3


def scalar_indices(irreps: o3.Irreps) -> torch.Tensor:
    indices: list[int] = []
    offset = 0
    for mul, ir in irreps:
        dim = mul * ir.dim
        if ir.l == 0:
            indices.extend(range(offset, offset + dim))
        offset += dim
    return torch.tensor(indices, dtype=torch.long)


def non_scalar_irreps(irreps: o3.Irreps) -> o3.Irreps:
    return o3.Irreps([(mul, ir) for mul, ir in irreps if ir.l > 0]).simplify()


def scalar_irreps(irreps: o3.Irreps) -> o3.Irreps:
    return o3.Irreps([(mul, ir) for mul, ir in irreps if ir.l == 0]).simplify()


def embed_scalars_as_irreps(scalars: torch.Tensor, irreps: o3.Irreps, scalar_idx: torch.Tensor) -> torch.Tensor:
    out = scalars.new_zeros((scalars.shape[0], irreps.dim))
    out[:, scalar_idx.to(scalars.device)] = scalars
    return out


def extract_scalars(features: torch.Tensor, scalar_idx: torch.Tensor) -> torch.Tensor:
    if features.numel() == 0:
        return features.new_zeros((features.shape[0], int(scalar_idx.numel())))
    return features.index_select(-1, scalar_idx.to(features.device))
