from __future__ import annotations

from collections.abc import Sequence

import torch
from torch.utils.data import Dataset

from device_encoder.graph.types import DeviceGraph


def common_energy_window(dataset: Dataset[DeviceGraph] | Sequence[DeviceGraph]) -> tuple[float, float]:
    """Return the intersection of all record energy grids."""

    lower = -float("inf")
    upper = float("inf")
    for idx in range(len(dataset)):
        if hasattr(dataset, "energy_range_at"):
            e_min, e_max = dataset.energy_range_at(idx)  # type: ignore[attr-defined]
        else:
            graph = dataset[idx]
            if graph.energy_eV is None or graph.energy_eV.numel() == 0:
                raise ValueError(f"Record {idx} does not contain an energy grid")
            e_min = float(graph.energy_eV.min().item())
            e_max = float(graph.energy_eV.max().item())
        lower = max(lower, e_min)
        upper = min(upper, e_max)
    if not lower < upper:
        raise ValueError(f"Energy grids do not share a valid overlap: lower={lower}, upper={upper}")
    return lower, upper


def resample_transmission_batch(
    energy_eV: torch.Tensor,
    transmission: torch.Tensor,
    target_grid: torch.Tensor,
    *,
    energy_mask: torch.Tensor | None = None,
    target_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Linearly interpolate a padded batch of spectra onto a shared grid."""

    if transmission.ndim == 2:
        transmission = transmission.unsqueeze(-1)
    if transmission.ndim != 3:
        raise ValueError(f"transmission must have shape [B, N, C], got {tuple(transmission.shape)}")
    if transmission.shape[0] == 0:
        return transmission.new_empty((0, target_grid.shape[0], transmission.shape[2]))
    energy = energy_eV.to(device=transmission.device, dtype=transmission.dtype)
    valid = torch.ones_like(energy, dtype=torch.bool)
    if energy_mask is not None:
        valid = valid & energy_mask.to(transmission.device)
    if target_mask is not None:
        valid = valid & target_mask.to(transmission.device)
    counts = valid.sum(dim=1)
    if bool((counts < 2).any()):
        raise ValueError("Need at least two valid energy points for interpolation")
    sorted_energy, order = energy.masked_fill(~valid, torch.inf).sort(dim=1)
    pairs_valid = torch.arange(energy.shape[1] - 1, device=energy.device)[None, :] < (counts - 1)[:, None]
    duplicates = ((sorted_energy[:, 1:] == sorted_energy[:, :-1]) & pairs_valid).any()
    if bool(duplicates | (~torch.isfinite(energy) & valid).any()):
        # Preserve the reference's tie ordering and nonfinite-input behavior.
        return _resample_transmission_loop(energy_eV, transmission, target_grid,
                                           energy_mask=energy_mask, target_mask=target_mask)
    sorted_y = transmission.gather(1, order.unsqueeze(-1).expand(-1, -1, transmission.shape[2]))
    lower = sorted_energy[:, :1].detach()
    upper = sorted_energy.gather(1, (counts - 1)[:, None]).detach()
    grid = target_grid.to(device=transmission.device, dtype=transmission.dtype)
    query = grid[None, :].expand(transmission.shape[0], -1).clamp(min=lower, max=upper).contiguous()
    right = torch.searchsorted(sorted_energy, query, right=False).clamp_min(1)
    right = torch.minimum(right, (counts - 1)[:, None])
    left = right - 1
    x0, x1 = sorted_energy.gather(1, left), sorted_energy.gather(1, right)
    y0 = sorted_y.gather(1, left.unsqueeze(-1).expand(-1, -1, transmission.shape[2]))
    y1 = sorted_y.gather(1, right.unsqueeze(-1).expand(-1, -1, transmission.shape[2]))
    weight = ((query - x0) / (x1 - x0).clamp_min(1.0e-12)).unsqueeze(-1)
    return y0 + weight * (y1 - y0)


def _resample_transmission_loop(
    energy_eV: torch.Tensor,
    transmission: torch.Tensor,
    target_grid: torch.Tensor,
    *,
    energy_mask: torch.Tensor | None = None,
    target_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Original implementation retained for duplicate-energy compatibility checks."""
    out = transmission.new_empty((transmission.shape[0], target_grid.shape[0], transmission.shape[2]))
    grid = target_grid.to(device=transmission.device, dtype=transmission.dtype)
    for row in range(transmission.shape[0]):
        valid = torch.ones((energy_eV.shape[1],), dtype=torch.bool, device=transmission.device)
        if energy_mask is not None:
            valid &= energy_mask[row].to(transmission.device)
        if target_mask is not None:
            valid &= target_mask[row].to(transmission.device)
        e = energy_eV[row].to(transmission.device, transmission.dtype)[valid]
        y = transmission[row].to(transmission.device, transmission.dtype)[valid]
        if e.numel() < 2:
            raise ValueError("Need at least two valid energy points for interpolation")
        order = torch.argsort(e)
        e = e.index_select(0, order)
        y = y.index_select(0, order)
        out[row] = _interp1d(e, y, grid)
    return out


def _interp1d(x: torch.Tensor, y: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
    query = query.clamp(min=float(x[0].item()), max=float(x[-1].item()))
    right = torch.searchsorted(x, query, right=False).clamp(min=1, max=x.shape[0] - 1)
    left = right - 1
    x0 = x.index_select(0, left)
    x1 = x.index_select(0, right)
    y0 = y.index_select(0, left)
    y1 = y.index_select(0, right)
    weight = ((query - x0) / (x1 - x0).clamp_min(1.0e-12)).unsqueeze(-1)
    return y0 + weight * (y1 - y0)
