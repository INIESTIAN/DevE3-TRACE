from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import Any

import torch

from device_encoder.graph.types import EDGE_TYPES, DeviceGraph, EdgeType


@dataclass(frozen=True)
class EnvironmentGeometry:
    """Legacy manual geometry override used when metadata arrays are unavailable."""

    gate_z_min: float
    gate_z_max: float
    top_dielectric_y_center: float
    bottom_dielectric_y_center: float
    top_gate_y_center: float
    bottom_gate_y_center: float
    eot: float
    delta_z_target: float = 5.0


@dataclass(frozen=True)
class DeviceGraphBuilderConfig:
    atom_atom_cutoff: float = 6.0
    max_atom_neighbors: int = 64
    contact_extension_factor: float = 2.0
    minimal_gate_node_when_missing_geometry: bool = True
    region_strategy: str = "electrode_lengths"
    delta_z_slab_target: float = 5.0
    r_fringe_z_atom_dielectric: float = 3.0
    eot_reference_kappa: float = 3.9
    qacc_epsilon: float = 1.0e-30
    inject_linear_vds: bool = True


class DeviceGraphBuilder:
    """Build a heterogeneous device graph from structure, bias, and device metadata."""

    def __init__(
        self,
        config: DeviceGraphBuilderConfig | None = None,
        environment: EnvironmentGeometry | None = None,
    ) -> None:
        self.config = config or DeviceGraphBuilderConfig()
        self.environment = environment

    def build(
        self,
        *,
        atomic_numbers: torch.Tensor,
        coordinates_ang: torch.Tensor,
        central_lattice_ang: torch.Tensor,
        v_gs: float,
        v_ds: float,
        source_voltage: float = 0.0,
        left_lattice_ang: torch.Tensor | None = None,
        right_lattice_ang: torch.Tensor | None = None,
        equivalent_electrode_lengths_ang: torch.Tensor | None = None,
        transverse_electrode_repetitions: torch.Tensor | None = None,
        metallic_region_values_v: torch.Tensor | None = None,
        metallic_region_bounds_ang: torch.Tensor | None = None,
        dielectric_region_kappa: torch.Tensor | None = None,
        dielectric_region_bounds_ang: torch.Tensor | None = None,
        atomic_compensation_charge_labels: list[str] | tuple[str, ...] | None = None,
        atomic_compensation_charge_values: torch.Tensor | None = None,
        doping_0_indices: torch.Tensor | None = None,
        doping_1_indices: torch.Tensor | None = None,
        energy_eV: torch.Tensor | None = None,
        target_transmission: torch.Tensor | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> DeviceGraph:
        atomic_numbers = atomic_numbers.to(dtype=torch.long).view(-1)
        atom_pos = coordinates_ang.to(dtype=torch.float32)
        lattice = central_lattice_ang.to(dtype=torch.float32)
        if atom_pos.ndim != 2 or atom_pos.shape[1] != 3:
            raise ValueError("coordinates_ang must have shape [num_atoms, 3]")
        if atomic_numbers.shape[0] != atom_pos.shape[0]:
            raise ValueError("atomic_numbers and coordinates_ang disagree")

        vector_a = lattice[0]
        vector_c = lattice[2]
        c_length = float(torch.linalg.norm(vector_c).clamp_min(1.0e-6).item())
        left_unit, right_unit = self._electrode_lengths(
            equivalent_electrode_lengths_ang=equivalent_electrode_lengths_ang,
            left_lattice_ang=left_lattice_ang,
            right_lattice_ang=right_lattice_ang,
            c_length=c_length,
        )
        left_cell_length = _lattice_c_length(left_lattice_ang, fallback=left_unit)
        right_cell_length = _lattice_c_length(right_lattice_ang, fallback=right_unit)
        y_center = float(atom_pos[:, 1].mean().item()) if atom_pos.numel() else 0.0
        x_center = float(atom_pos[:, 0].mean().item()) if atom_pos.numel() else 0.0

        qacc_by_label = _qacc_map(atomic_compensation_charge_labels, atomic_compensation_charge_values)
        env_nodes = self._environment_nodes(
            atom_pos=atom_pos,
            c_length=c_length,
            x_center=x_center,
            y_center=y_center,
            v_gs=float(v_gs),
            metallic_region_values_v=metallic_region_values_v,
            metallic_region_bounds_ang=metallic_region_bounds_ang,
            dielectric_region_kappa=dielectric_region_kappa,
            dielectric_region_bounds_ang=dielectric_region_bounds_ang,
        )

        atom_x, atom_region_ids = self._atom_features(
            atomic_numbers=atomic_numbers,
            atom_pos=atom_pos,
            vector_c=vector_c,
            c_length=c_length,
            left_unit=left_unit,
            right_unit=right_unit,
            v_ds=float(v_ds),
            qacc_by_label=qacc_by_label,
            doping_0_indices=doping_0_indices,
            doping_1_indices=doping_1_indices,
        )
        electrode_x = torch.tensor(
            [
                [
                    1.0,
                    0.0,
                    float(source_voltage),
                    _signed_log_qacc(qacc_by_label.get("doping_0", 0.0), self.config.qacc_epsilon),
                ],
                [
                    0.0,
                    1.0,
                    float(v_ds),
                    _signed_log_qacc(qacc_by_label.get("doping_1", 0.0), self.config.qacc_epsilon),
                ],
            ],
            dtype=torch.float32,
        )
        electrode_pos = torch.tensor(
            [[x_center, y_center, -0.5 * left_cell_length], [x_center, y_center, c_length + 0.5 * right_cell_length]],
            dtype=torch.float32,
        )

        x = {
            "atom": atom_x,
            "dielectric_slab": env_nodes["dielectric_x"],
            "gate_slab": env_nodes["gate_x"],
            "electrode": electrode_x,
        }
        pos = {
            "atom": atom_pos,
            "dielectric_slab": env_nodes["dielectric_pos"],
            "gate_slab": env_nodes["gate_pos"],
            "electrode": electrode_pos,
        }

        edge_index = {edge_type: torch.empty((2, 0), dtype=torch.long) for edge_type in EDGE_TYPES}
        edge_vec = {edge_type: torch.empty((0, 3), dtype=torch.float32) for edge_type in EDGE_TYPES}

        aa_index, aa_vec, shifts = self._atom_pbc_edges(atom_pos, vector_a)
        edge_index[("atom", "atom_pbc", "atom")] = aa_index
        edge_vec[("atom", "atom_pbc", "atom")] = aa_vec

        ea_index, ea_vec, ae_index, ae_vec = self._electrode_atom_edges(
            atom_pos=atom_pos,
            electrode_pos=electrode_pos,
            atom_region_ids=atom_region_ids,
            c_length=c_length,
            left_unit=left_unit,
            right_unit=right_unit,
        )
        edge_index[("electrode", "to_atom", "atom")] = ea_index
        edge_vec[("electrode", "to_atom", "atom")] = ea_vec
        edge_index[("atom", "to_electrode", "electrode")] = ae_index
        edge_vec[("atom", "to_electrode", "electrode")] = ae_vec

        self._add_environment_edges(
            edge_index=edge_index,
            edge_vec=edge_vec,
            pos=pos,
            env_nodes=env_nodes,
            atom_pos=atom_pos,
        )

        graph_metadata = dict(metadata or {})
        graph_metadata.update(
            {
                "atom_pbc_cell_shift_a": shifts,
                "c_length_ang": c_length,
                "left_electrode_unit_length_ang": left_unit,
                "right_electrode_unit_length_ang": right_unit,
                "left_electrode_lattice_c_length_ang": left_cell_length,
                "right_electrode_lattice_c_length_ang": right_cell_length,
                "transverse_electrode_repetitions": (
                    transverse_electrode_repetitions.tolist()
                    if transverse_electrode_repetitions is not None
                    else None
                ),
                "environment_mode": env_nodes["mode"],
                "missing_qacc_and_tags": not bool(qacc_by_label and (doping_0_indices is not None or doping_1_indices is not None)),
                "qacc_by_label": qacc_by_label,
            }
        )

        return DeviceGraph(
            x=x,
            pos=pos,
            edge_index=edge_index,
            edge_vec=edge_vec,
            atomic_numbers=atomic_numbers,
            lattice=lattice,
            energy_eV=energy_eV.to(dtype=torch.float32) if energy_eV is not None else None,
            target_transmission=(
                target_transmission.to(dtype=torch.float32) if target_transmission is not None else None
            ),
            metadata=graph_metadata,
        )

    def _electrode_lengths(
        self,
        *,
        equivalent_electrode_lengths_ang: torch.Tensor | None,
        left_lattice_ang: torch.Tensor | None,
        right_lattice_ang: torch.Tensor | None,
        c_length: float,
    ) -> tuple[float, float]:
        if equivalent_electrode_lengths_ang is not None and equivalent_electrode_lengths_ang.numel() >= 2:
            lengths = equivalent_electrode_lengths_ang.to(dtype=torch.float32).view(-1)
            return float(lengths[0].item()), float(lengths[1].item())
        left_unit = _lattice_c_length(left_lattice_ang, fallback=c_length * 0.05)
        right_unit = _lattice_c_length(right_lattice_ang, fallback=left_unit)
        return left_unit, right_unit

    def _atom_features(
        self,
        *,
        atomic_numbers: torch.Tensor,
        atom_pos: torch.Tensor,
        vector_c: torch.Tensor,
        c_length: float,
        left_unit: float,
        right_unit: float,
        v_ds: float,
        qacc_by_label: dict[str, float],
        doping_0_indices: torch.Tensor | None,
        doping_1_indices: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        region_ids = _assign_region_ids(
            atom_pos[:, 2],
            c_length=c_length,
            left_unit=left_unit,
            right_unit=right_unit,
            strategy=self.config.region_strategy,
        )
        region_one_hot = torch.nn.functional.one_hot(region_ids, num_classes=3).to(dtype=torch.float32)
        qacc = torch.zeros((atomic_numbers.shape[0], 1), dtype=torch.float32)
        for indices, label in [(doping_0_indices, "doping_0"), (doping_1_indices, "doping_1")]:
            if indices is None:
                continue
            valid = indices.to(dtype=torch.long).view(-1)
            valid = valid[(valid >= 0) & (valid < atomic_numbers.shape[0])]
            if valid.numel() == 0:
                continue
            qacc[valid, 0] = float(qacc_by_label.get(label, 0.0))
        is_doped = (qacc != 0.0).to(dtype=torch.float32)
        signed_log_qacc = torch.zeros_like(qacc)
        nonzero = qacc[:, 0] != 0.0
        if nonzero.any():
            signed_log_qacc[nonzero, 0] = torch.sign(qacc[nonzero, 0]) * torch.log10(
                torch.abs(qacc[nonzero, 0]) + self.config.qacc_epsilon
            )
        c_hat = vector_c.to(dtype=torch.float32) / torch.linalg.norm(vector_c.to(dtype=torch.float32)).clamp_min(1.0e-6)
        transport_coord = (atom_pos @ c_hat).clamp(min=0.0, max=float(c_length))
        transport_z_rel = (transport_coord / max(float(c_length), 1.0e-6)).unsqueeze(-1)
        vds_linear_ramp = transport_z_rel * float(v_ds) if self.config.inject_linear_vds else torch.zeros_like(transport_z_rel)
        return (
            torch.cat(
                [
                    region_one_hot,
                    is_doped,
                    signed_log_qacc,
                    transport_z_rel,
                    vds_linear_ramp,
                ],
                dim=-1,
            ),
            region_ids,
        )

    def _environment_nodes(
        self,
        *,
        atom_pos: torch.Tensor,
        c_length: float,
        x_center: float,
        y_center: float,
        v_gs: float,
        metallic_region_values_v: torch.Tensor | None,
        metallic_region_bounds_ang: torch.Tensor | None,
        dielectric_region_kappa: torch.Tensor | None,
        dielectric_region_bounds_ang: torch.Tensor | None,
    ) -> dict[str, Any]:
        if _has_region_bounds(metallic_region_bounds_ang) and _has_region_bounds(dielectric_region_bounds_ang):
            return self._environment_from_region_arrays(
                metallic_region_values_v=metallic_region_values_v,
                metallic_region_bounds_ang=metallic_region_bounds_ang,
                dielectric_region_kappa=dielectric_region_kappa,
                dielectric_region_bounds_ang=dielectric_region_bounds_ang,
                v_gs=v_gs,
            )

        if self.environment is not None:
            return self._environment_from_legacy_override(x_center=x_center, v_gs=v_gs)

        if not self.config.minimal_gate_node_when_missing_geometry:
            return _empty_environment("npz_without_environment_geometry")

        gate_x = torch.tensor([[c_length, v_gs]], dtype=torch.float32)
        gate_pos = torch.tensor([[x_center, y_center, 0.5 * c_length]], dtype=torch.float32)
        env = _empty_environment("minimal_gate_from_bias_only")
        env.update(
            {
                "gate_x": gate_x,
                "gate_pos": gate_pos,
                "gate_side": torch.zeros((1,), dtype=torch.long),
            }
        )
        return env

    def _environment_from_region_arrays(
        self,
        *,
        metallic_region_values_v: torch.Tensor | None,
        metallic_region_bounds_ang: torch.Tensor,
        dielectric_region_kappa: torch.Tensor | None,
        dielectric_region_bounds_ang: torch.Tensor,
        v_gs: float,
    ) -> dict[str, Any]:
        metal_bounds = metallic_region_bounds_ang.to(dtype=torch.float32).reshape(-1, 6)
        dielectric_bounds = dielectric_region_bounds_ang.to(dtype=torch.float32).reshape(-1, 6)
        kappa = (
            dielectric_region_kappa.to(dtype=torch.float32).view(-1)
            if dielectric_region_kappa is not None and dielectric_region_kappa.numel() > 0
            else torch.full((dielectric_bounds.shape[0],), self.config.eot_reference_kappa, dtype=torch.float32)
        )

        gate_side_ids = _side_ids_from_bounds(metal_bounds)
        dielectric_side_ids = _side_ids_from_bounds(dielectric_bounds)
        gate_z_min = float(metal_bounds[:, 4].min().item())
        gate_z_max = float(metal_bounds[:, 5].max().item())

        gate_x: list[list[float]] = []
        gate_pos: list[list[float]] = []
        gate_side: list[int] = []
        gate_intervals: list[list[float]] = []
        for region_idx, bounds in enumerate(metal_bounds):
            for z_min, z_max, z_center, dz in _slab_intervals(bounds[4], bounds[5], self.config.delta_z_slab_target):
                gate_x.append([dz, v_gs])
                gate_pos.append([float(0.5 * (bounds[0] + bounds[1])), float(0.5 * (bounds[2] + bounds[3])), z_center])
                gate_side.append(int(gate_side_ids[region_idx]))
                gate_intervals.append([z_min, z_max])

        dielectric_x: list[list[float]] = []
        dielectric_pos: list[list[float]] = []
        dielectric_side: list[int] = []
        dielectric_intervals: list[list[float]] = []
        for region_idx, bounds in enumerate(dielectric_bounds):
            side = int(dielectric_side_ids[region_idx])
            local_kappa = float(kappa[min(region_idx, kappa.shape[0] - 1)].item())
            thickness = abs(float(bounds[3] - bounds[2]))
            eot = thickness * self.config.eot_reference_kappa / max(local_kappa, 1.0e-6)
            z0 = float(bounds[4].item())
            z1 = float(bounds[5].item())
            if z1 <= z0:
                continue
            for z_min, z_max, z_center, dz in _slab_intervals(z0, z1, self.config.delta_z_slab_target):
                dielectric_x.append([eot, 1.0 / max(eot, 1.0e-6), float(torch.log(torch.tensor(eot)).item()), dz])
                dielectric_pos.append(
                    [float(0.5 * (bounds[0] + bounds[1])), float(0.5 * (bounds[2] + bounds[3])), z_center]
                )
                dielectric_side.append(side)
                dielectric_intervals.append([z_min, z_max])

        return {
            "dielectric_x": _tensor_or_empty(dielectric_x, width=4),
            "dielectric_pos": _tensor_or_empty(dielectric_pos, width=3),
            "gate_x": _tensor_or_empty(gate_x, width=2),
            "gate_pos": _tensor_or_empty(gate_pos, width=3),
            "gate_side": torch.tensor(gate_side, dtype=torch.long),
            "dielectric_side": torch.tensor(dielectric_side, dtype=torch.long),
            "gate_intervals": _tensor_or_empty(gate_intervals, width=2),
            "dielectric_intervals": _tensor_or_empty(dielectric_intervals, width=2),
            "gate_z_span": (gate_z_min, gate_z_max),
            "metallic_region_values_v": (
                metallic_region_values_v.to(dtype=torch.float32).view(-1)
                if metallic_region_values_v is not None
                else torch.empty((0,), dtype=torch.float32)
            ),
            "mode": "metadata_region_arrays",
        }

    def _environment_from_legacy_override(self, *, x_center: float, v_gs: float) -> dict[str, Any]:
        assert self.environment is not None
        env = self.environment
        z_min = env.gate_z_min
        z_max = env.gate_z_max
        length = max(z_max - z_min, 1.0e-6)
        n_slabs = max(1, round(length / env.delta_z_target))
        dz = length / n_slabs
        z_centers = torch.tensor([z_min + (k + 0.5) * dz for k in range(n_slabs)], dtype=torch.float32)

        dielectric_pos = []
        gate_pos = []
        dielectric_x = []
        gate_x = []
        dielectric_side = []
        gate_side = []
        intervals = []
        for side, d_y, g_y in [
            (0, env.bottom_dielectric_y_center, env.bottom_gate_y_center),
            (1, env.top_dielectric_y_center, env.top_gate_y_center),
        ]:
            for k, z in enumerate(z_centers):
                z0 = z_min + k * dz
                z1 = z0 + dz
                dielectric_pos.append([x_center, d_y, float(z.item())])
                gate_pos.append([x_center, g_y, float(z.item())])
                dielectric_x.append([env.eot, 1.0 / max(env.eot, 1.0e-6), float(torch.log(torch.tensor(env.eot)).item()), dz])
                gate_x.append([dz, v_gs])
                dielectric_side.append(side)
                gate_side.append(side)
                intervals.append([z0, z1])
        return {
            "dielectric_x": torch.tensor(dielectric_x, dtype=torch.float32),
            "dielectric_pos": torch.tensor(dielectric_pos, dtype=torch.float32),
            "gate_x": torch.tensor(gate_x, dtype=torch.float32),
            "gate_pos": torch.tensor(gate_pos, dtype=torch.float32),
            "gate_side": torch.tensor(gate_side, dtype=torch.long),
            "dielectric_side": torch.tensor(dielectric_side, dtype=torch.long),
            "gate_intervals": torch.tensor(intervals, dtype=torch.float32),
            "dielectric_intervals": torch.tensor(intervals, dtype=torch.float32),
            "gate_z_span": (z_min, z_max),
            "mode": "legacy_environment_geometry",
        }

    def _atom_pbc_edges(self, atom_pos: torch.Tensor, vector_a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n_atoms = int(atom_pos.shape[0])
        if n_atoms == 0:
            return _empty_edge_index(), _empty_edge_vec(), torch.empty((0, 1), dtype=torch.long)
        cutoff = self.config.atom_atom_cutoff
        a_len = float(torch.linalg.norm(vector_a).clamp_min(1.0e-6).item())
        max_shift = int(ceil(cutoff / a_len))
        shifts = torch.arange(-max_shift, max_shift + 1, dtype=torch.long, device=atom_pos.device)
        dist_pieces = []
        vec_pieces = []
        eye = torch.eye(n_atoms, dtype=torch.bool, device=atom_pos.device)
        for shift in shifts.tolist():
            shifted_dst = atom_pos + float(shift) * vector_a
            vec = shifted_dst.unsqueeze(0) - atom_pos.unsqueeze(1)
            dist = torch.linalg.norm(vec, dim=-1)
            valid = dist <= cutoff
            if shift == 0:
                valid = valid & ~eye
            dist_pieces.append(dist.masked_fill(~valid, float("inf")))
            vec_pieces.append(vec)

        dist_stack = torch.stack(dist_pieces, dim=0).reshape(-1, n_atoms)
        valid_counts = torch.isfinite(dist_stack).sum(dim=0)
        max_valid = int(valid_counts.max().item())
        if max_valid == 0:
            return _empty_edge_index(), _empty_edge_vec(), torch.empty((0, 1), dtype=torch.long)
        k = min(self.config.max_atom_neighbors, max_valid)
        _, top_rows = torch.topk(dist_stack, k=k, dim=0, largest=False, sorted=True)

        vec_stack = torch.stack(vec_pieces, dim=0).reshape(-1, n_atoms, 3)
        source_ids = torch.arange(n_atoms, dtype=torch.long, device=atom_pos.device).repeat(len(shifts))
        shift_ids = shifts.repeat_interleave(n_atoms)

        top_rows_t = top_rows.t().contiguous()
        dst_ids = torch.arange(n_atoms, dtype=torch.long, device=atom_pos.device).unsqueeze(1).expand(n_atoms, k)
        valid = torch.isfinite(dist_stack[top_rows_t, dst_ids])
        selected_rows = top_rows_t[valid]
        selected_dst = dst_ids[valid]
        selected_src = source_ids[selected_rows]
        selected_shift = shift_ids[selected_rows]
        return (
            torch.stack([selected_src, selected_dst], dim=0).to(dtype=torch.long).contiguous(),
            vec_stack[selected_rows, selected_dst].to(dtype=torch.float32),
            selected_shift.view(-1, 1).to(dtype=torch.long),
        )

    def _electrode_atom_edges(
        self,
        *,
        atom_pos: torch.Tensor,
        electrode_pos: torch.Tensor,
        atom_region_ids: torch.Tensor,
        c_length: float,
        left_unit: float,
        right_unit: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        source_mask = atom_region_ids == 0
        drain_mask = atom_region_ids == 2
        if self.config.region_strategy == "none":
            z = atom_pos[:, 2]
            source_mask = z <= left_unit
            drain_mask = z >= c_length - right_unit

        e_to_a_edges = []
        e_to_a_vecs = []
        a_to_e_edges = []
        a_to_e_vecs = []
        for electrode_id, mask in [(0, source_mask), (1, drain_mask)]:
            atom_ids = torch.nonzero(mask, as_tuple=False).flatten().tolist()
            epos = electrode_pos[electrode_id]
            for atom_id in atom_ids:
                apos = atom_pos[atom_id]
                vec_atom_to_electrode = torch.tensor(
                    [0.0, float(epos[1] - apos[1]), float(epos[2] - apos[2])],
                    dtype=torch.float32,
                )
                a_to_e_edges.append([atom_id, electrode_id])
                a_to_e_vecs.append(vec_atom_to_electrode)
                e_to_a_edges.append([electrode_id, atom_id])
                e_to_a_vecs.append(-vec_atom_to_electrode)
        ea_index, ea_vec = _pack_edges(e_to_a_edges, e_to_a_vecs)
        ae_index, ae_vec = _pack_edges(a_to_e_edges, a_to_e_vecs)
        return ea_index, ea_vec, ae_index, ae_vec

    def _add_environment_edges(
        self,
        *,
        edge_index: dict[EdgeType, torch.Tensor],
        edge_vec: dict[EdgeType, torch.Tensor],
        pos: dict[str, torch.Tensor],
        env_nodes: dict[str, Any],
        atom_pos: torch.Tensor,
    ) -> None:
        if env_nodes["mode"] in {"npz_without_environment_geometry", "minimal_gate_from_bias_only"}:
            return

        gate_side = env_nodes["gate_side"]
        dielectric_side = env_nodes["dielectric_side"]
        gate_pos = pos["gate_slab"]
        dielectric_pos = pos["dielectric_slab"]
        if gate_pos.numel() == 0 or dielectric_pos.numel() == 0:
            return

        gd_edges = []
        gd_vecs = []
        dg_edges = []
        dg_vecs = []
        for gate_id in range(gate_pos.shape[0]):
            same_side = torch.nonzero(dielectric_side == gate_side[gate_id], as_tuple=False).flatten()
            if same_side.numel() == 0:
                continue
            z_delta = torch.abs(dielectric_pos[same_side, 2] - gate_pos[gate_id, 2])
            dielectric_id = int(same_side[int(torch.argmin(z_delta))].item())
            vec = torch.tensor(
                [0.0, float(dielectric_pos[dielectric_id, 1] - gate_pos[gate_id, 1]), 0.0],
                dtype=torch.float32,
            )
            gd_edges.append([gate_id, dielectric_id])
            gd_vecs.append(vec)
            dg_edges.append([dielectric_id, gate_id])
            dg_vecs.append(-vec)

        ad_edges, ad_vecs, da_edges, da_vecs = self._atom_dielectric_edges(
            atom_pos=atom_pos,
            dielectric_pos=dielectric_pos,
            dielectric_intervals=env_nodes["dielectric_intervals"],
        )
        chain_edges_gate, chain_vecs_gate = _chain_edges(gate_pos, gate_side)
        chain_edges_diel, chain_vecs_diel = _chain_edges(dielectric_pos, dielectric_side)

        edge_index[("gate_slab", "to_dielectric", "dielectric_slab")], edge_vec[
            ("gate_slab", "to_dielectric", "dielectric_slab")
        ] = _pack_edges(gd_edges, gd_vecs)
        edge_index[("dielectric_slab", "to_gate", "gate_slab")], edge_vec[
            ("dielectric_slab", "to_gate", "gate_slab")
        ] = _pack_edges(dg_edges, dg_vecs)
        edge_index[("atom", "to_dielectric", "dielectric_slab")] = ad_edges
        edge_vec[("atom", "to_dielectric", "dielectric_slab")] = ad_vecs
        edge_index[("dielectric_slab", "to_atom", "atom")] = da_edges
        edge_vec[("dielectric_slab", "to_atom", "atom")] = da_vecs
        edge_index[("gate_slab", "chain", "gate_slab")] = chain_edges_gate
        edge_vec[("gate_slab", "chain", "gate_slab")] = chain_vecs_gate
        edge_index[("dielectric_slab", "chain", "dielectric_slab")] = chain_edges_diel
        edge_vec[("dielectric_slab", "chain", "dielectric_slab")] = chain_vecs_diel

    def _atom_dielectric_edges(
        self,
        *,
        atom_pos: torch.Tensor,
        dielectric_pos: torch.Tensor,
        dielectric_intervals: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ad_edges = []
        ad_vecs = []
        da_edges = []
        da_vecs = []
        if dielectric_intervals.numel() == 0:
            return _empty_edge_index(), _empty_edge_vec(), _empty_edge_index(), _empty_edge_vec()
        z_atom = atom_pos[:, 2]
        for slab_id in range(dielectric_pos.shape[0]):
            z_min, z_max = dielectric_intervals[slab_id]
            below = torch.clamp(z_min - z_atom, min=0.0)
            above = torch.clamp(z_atom - z_max, min=0.0)
            distance_1d = below + above
            atom_ids = torch.nonzero(distance_1d <= self.config.r_fringe_z_atom_dielectric, as_tuple=False).flatten()
            dpos = dielectric_pos[slab_id]
            for atom_id in atom_ids.tolist():
                apos = atom_pos[atom_id]
                vec = torch.tensor([0.0, float(dpos[1] - apos[1]), float(dpos[2] - apos[2])], dtype=torch.float32)
                ad_edges.append([atom_id, slab_id])
                ad_vecs.append(vec)
                da_edges.append([slab_id, atom_id])
                da_vecs.append(-vec)
        ad_index, ad_vec = _pack_edges(ad_edges, ad_vecs)
        da_index, da_vec = _pack_edges(da_edges, da_vecs)
        return ad_index, ad_vec, da_index, da_vec


def _has_region_bounds(bounds: torch.Tensor | None) -> bool:
    return bounds is not None and bounds.numel() >= 6


def _qacc_map(
    labels: list[str] | tuple[str, ...] | None,
    values: torch.Tensor | None,
) -> dict[str, float]:
    if labels is None or values is None:
        return {}
    flat_values = values.to(dtype=torch.float32).view(-1)
    out: dict[str, float] = {}
    for label, value in zip(labels, flat_values.tolist(), strict=False):
        out[str(label)] = float(value)
    return out


def _signed_log_qacc(qacc: float, epsilon: float) -> float:
    if qacc == 0.0:
        return 0.0
    value = torch.tensor(float(qacc), dtype=torch.float32)
    return float((torch.sign(value) * torch.log10(torch.abs(value) + epsilon)).item())


def _lattice_c_length(lattice: torch.Tensor | None, fallback: float) -> float:
    if lattice is None:
        return float(fallback)
    return float(torch.linalg.norm(lattice.to(dtype=torch.float32)[2]).clamp_min(1.0e-6).item())


def _assign_region_ids(
    z: torch.Tensor,
    *,
    c_length: float,
    left_unit: float,
    right_unit: float,
    strategy: str,
) -> torch.Tensor:
    if strategy == "none":
        return torch.full_like(z, 1, dtype=torch.long)
    if strategy != "electrode_lengths":
        raise ValueError(f"Unknown region_strategy: {strategy}")
    region = torch.full_like(z, 1, dtype=torch.long)
    region[z <= left_unit] = 0
    region[z >= c_length - right_unit] = 2
    return region.to(dtype=torch.long)


def _side_ids_from_bounds(bounds: torch.Tensor) -> torch.Tensor:
    centers = 0.5 * (bounds[:, 2] + bounds[:, 3])
    order = torch.argsort(centers)
    side = torch.empty((bounds.shape[0],), dtype=torch.long)
    for side_id, idx in enumerate(order.tolist()):
        side[idx] = side_id
    return side


def _slab_intervals(z_min: torch.Tensor | float, z_max: torch.Tensor | float, target_dz: float) -> list[tuple[float, float, float, float]]:
    z0 = float(z_min.item() if isinstance(z_min, torch.Tensor) else z_min)
    z1 = float(z_max.item() if isinstance(z_max, torch.Tensor) else z_max)
    length = max(z1 - z0, 1.0e-6)
    n_slabs = max(1, round(length / target_dz))
    dz = length / n_slabs
    return [(z0 + k * dz, z0 + (k + 1) * dz, z0 + (k + 0.5) * dz, dz) for k in range(n_slabs)]


def _chain_edges(pos: torch.Tensor, side: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    edges = []
    vecs = []
    for side_id in torch.unique(side).tolist():
        ids = torch.nonzero(side == int(side_id), as_tuple=False).flatten()
        ids = ids[torch.argsort(pos[ids, 2])]
        for left, right in zip(ids[:-1].tolist(), ids[1:].tolist(), strict=False):
            vec = torch.tensor([0.0, 0.0, float(pos[right, 2] - pos[left, 2])], dtype=torch.float32)
            edges.append([left, right])
            vecs.append(vec)
            edges.append([right, left])
            vecs.append(-vec)
    return _pack_edges(edges, vecs)


def _pack_edges(edges: list[list[int]], vecs: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    if not edges:
        return _empty_edge_index(), _empty_edge_vec()
    return torch.tensor(edges, dtype=torch.long).t().contiguous(), torch.stack(vecs, dim=0).to(dtype=torch.float32)


def _empty_edge_index() -> torch.Tensor:
    return torch.empty((2, 0), dtype=torch.long)


def _empty_edge_vec() -> torch.Tensor:
    return torch.empty((0, 3), dtype=torch.float32)


def _tensor_or_empty(rows: list[list[float]], *, width: int) -> torch.Tensor:
    if not rows:
        return torch.empty((0, width), dtype=torch.float32)
    return torch.tensor(rows, dtype=torch.float32)


def _empty_environment(mode: str) -> dict[str, Any]:
    return {
        "dielectric_x": torch.empty((0, 4), dtype=torch.float32),
        "dielectric_pos": torch.empty((0, 3), dtype=torch.float32),
        "gate_x": torch.empty((0, 2), dtype=torch.float32),
        "gate_pos": torch.empty((0, 3), dtype=torch.float32),
        "gate_side": torch.empty((0,), dtype=torch.long),
        "dielectric_side": torch.empty((0,), dtype=torch.long),
        "gate_intervals": torch.empty((0, 2), dtype=torch.float32),
        "dielectric_intervals": torch.empty((0, 2), dtype=torch.float32),
        "gate_z_span": None,
        "mode": mode,
    }
