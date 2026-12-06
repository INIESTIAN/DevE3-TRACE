from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Iterator

import numpy as np
import torch
from torch.utils.data import Dataset

from device_encoder.graph.builder import DeviceGraphBuilder
from device_encoder.graph.types import DeviceGraph


@dataclass(frozen=True)
class TransmissionRecord:
    archive_path: Path
    bias_index: int
    atomic_numbers: np.ndarray
    coordinates_ang: np.ndarray
    central_lattice_ang: np.ndarray
    left_lattice_ang: np.ndarray | None
    right_lattice_ang: np.ndarray | None
    equivalent_electrode_lengths_ang: np.ndarray | None
    transverse_electrode_repetitions: np.ndarray | None
    metallic_region_values_v: np.ndarray | None
    metallic_region_bounds_ang: np.ndarray | None
    dielectric_region_kappa: np.ndarray | None
    dielectric_region_bounds_ang: np.ndarray | None
    atomic_compensation_charge_labels: list[str] | None
    atomic_compensation_charge_values: np.ndarray | None
    doping_0_indices: np.ndarray | None
    doping_1_indices: np.ndarray | None
    tags_json: str | None
    gate_source_voltage_v: float
    source_voltage_v: float
    drain_source_voltage_v: float
    energy_eV: np.ndarray
    transmission: np.ndarray
    is_converged: bool


class NpzDeviceArchive:
    """Lazy reader for one QuantumATK result `.npz` archive."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._npz: np.lib.npyio.NpzFile | None = None
        if not self.path.exists():
            raise FileNotFoundError(self.path)

    def __enter__(self) -> "NpzDeviceArchive":
        self.open()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @property
    def npz(self) -> np.lib.npyio.NpzFile:
        if self._npz is None:
            self.open()
        assert self._npz is not None
        return self._npz

    def open(self) -> None:
        if self._npz is None:
            self._npz = np.load(self.path, allow_pickle=False)

    def close(self) -> None:
        if self._npz is not None:
            self._npz.close()
            self._npz = None

    @property
    def bias_count(self) -> int:
        if "bias_keys" in self.npz.files:
            return int(self.npz["bias_keys"].shape[0])
        return len([k for k in self.npz.files if k.endswith("_transmission") and k.startswith("bias_")])

    def iter_records(self, only_converged: bool = True) -> Iterator[TransmissionRecord]:
        for bias_index in range(self.bias_count):
            record = self.read_record(bias_index)
            if only_converged and not record.is_converged:
                continue
            yield record

    def read_record(self, bias_index: int) -> TransmissionRecord:
        key = f"{bias_index:03d}"
        is_converged = bool(self._array_or_default("is_converged", np.ones(self.bias_count, dtype=bool))[bias_index])
        additions_text = self._optional_string_scalar(f"structure_{key}_central_region_additions_text")
        additions = _parse_central_region_additions(additions_text)
        metal_values, metal_bounds = _regions_from_json(
            self._optional_string_scalar(f"structure_{key}_metallic_regions_json")
        )
        dielectric_kappa, dielectric_bounds = _regions_from_json(
            self._optional_string_scalar(f"structure_{key}_dielectric_regions_json")
        )
        tags_json = self._optional_string_scalar(f"structure_{key}_tags_json")
        tag_indices = _tag_indices_from_json(tags_json)
        return TransmissionRecord(
            archive_path=self.path,
            bias_index=bias_index,
            atomic_numbers=np.asarray(self.npz[f"structure_{key}_central_atomic_numbers"]),
            coordinates_ang=np.asarray(self.npz[f"structure_{key}_central_coordinates_Ang"]),
            central_lattice_ang=np.asarray(self.npz[f"structure_{key}_central_lattice_Ang"]),
            left_lattice_ang=self._optional_array(f"structure_{key}_left_lattice_Ang"),
            right_lattice_ang=self._optional_array(f"structure_{key}_right_lattice_Ang"),
            equivalent_electrode_lengths_ang=_first_array(
                self._optional_array("central_equivalent_electrode_lengths_Ang"),
                additions.equivalent_electrode_lengths_ang,
            ),
            transverse_electrode_repetitions=_first_array(
                self._optional_array("central_transverse_electrode_repetitions"),
                additions.transverse_electrode_repetitions,
            ),
            metallic_region_values_v=_first_array(
                self._optional_array("central_metallic_region_values_V"),
                metal_values,
            ),
            metallic_region_bounds_ang=_first_array(
                self._optional_array("central_metallic_region_bounds_Ang"),
                metal_bounds,
            ),
            dielectric_region_kappa=_first_array(
                self._optional_array("central_dielectric_region_kappa"),
                dielectric_kappa,
            ),
            dielectric_region_bounds_ang=_first_array(
                self._optional_array("central_dielectric_region_bounds_Ang"),
                dielectric_bounds,
            ),
            atomic_compensation_charge_labels=(
                self._optional_string_list("central_atomic_compensation_charge_labels")
                or additions.atomic_compensation_charge_labels
            ),
            atomic_compensation_charge_values=_first_array(
                self._optional_array("central_atomic_compensation_charge_values"),
                additions.atomic_compensation_charge_values,
            ),
            doping_0_indices=_first_array(
                self._optional_array("central_doping_0_indices"),
                tag_indices.get("doping_0"),
            ),
            doping_1_indices=_first_array(
                self._optional_array("central_doping_1_indices"),
                tag_indices.get("doping_1"),
            ),
            tags_json=tags_json or self._optional_string_scalar("central_tags_json"),
            gate_source_voltage_v=float(self.npz["gate_source_voltage_V"][bias_index]),
            source_voltage_v=float(self.npz["source_voltage_V"][bias_index]),
            drain_source_voltage_v=float(self.npz["drain_source_voltage_V"][bias_index]),
            energy_eV=np.asarray(self.npz[f"bias_{key}_transmission_energy_eV"]),
            transmission=np.asarray(self.npz[f"bias_{key}_transmission"]),
            is_converged=is_converged,
        )

    def _optional_array(self, key: str) -> np.ndarray | None:
        if key not in self.npz.files:
            return None
        return np.asarray(self.npz[key])

    def _optional_string_list(self, key: str) -> list[str] | None:
        value = self._optional_array(key)
        if value is None:
            return None
        return [str(item) for item in np.asarray(value).reshape(-1).tolist()]

    def _optional_string_scalar(self, key: str) -> str | None:
        value = self._optional_array(key)
        if value is None:
            return None
        arr = np.asarray(value)
        if arr.shape == ():
            return str(arr.item())
        return str(arr.reshape(-1)[0])

    def _array_or_default(self, key: str, default: np.ndarray) -> np.ndarray:
        if key not in self.npz.files:
            return default
        return np.asarray(self.npz[key])


class NpzTransmissionDataset(Dataset[DeviceGraph]):
    """Dataset returning one graph per converged bias point."""

    def __init__(
        self,
        root: str | Path,
        *,
        builder: DeviceGraphBuilder,
        only_converged: bool = True,
        max_archives: int | None = None,
    ) -> None:
        self.root = Path(root)
        self.builder = builder
        self.only_converged = only_converged
        if self.root.is_file():
            paths = [self.root]
        else:
            paths = sorted(self.root.glob("*.npz"))
        if max_archives is not None:
            paths = paths[:max_archives]
        self.archives = paths
        self.index: list[tuple[Path, int]] = []
        for path in self.archives:
            with NpzDeviceArchive(path) as archive:
                for bias_index in range(archive.bias_count):
                    if only_converged:
                        converged = bool(archive.npz["is_converged"][bias_index]) if "is_converged" in archive.npz.files else True
                        if not converged:
                            continue
                    self.index.append((path, bias_index))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> DeviceGraph:
        path, bias_index = self.index[idx]
        with NpzDeviceArchive(path) as archive:
            record = archive.read_record(bias_index)
        return self.record_to_graph(record)

    def record_to_graph(self, record: TransmissionRecord) -> DeviceGraph:
        return self.builder.build(
            atomic_numbers=torch.from_numpy(record.atomic_numbers.astype(np.int64, copy=False)),
            coordinates_ang=torch.from_numpy(record.coordinates_ang.astype(np.float32, copy=False)),
            central_lattice_ang=torch.from_numpy(record.central_lattice_ang.astype(np.float32, copy=False)),
            left_lattice_ang=(
                torch.from_numpy(record.left_lattice_ang.astype(np.float32, copy=False))
                if record.left_lattice_ang is not None
                else None
            ),
            right_lattice_ang=(
                torch.from_numpy(record.right_lattice_ang.astype(np.float32, copy=False))
                if record.right_lattice_ang is not None
                else None
            ),
            equivalent_electrode_lengths_ang=_optional_torch(record.equivalent_electrode_lengths_ang, torch.float32),
            transverse_electrode_repetitions=_optional_torch(record.transverse_electrode_repetitions, torch.long),
            metallic_region_values_v=_optional_torch(record.metallic_region_values_v, torch.float32),
            metallic_region_bounds_ang=_optional_torch(record.metallic_region_bounds_ang, torch.float32),
            dielectric_region_kappa=_optional_torch(record.dielectric_region_kappa, torch.float32),
            dielectric_region_bounds_ang=_optional_torch(record.dielectric_region_bounds_ang, torch.float32),
            atomic_compensation_charge_labels=record.atomic_compensation_charge_labels,
            atomic_compensation_charge_values=_optional_torch(
                record.atomic_compensation_charge_values, torch.float32
            ),
            doping_0_indices=_optional_torch(record.doping_0_indices, torch.long),
            doping_1_indices=_optional_torch(record.doping_1_indices, torch.long),
            v_gs=record.gate_source_voltage_v,
            v_ds=record.drain_source_voltage_v,
            source_voltage=record.source_voltage_v,
            energy_eV=torch.from_numpy(record.energy_eV.astype(np.float32, copy=False)),
            target_transmission=torch.from_numpy(_total_transmission(record.transmission)),
            metadata={
                "archive_path": str(record.archive_path),
                "bias_index": record.bias_index,
                "is_converged": record.is_converged,
                "tags": _parse_tags_json(record.tags_json),
                "raw_transmission_shape": tuple(int(dim) for dim in record.transmission.shape),
                "target_transmission_reduction": "channel_mean",
            },
        )


def _optional_torch(array: np.ndarray | None, dtype: torch.dtype) -> torch.Tensor | None:
    if array is None:
        return None
    return torch.as_tensor(array, dtype=dtype)


def _total_transmission(transmission: np.ndarray) -> np.ndarray:
    """Collapse k/channel-resolved transmission to one total spectrum column.

    QuantumATK exports in this dataset use 7 or 8 transverse channel columns,
    depending on the k-point sampling.  Averaging over that axis keeps the
    target scale comparable across different sampling counts.
    """

    arr = np.asarray(transmission, dtype=np.float32)
    if arr.ndim == 1:
        return arr[:, None]
    if arr.ndim != 2:
        raise ValueError(f"transmission must have shape [energy] or [energy, channels], got {arr.shape}")
    return arr.mean(axis=1, keepdims=True).astype(np.float32, copy=False)


def _parse_tags_json(value: str | None) -> dict | list | None:
    if not value:
        return None
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict | list) else None


@dataclass(frozen=True)
class ParsedAdditions:
    atomic_compensation_charge_labels: list[str] | None = None
    atomic_compensation_charge_values: np.ndarray | None = None
    equivalent_electrode_lengths_ang: np.ndarray | None = None
    transverse_electrode_repetitions: np.ndarray | None = None


def _first_array(*values: np.ndarray | None) -> np.ndarray | None:
    for value in values:
        if value is not None:
            return value
    return None


def _regions_from_json(value: str | None) -> tuple[np.ndarray | None, np.ndarray | None]:
    if not value:
        return None, None
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return None, None
    if not isinstance(parsed, list):
        return None, None
    parameters: list[float] = []
    bounds_rows: list[list[float]] = []
    for region in parsed:
        if not isinstance(region, dict):
            continue
        bounds = region.get("bounds")
        parameter = region.get("parameter")
        if not isinstance(bounds, dict):
            continue
        try:
            bounds_rows.append(
                [
                    float(bounds["xmin"]["value"]),
                    float(bounds["xmax"]["value"]),
                    float(bounds["ymin"]["value"]),
                    float(bounds["ymax"]["value"]),
                    float(bounds["zmin"]["value"]),
                    float(bounds["zmax"]["value"]),
                ]
            )
            parameters.append(float(parameter["value"]) if isinstance(parameter, dict) else 0.0)
        except (KeyError, TypeError, ValueError):
            continue
    if not bounds_rows:
        return None, None
    return np.asarray(parameters, dtype=np.float32), np.asarray(bounds_rows, dtype=np.float32)


def _tag_indices_from_json(value: str | None) -> dict[str, np.ndarray]:
    if not value:
        return {}
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return {}
    if not isinstance(parsed, list):
        return {}
    out: dict[str, np.ndarray] = {}
    for tag in parsed:
        if not isinstance(tag, dict):
            continue
        name = tag.get("name")
        indices = tag.get("indices")
        if not isinstance(name, str) or indices is None:
            continue
        out[name] = np.asarray(indices, dtype=np.int64)
    return out


def _parse_central_region_additions(value: str | None) -> ParsedAdditions:
    if not value:
        return ParsedAdditions()
    labels: list[str] = []
    qacc_values: list[float] = []
    charge_match = re.search(r"AtomicCompensationCharge\(\s*\[(.*?)\]\s*\)", value, flags=re.S)
    if charge_match:
        for label, charge in re.findall(r"\(\s*['\"]([^'\"]+)['\"]\s*,\s*([0-9.eE+-]+)\s*\)", charge_match.group(1)):
            labels.append(label)
            qacc_values.append(float(charge))

    equivalent = None
    equivalent_match = re.search(r"equivalent_electrode_lengths\s*=\s*\[([^\]]+)\]", value)
    if equivalent_match:
        numbers = re.findall(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?", equivalent_match.group(1))
        if numbers:
            equivalent = np.asarray([float(item) for item in numbers], dtype=np.float32)

    repetitions = None
    repetition_match = re.search(r"transverse_electrode_repetitions\s*=\s*(\[\[.*?\]\])", value, flags=re.S)
    if repetition_match:
        try:
            repetitions = np.asarray(json.loads(repetition_match.group(1)), dtype=np.int64)
        except json.JSONDecodeError:
            repetitions = None

    return ParsedAdditions(
        atomic_compensation_charge_labels=labels or None,
        atomic_compensation_charge_values=(
            np.asarray(qacc_values, dtype=np.float32) if qacc_values else None
        ),
        equivalent_electrode_lengths_ang=equivalent,
        transverse_electrode_repetitions=repetitions,
    )
