from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from device_encoder.graph.types import DeviceGraph


class PrecomputedDeviceGraphDataset(Dataset[DeviceGraph]):
    """Dataset for graph shards created by scripts/precompute_npz_graphs.py."""

    def __init__(self, root: str | Path, *, manifest: str | Path | None = None, cache_size: int = 2) -> None:
        self.root = Path(root)
        manifest_path = Path(manifest) if manifest is not None else self.root / "manifest.jsonl"
        if manifest_path.exists():
            shard_entries = self._read_manifest(manifest_path)
        else:
            shard_entries = [{"shard_path": str(path.relative_to(self.root))} for path in sorted(self.root.glob("shards/**/*.pt"))]
        if not shard_entries:
            raise RuntimeError(f"No precomputed graph shards found under {self.root}")
        self.shards = [self.root / entry["shard_path"] for entry in shard_entries]
        self.index: list[tuple[int, int]] = []
        for shard_idx, (entry, shard_path) in enumerate(zip(shard_entries, self.shards, strict=True)):
            num_records = entry.get("num_records")
            if num_records is None:
                payload = _torch_load(shard_path)
                num_records = len(payload["records"])
            for record_idx in range(int(num_records)):
                self.index.append((shard_idx, record_idx))
        self.cache_size = max(1, int(cache_size))
        self._cache: OrderedDict[int, dict[str, Any]] = OrderedDict()

    def __len__(self) -> int:
        return len(self.index)

    def preload(self) -> None:
        """Load every shard once so random sampling no longer hits shared storage."""

        self.cache_size = max(self.cache_size, len(self.shards))
        for shard_idx in range(len(self.shards)):
            self._load_shard(shard_idx)

    def __getitem__(self, idx: int) -> DeviceGraph:
        shard_idx, record_idx = self.index[idx]
        payload = self._load_shard(shard_idx)
        return _payload_to_graph(payload["records"][record_idx])

    def structure_at(self, idx: int) -> DeviceGraph:
        """Return graph structure without exposing spectrum labels to unlabeled objectives."""

        shard_idx, record_idx = self.index[idx]
        payload = self._load_shard(shard_idx)
        return _payload_to_graph(payload["records"][record_idx], include_spectrum=False)

    def metadata_at(self, idx: int) -> dict[str, Any]:
        shard_idx, record_idx = self.index[idx]
        payload = self._load_shard(shard_idx)
        return dict(payload["records"][record_idx].get("metadata", {}))

    def energy_range_at(self, idx: int) -> tuple[float, float]:
        shard_idx, record_idx = self.index[idx]
        payload = self._load_shard(shard_idx)
        energy = payload["records"][record_idx].get("energy_eV")
        if energy is None or energy.numel() == 0:
            raise ValueError(f"Record {idx} does not contain an energy grid")
        return float(energy.min().item()), float(energy.max().item())

    @staticmethod
    def _read_manifest(path: Path) -> list[dict[str, Any]]:
        entries = []
        with path.open("r", encoding="utf-8") as fp:
            for line in fp:
                if line.strip():
                    entries.append(json.loads(line))
        return entries

    def _load_shard(self, shard_idx: int) -> dict[str, Any]:
        if shard_idx in self._cache:
            payload = self._cache.pop(shard_idx)
            self._cache[shard_idx] = payload
            return payload
        payload = _torch_load(self.shards[shard_idx])
        self._cache[shard_idx] = payload
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return payload


def _payload_to_graph(payload: dict[str, Any], *, include_spectrum: bool = True) -> DeviceGraph:
    return DeviceGraph(
        x=payload["x"],
        pos=payload["pos"],
        edge_index=payload["edge_index"],
        edge_vec=payload["edge_vec"],
        atomic_numbers=payload["atomic_numbers"],
        lattice=payload["lattice"],
        energy_eV=payload.get("energy_eV") if include_spectrum else None,
        target_transmission=payload.get("target_transmission") if include_spectrum else None,
        metadata=payload.get("metadata", {}),
    )


def _torch_load(path: Path) -> dict[str, Any]:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")
