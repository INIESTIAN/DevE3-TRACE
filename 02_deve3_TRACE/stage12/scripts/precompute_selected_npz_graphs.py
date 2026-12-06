from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from device_encoder.data.identifiers import archive_name, portable_archive_id
from device_encoder.data.npz_dataset import NpzDeviceArchive, NpzTransmissionDataset
from device_encoder.graph import DeviceGraphBuilder, DeviceGraphBuilderConfig
from device_encoder.graph.types import DeviceGraph
from scripts.precompute_npz_graphs import read_manifest, write_manifest


FORMAT_VERSION = "device_encoder.precomputed_graph_shard.v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Precompute selected NPZ bias records into DeviceGraph shards."
    )
    parser.add_argument("--selection-csv", type=Path, required=True)
    parser.add_argument(
        "--dataset-root",
        action="append",
        required=True,
        help="dataset=/path/to/npz/root",
    )
    parser.add_argument(
        "--dataset-source-id", action="append", required=True, help="dataset=source_id"
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--classification", action="append", default=["usable"])
    parser.add_argument("--source-id-suffix", default="selected")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_roots = {
        name: Path(path) for name, path in _parse_mapping(args.dataset_root).items()
    }
    dataset_source_ids = _parse_mapping(args.dataset_source_id)
    if len({value.casefold() for value in dataset_source_ids.values()}) != len(
        dataset_source_ids
    ):
        raise ValueError("Source IDs must be unique.")
    wanted = set(args.classification)
    selections = _read_selections(args.selection_csv, wanted, dataset_roots)

    output_root = args.output_root
    shard_root = output_root / "shards"
    output_root.mkdir(parents=True, exist_ok=True)
    shard_root.mkdir(parents=True, exist_ok=True)

    manifest_path = output_root / "manifest.jsonl"
    error_path = output_root / "errors.jsonl"
    entries = read_manifest(manifest_path)
    builder = DeviceGraphBuilder(DeviceGraphBuilderConfig())
    dataset_adapter = NpzTransmissionDataset.__new__(NpzTransmissionDataset)
    dataset_adapter.builder = builder

    summary: dict[str, Any] = {
        "format": FORMAT_VERSION,
        "classifications": sorted(wanted),
        "sources": [],
        "archives_seen": 0,
        "archives_written": 0,
        "archives_skipped": 0,
        "records_written": 0,
        "errors": 0,
    }

    by_dataset_summary: dict[str, dict[str, Any]] = {}
    for dataset_name in sorted({key[0] for key in selections}):
        by_dataset_summary[dataset_name] = {
            "dataset": dataset_name,
            "source_id": _selected_source_id(
                dataset_source_ids[dataset_name], args.source_id_suffix
            ),
            "archives_seen": 0,
            "archives_written": 0,
            "archives_skipped": 0,
            "records_written": 0,
            "errors": 0,
        }
        summary["sources"].append(by_dataset_summary[dataset_name])

    with error_path.open("w", encoding="utf-8") as error_fp:
        for (dataset_name, npz_name), rows in sorted(selections.items()):
            dataset_summary = by_dataset_summary[dataset_name]
            source_id = dataset_summary["source_id"]
            archive_id = portable_archive_id(source_id, npz_name)
            archive_path = dataset_roots[dataset_name] / npz_name
            shard_path = shard_root / source_id / f"{Path(npz_name).stem}.pt"
            dataset_summary["archives_seen"] += 1
            summary["archives_seen"] += 1
            shard_key = shard_path.relative_to(output_root).as_posix()
            if shard_path.exists() and shard_key in entries and not args.overwrite:
                dataset_summary["archives_skipped"] += 1
                summary["archives_skipped"] += 1
                continue
            try:
                records = []
                bias_indices = []
                with NpzDeviceArchive(archive_path) as archive:
                    for row in sorted(rows, key=lambda item: int(item["idx"])):
                        bias_index = int(row["idx"])
                        record = archive.read_record(bias_index)
                        graph = dataset_adapter.record_to_graph(record)
                        graph.metadata.update(
                            {
                                "archive_path": archive_id,
                                "source_id": source_id,
                                "selected_unconverged": True,
                                "usable_classification": row.get("classification"),
                                "usable_reason": row.get("reason"),
                                "usable_current_A": _maybe_float(row.get("current_A")),
                                "usable_tolerance": _maybe_float(row.get("tolerance")),
                                "usable_dE": _maybe_float(row.get("dE")),
                                "usable_dH": _maybe_float(row.get("dH")),
                                "usable_worst_ratio_to_tolerance": _maybe_float(
                                    row.get("worst_ratio_to_tolerance")
                                ),
                                "usable_trend_log10_delta": _maybe_float(
                                    row.get("trend_log10_delta_used")
                                ),
                                "usable_neighbor_count": _maybe_int(
                                    row.get("neighbor_count")
                                ),
                                "usable_immediate_neighbor_count": _maybe_int(
                                    row.get("immediate_neighbor_count")
                                ),
                                "selection_dataset": dataset_name,
                                "selection_bias_key": row.get("bias_key"),
                            }
                        )
                        records.append(_graph_to_payload(graph))
                        bias_indices.append(bias_index)
                payload = {
                    "format": FORMAT_VERSION,
                    "source": {
                        "source_id": source_id,
                        "archive_path": archive_id,
                        "selected_unconverged": True,
                    },
                    "records": records,
                }
                _atomic_torch_save(payload, shard_path)
                entry = {
                    "format": FORMAT_VERSION,
                    "source_id": source_id,
                    "archive_path": archive_id,
                    "shard_path": shard_key,
                    "num_records": len(records),
                    "bias_indices": bias_indices,
                    "selected_unconverged": True,
                    "classifications": sorted(
                        {row.get("classification") for row in rows}
                    ),
                }
                entries[shard_key] = entry
                dataset_summary["archives_written"] += 1
                dataset_summary["records_written"] += len(records)
                summary["archives_written"] += 1
                summary["records_written"] += len(records)
            except Exception as exc:
                error = {
                    "dataset": dataset_name,
                    "source_id": source_id,
                    "archive_path": archive_id,
                    "error_type": type(exc).__name__,
                }
                error_fp.write(json.dumps(error, ensure_ascii=False) + "\n")
                dataset_summary["errors"] += 1
                summary["errors"] += 1

    write_manifest(manifest_path, entries)
    (output_root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def _parse_mapping(items: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or not key or not value:
            raise ValueError(f"Expected key=value, got {item!r}")
        out[key] = value
    return out


def _read_selections(
    path: Path,
    classifications: set[str],
    dataset_roots: dict[str, Path],
) -> dict[tuple[str, str], list[dict[str, str]]]:
    selections: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    with path.open("r", encoding="utf-8-sig", newline="") as fp:
        reader = csv.DictReader(fp)
        for row in reader:
            dataset = row["dataset"]
            if dataset not in dataset_roots:
                continue
            if row.get("classification") not in classifications:
                continue
            name = row["npz"]
            if (
                not name
                or archive_name(name) != name
                or not name.lower().endswith(".npz")
            ):
                raise ValueError("The selection CSV must use NPZ file names.")
            selections[(dataset, name)].append(row)
    return selections


def _selected_source_id(source_id: str, suffix: str) -> str:
    return f"{source_id}_{suffix}"


def _graph_to_payload(graph: DeviceGraph) -> dict[str, Any]:
    return {
        "x": graph.x,
        "pos": graph.pos,
        "edge_index": graph.edge_index,
        "edge_vec": graph.edge_vec,
        "atomic_numbers": graph.atomic_numbers,
        "lattice": graph.lattice,
        "energy_eV": graph.energy_eV,
        "target_transmission": graph.target_transmission,
        "metadata": graph.metadata,
    }


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def _maybe_float(value: str | None) -> float | None:
    if value in (None, ""):
        return None
    return float(value)


def _maybe_int(value: str | None) -> int | None:
    if value in (None, ""):
        return None
    return int(value)


if __name__ == "__main__":
    main()
