from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from device_encoder.data.identifiers import portable_archive_id
from device_encoder.data.npz_dataset import NpzDeviceArchive, NpzTransmissionDataset
from device_encoder.graph import DeviceGraphBuilder, DeviceGraphBuilderConfig
from device_encoder.graph.types import DeviceGraph


FORMAT_VERSION = "device_encoder.precomputed_graph_shard.v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Precompute NPZ bias records into DeviceGraph shards."
    )
    parser.add_argument("--data-root", type=Path, action="append", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--source-id", action="append", default=None)
    parser.add_argument("--include-unconverged", action="store_true")
    parser.add_argument("--max-archives", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--progress-every", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_root = args.output_root
    shard_root = output_root / "shards"
    output_root.mkdir(parents=True, exist_ok=True)
    shard_root.mkdir(parents=True, exist_ok=True)

    source_ids = args.source_id or [
        f"source_{i}" for i in range(1, len(args.data_root) + 1)
    ]
    if len(source_ids) != len(args.data_root):
        raise ValueError("--source-id must be provided once per --data-root")
    if len({x.casefold() for x in source_ids}) != len(source_ids):
        raise ValueError("Source IDs must be unique.")
    for source_id in source_ids:
        portable_archive_id(source_id, "sample.npz")

    manifest_path = output_root / "manifest.jsonl"
    error_path = output_root / "errors.jsonl"
    entries = read_manifest(manifest_path)
    builder = DeviceGraphBuilder(DeviceGraphBuilderConfig())
    dataset_adapter = NpzTransmissionDataset.__new__(NpzTransmissionDataset)
    dataset_adapter.builder = builder

    summary: dict[str, Any] = {
        "format": FORMAT_VERSION,
        "sources": [],
        "archives_seen": 0,
        "archives_written": 0,
        "archives_skipped": 0,
        "records_written": 0,
        "errors": 0,
    }

    with error_path.open("a", encoding="utf-8") as error_fp:
        for root, source_id in zip(args.data_root, source_ids, strict=True):
            paths = _archive_paths(root)
            if args.max_archives is not None:
                paths = paths[: args.max_archives]
            source_summary = {
                "source_id": source_id,
                "archives_seen": len(paths),
                "archives_written": 0,
                "archives_skipped": 0,
                "records_written": 0,
                "errors": 0,
            }
            summary["sources"].append(source_summary)
            source_shard_root = shard_root / source_id
            source_shard_root.mkdir(parents=True, exist_ok=True)
            for archive_number, archive_path in enumerate(paths, start=1):
                summary["archives_seen"] += 1
                shard_path = source_shard_root / f"{archive_path.stem}.pt"
                display_archive_path = portable_archive_id(source_id, archive_path.name)
                shard_key = shard_path.relative_to(output_root).as_posix()
                if shard_path.exists() and shard_key in entries and not args.overwrite:
                    summary["archives_skipped"] += 1
                    source_summary["archives_skipped"] += 1
                    continue
                try:
                    records = []
                    bias_indices = []
                    with NpzDeviceArchive(archive_path) as archive:
                        for record in archive.iter_records(
                            only_converged=not args.include_unconverged
                        ):
                            graph = dataset_adapter.record_to_graph(record)
                            graph.metadata["archive_path"] = display_archive_path
                            graph.metadata["source_id"] = source_id
                            records.append(_graph_to_payload(graph))
                            bias_indices.append(int(record.bias_index))
                    payload = {
                        "format": FORMAT_VERSION,
                        "source": {
                            "source_id": source_id,
                            "archive_path": display_archive_path,
                        },
                        "records": records,
                    }
                    _atomic_torch_save(payload, shard_path)
                    entry = {
                        "format": FORMAT_VERSION,
                        "source_id": source_id,
                        "archive_path": display_archive_path,
                        "shard_path": shard_key,
                        "num_records": len(records),
                        "bias_indices": bias_indices,
                    }
                    entries[shard_key] = entry
                    summary["archives_written"] += 1
                    summary["records_written"] += len(records)
                    source_summary["archives_written"] += 1
                    source_summary["records_written"] += len(records)
                except Exception as exc:  # keep long preprocessing runs moving
                    error = {
                        "source_id": source_id,
                        "archive_path": display_archive_path,
                        "error_type": type(exc).__name__,
                    }
                    error_fp.write(json.dumps(error, ensure_ascii=False) + "\n")
                    error_fp.flush()
                    summary["errors"] += 1
                    source_summary["errors"] += 1
                if args.progress_every and archive_number % args.progress_every == 0:
                    print(
                        f"{source_id}: {archive_number}/{len(paths)} archives, "
                        f"{source_summary['records_written']} records written",
                        flush=True,
                    )

    write_manifest(manifest_path, entries)
    (output_root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def read_manifest(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as lines:
        entries = [json.loads(line) for line in lines if line.strip()]
    entries_by_shard = {
        entry["shard_path"].replace("\\", "/"): entry for entry in entries
    }
    if len(entries_by_shard) != len(entries):
        raise ValueError(
            "The existing manifest contains duplicate shards. Use a fresh cache directory."
        )
    return entries_by_shard


def write_manifest(path: Path, entries: dict[str, dict[str, Any]]) -> None:
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        for entry in entries.values():
            stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
    temp.replace(path)


def _archive_paths(root: Path) -> list[Path]:
    if root.is_file():
        return [root]
    return sorted(root.glob("*.npz"))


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


if __name__ == "__main__":
    main()
