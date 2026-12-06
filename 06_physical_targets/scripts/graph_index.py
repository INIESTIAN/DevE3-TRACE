"""Map global graph indices to the original archive and bias."""

import json
from pathlib import Path
from typing import Any


def dataset_records_from_manifest(data_root: Path) -> list[dict[str, Any]]:
    manifest = data_root / "manifest.jsonl"
    if not manifest.exists():
        raise FileNotFoundError(f"Expected precomputed manifest at {manifest}")
    records: list[dict[str, Any]] = []
    with manifest.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            entry = json.loads(line)
            for bias_index in entry["bias_indices"]:
                records.append(
                    {
                        "archive_path": entry["archive_path"],
                        "source_npz": Path(entry["archive_path"]).name,
                        "bias_index": int(bias_index),
                        "source_id": entry.get("source_id"),
                        "shard_path": entry.get("shard_path"),
                    }
                )
    return records
