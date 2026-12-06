from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_operator_prior import dataset_records_from_manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Select structure-stratified exact-spectrum anchors."
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split-file", type=Path, required=True)
    parser.add_argument("--label-fraction", type=float, default=0.10)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = dataset_records_from_manifest(args.data_root)
    split = json.loads(args.split_file.read_text(encoding="utf-8"))
    train = sorted(int(i) for i in split["train"])
    target = max(1, int(round(len(train) * args.label_fraction)))
    rng = random.Random(args.seed)
    groups: dict[str, list[int]] = defaultdict(list)
    for idx in train:
        groups[str(records[idx]["archive_path"])].append(idx)
    selected: set[int] = set()
    for values in groups.values():
        values = sorted(values, key=lambda idx: int(records[idx]["bias_index"]))
        quota = max(1, int(math_floor(len(values) * args.label_fraction)))
        for idx in evenly_spaced(values, quota):
            selected.add(idx)
    if len(selected) < target:
        remaining = [idx for idx in train if idx not in selected]
        rng.shuffle(remaining)
        selected.update(remaining[: target - len(selected)])
    elif len(selected) > target:
        grouped_first = {min(values) for values in groups.values()}
        removable = [idx for idx in selected if idx not in grouped_first]
        rng.shuffle(removable)
        for idx in removable[: len(selected) - target]:
            selected.remove(idx)
    anchors = sorted(selected)
    payload: dict[str, Any] = {
        "version": 1,
        "label_fraction": args.label_fraction,
        "seed": args.seed,
        "split_file": str(args.split_file),
        "data_root": str(args.data_root),
        "target_count": target,
        "selected_count": len(anchors),
        "train_pool_count": len(train),
        "structure_count": len(groups),
        "indices": anchors,
        "records": [records[idx] for idx in anchors],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(f"saved_anchors={args.output}")
    print(
        json.dumps(
            {
                k: payload[k]
                for k in (
                    "selected_count",
                    "target_count",
                    "train_pool_count",
                    "structure_count",
                )
            },
            sort_keys=True,
        )
    )


def math_floor(value: float) -> int:
    return int(value // 1)


def evenly_spaced(values: list[int], count: int) -> list[int]:
    if count >= len(values):
        return list(values)
    if count <= 1:
        return [values[len(values) // 2]]
    out = []
    for pos in range(count):
        index = round(pos * (len(values) - 1) / (count - 1))
        out.append(values[index])
    return sorted(set(out))


if __name__ == "__main__":
    main()
