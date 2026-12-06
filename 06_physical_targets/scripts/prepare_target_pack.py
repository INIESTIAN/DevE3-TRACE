"""Create a compact physical-target label pack from audited source data."""

from pathlib import Path
import argparse
from collections import Counter, defaultdict
import json, hashlib, random, time
import numpy as np
import h5py
from device_encoder.data.identifiers import export_archive_id

TASKS = (
    "dos",
    "effective_potential",
    "electrostatic_difference_potential",
    "current_density",
)
TRAIN_LABEL_FRACTION = 0.1


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(p, x):
    p.write_text(json.dumps(x, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, required=True, help="Audited source with READY.json."
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--identities", type=Path, required=True)
    parser.add_argument("--stage2-anchors", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    DATA = args.source
    OUT = args.output
    started = time.monotonic()
    OUT.mkdir(exist_ok=True, parents=True)
    ready = json.loads((DATA / "READY.json").read_text())
    assert sha(DATA / "manifest/records.jsonl") == ready["records_sha256"]
    allrows = [
        json.loads(s)
        for s in (DATA / "manifest/records.jsonl").read_text().splitlines()
    ]
    rows = [r for r in allrows if r["primary_eligible"]]
    splits = ("train", "val", "test")
    if {r["split"] for r in rows} != set(splits):
        raise ValueError("Eligible records must include train, val and test splits.")
    assert all(r["tasks"][t]["valid"] for r in rows for t in TASKS)
    identities = [json.loads(s) for s in args.identities.read_text().splitlines()]
    for r in rows:
        a = identities[r["graph_index"]]
        assert all(
            (a[k] == r[k] for k in ("archive_path", "bias_index", "source_id", "split"))
        )
        r["canonical_device_id"] = a["device_id"]
    dev = {
        s: set((r["canonical_device_id"] for r in rows if r["split"] == s))
        for s in splits
    }
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        assert not dev[a] & dev[b]
        assert not {r["physical_metadata_sha256"] for r in rows if r["split"] == a} & {
            r["physical_metadata_sha256"] for r in rows if r["split"] == b
        }
    train = sorted(
        [r for r in rows if r["split"] == "train"], key=lambda r: r["graph_index"]
    )
    groups = defaultdict(list)
    for r in train:
        groups[r["canonical_device_id"]].append(r)
    selected = set()
    for values in groups.values():
        values.sort(key=lambda r: r["bias_index"])
        n = max(1, int(len(values) * TRAIN_LABEL_FRACTION))
        pos = (
            [len(values) // 2]
            if n == 1
            else [round(i * (len(values) - 1) / (n - 1)) for i in range(n)]
        )
        selected.update((values[i]["graph_index"] for i in pos))
    rng = random.Random(args.seed)
    remaining = [r["graph_index"] for r in train if r["graph_index"] not in selected]
    rng.shuffle(remaining)
    # Keep every device represented even if its bias sweep contains few samples.
    target_count = max(len(selected), int(len(train) * TRAIN_LABEL_FRACTION))
    selected.update(remaining[: target_count - len(selected)])
    rows = sorted(
        [r for r in rows if r["split"] != "train" or r["graph_index"] in selected],
        key=lambda r: r["graph_index"],
    )
    anchor = json.loads(args.stage2_anchors.read_text())["indices"]
    lookup = {r["graph_index"]: r for r in allrows}
    assert all((identities[i]["split"] == "train" for i in anchor))
    anchor_dev = {identities[i]["device_id"] for i in anchor}
    assert not anchor_dev & (dev["val"] | dev["test"])
    valtest_meta = {
        r["physical_metadata_sha256"] for r in rows if r["split"] != "train"
    }
    assert (
        not {lookup[i]["physical_metadata_sha256"] for i in anchor if i in lookup}
        & valtest_meta
    )
    write(
        OUT / "subset.json",
        {
            "seed": args.seed,
            "fraction": TRAIN_LABEL_FRACTION,
            "actual_fraction": len(selected) / len(train),
            "indices": sorted(selected),
            "records": [
                {
                    "graph_index": row["graph_index"],
                    "archive_path": export_archive_id(str(row["archive_path"])),
                    "bias_index": row["bias_index"],
                }
                for row in rows
            ],
            "stage2_anchor_ids_sha256": hashlib.sha256(
                json.dumps(anchor).encode()
            ).hexdigest(),
        },
    )
    hashes = (
        json.loads((DATA / "audit/shard_hashes.json").read_text())
        if (DATA / "audit/shard_hashes.json").exists()
        else json.loads((DATA / "shard_hashes.json").read_text())
    )
    byshard = defaultdict(list)
    for i, r in enumerate(rows):
        byshard[r["shard_path"]].append((i, r))
    targets = {t: [None] * len(rows) for t in TASKS}
    masks = {t: [None] * len(rows) for t in TASKS}
    coords = {t: [None] * len(rows) for t in TASKS}
    atoms = np.empty(len(rows), dtype=np.int64)
    units = {
        "dos": "1/eV",
        "effective_potential": "eV",
        "electrostatic_difference_potential": "V",
        "current_density": "A/Angstrom^2",
    }
    for k, (shard, entries) in enumerate(byshard.items()):
        assert sha(DATA / shard) == hashes[shard]
        with h5py.File(DATA / shard, "r") as f:
            for i, r in entries:
                g = f[r["group"]]
                assert (
                    int(g.attrs["graph_index"]) == r["graph_index"]
                    and g.attrs["sample_id"] == r["sample_id"]
                )
                md = json.loads(g["dos"].attrs["metadata_json"])
                atoms[i] = int(md["atoms"])
                assert atoms[i] > 0
                for t in TASKS:
                    h = g[t]
                    assert h.attrs["unit"] == units[t]
                    y = np.asarray(h["target"], np.float32)
                    m = np.asarray(h["mask"], bool)
                    x = np.asarray(h["coordinate"], np.float32)
                    assert (
                        y.shape
                        == m.shape
                        == (
                            (200, 1)
                            if t == "dos"
                            else (256, 3 if t == "current_density" else 1)
                        )
                    )
                    assert np.isfinite(y).all() and np.isfinite(x).all() and m.any()
                    if t == "dos":
                        np.testing.assert_allclose(
                            np.asarray(h["target_per_atom"]),
                            y / atoms[i],
                            rtol=2e-06,
                            atol=1e-09,
                        )
                        assert (y >= 0).all()
                    targets[t][i] = y
                    masks[t][i] = m
                    coords[t][i] = x
        if k % 80 == 0:
            print(json.dumps({"shards": k, "total": len(byshard)}), flush=True)
    common = dict(
        graph_index=np.array([r["graph_index"] for r in rows]),
        split=np.array([r["split"] for r in rows]),
        device_id=np.array(
            [export_archive_id(str(r["canonical_device_id"])) for r in rows]
        ),
        atoms=atoms,
    )
    artifacts = {}
    for t in TASKS:
        coord = np.stack(coords[t])
        y = np.stack(targets[t])
        mask = np.stack(masks[t])
        if t == "dos":
            np.testing.assert_allclose(
                coord, np.broadcast_to(coord[0], coord.shape), atol=1e-06, rtol=0
            )
        path = OUT / (t + ".npz")
        np.savez_compressed(path, **common, target=y, mask=mask, coordinate=coord)
        artifacts[t] = {
            "file": path.name,
            "sha256": sha(path),
            "bytes": path.stat().st_size,
            "shape": list(y.shape),
            "masked_points": int((~mask).sum()),
            "unit": units[t],
        }
    audit = dict(
        status="ready",
        seed=args.seed,
        source_ready={
            "original_graph_manifest_sha256": ready["original_graph_manifest_sha256"]
        },
        subset_sha256=sha(OUT / "subset.json"),
        counts=dict(Counter(common["split"])),
        device_counts={k: len(v) for k, v in dev.items()},
        missing_dos=0,
        stage2_anchor_disjoint=True,
        selected_shards_checked=len(byshard),
        artifacts=artifacts,
        seconds=time.monotonic() - started,
    )
    write(OUT / "pack_ready.json", audit)
    print(json.dumps(audit), flush=True)


if __name__ == "__main__":
    main()
