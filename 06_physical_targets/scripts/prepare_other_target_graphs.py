"""Prepare structure-only graphs for the physical-target label pack."""

from pathlib import Path
import argparse, json, sys, time
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from device_encoder.data.identifiers import (
    export_archive_id,
    public_prediction_metadata,
)
from device_encoder.data.precomputed_dataset import PrecomputedDeviceGraphDataset
from scripts.graph_index import dataset_records_from_manifest
from scripts.train_other_targets import TASKS, prepare_arrays, sha, write


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--graphs", type=Path, required=True)
    args = ap.parse_args()
    ready = json.loads((args.data / "pack_ready.json").read_text())
    assert (
        sha(args.graphs / "manifest.jsonl")
        == ready["source_ready"]["original_graph_manifest_sha256"]
    )
    assert sha(args.data / "subset.json") == ready["subset_sha256"]
    rows = json.loads((args.data / "subset.json").read_text())["records"]
    arrays = {t: prepare_arrays(args.data / (t + ".npz"), t) for t in TASKS}
    for t, a in arrays.items():
        assert sha(args.data / (t + ".npz")) == ready["artifacts"][t]["sha256"]
    base = arrays["dos"]
    record_index = dataset_records_from_manifest(args.graphs)
    dataset = PrecomputedDeviceGraphDataset(args.graphs, cache_size=2)
    graphs = []
    started = time.monotonic()
    for i, r in enumerate(rows):
        idx = r["graph_index"]
        assert idx == int(base["graph_index"][i])
        for t in TASKS:
            assert int(arrays[t]["graph_index"][i]) == idx
        original = record_index[idx]
        assert (
            export_archive_id(str(original["archive_path"]))
            == export_archive_id(str(r["archive_path"]))
            and original["bias_index"] == r["bias_index"]
        )
        graph = dataset.structure_at(idx)
        assert graph.atomic_numbers.numel() == int(base["atoms"][i]), (
            "atom_count",
            idx,
            graph.atomic_numbers.numel(),
            int(base["atoms"][i]),
        )
        assert graph.target_transmission is None and graph.energy_eV is None
        graph.metadata = public_prediction_metadata(graph.metadata)
        graphs.append(graph)
        if i % 1000 == 0:
            print(
                json.dumps({"graph_records": i, "seconds": time.monotonic() - started}),
                flush=True,
            )
    temp = args.data / "graphs.pt.tmp"
    torch.save(dict(graph_indices=base["graph_index"], graphs=graphs), temp)
    temp.replace(args.data / "graphs.pt")
    write(
        args.data / "graphs_ready.json",
        dict(
            status="ready",
            rows=len(graphs),
            atom_count_all_verified=True,
            graph_identity_all_verified=True,
            sha256=sha(args.data / "graphs.pt"),
            bytes=(args.data / "graphs.pt").stat().st_size,
            normalization={t: arrays[t]["normalization"] for t in TASKS},
            seconds=time.monotonic() - started,
        ),
    )
    print((args.data / "graphs_ready.json").read_text())


if __name__ == "__main__":
    main()
