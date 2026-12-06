"""Build the train/validation package for MEGNet readout adaptation."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from device_encoder.data import (
    PrecomputedDeviceGraphDataset,
    collate_device_graphs,
    resample_transmission_batch,
)
from device_encoder.data.identifiers import export_archive_id
from device_encoder.models.cgcnn import extract_bias_features


def signature(g):
    h = hashlib.sha256()
    for name in g.x:
        x = g.x[name]
        if name == "atom":
            x = x[:, :6]
        elif name == "gate_slab":
            x = x.clone()
            x[:, 1] = 0
        elif name == "electrode":
            x = x.clone()
            x[:, 2] = 0
        h.update(str((name, tuple(x.shape))).encode())
        h.update(x.contiguous().numpy().tobytes())
    for name in g.edge_index:
        h.update(str(name).encode())
        for t in (g.edge_index[name], g.edge_vec[name]):
            h.update(str(tuple(t.shape)).encode())
            h.update(t.contiguous().numpy().tobytes())
    for t in (g.atomic_numbers, g.lattice):
        h.update(t.contiguous().numpy().tobytes())
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--energy-min", type=float, required=True)
    parser.add_argument("--energy-max", type=float, required=True)
    parser.add_argument("--energy-points", type=int, default=200)
    args = parser.parse_args()

    split_bytes = args.split_file.read_bytes()
    split = json.loads(split_bytes)
    wanted = sorted(set(split["train"]) | set(split["val"]))
    if set(wanted) & set(split["test"]):
        raise ValueError("Test indices overlap the readout adaptation split.")
    dataset = PrecomputedDeviceGraphDataset(args.data_root, cache_size=1)
    energy = torch.linspace(args.energy_min, args.energy_max, args.energy_points)
    groups = {}
    graphs, graph_ids, biases, targets = [], [], [], []
    for index in wanted:
        graph = dataset[index]
        key = graph.metadata["archive_path"]
        shape_hash = signature(graph)
        if key not in groups:
            groups[key] = (len(graphs), shape_hash)
            graphs.append(
                {
                    "x": graph.x,
                    "pos": graph.pos,
                    "edge_index": graph.edge_index,
                    "edge_vec": graph.edge_vec,
                    "atomic_numbers": graph.atomic_numbers,
                    "lattice": graph.lattice,
                    "metadata": {
                        "archive_path": export_archive_id(str(key)),
                        "bias_index": int(graph.metadata["bias_index"]),
                    },
                }
            )
        graph_id, reference = groups[key]
        if reference != shape_hash:
            raise ValueError(
                f"Bias-invariant graph fields differ within device archive {key}."
            )
        if (
            not torch.all(graph.energy_eV[1:] > graph.energy_eV[:-1])
            or not torch.isfinite(graph.target_transmission).all()
            or not (graph.target_transmission >= 0).all()
        ):
            raise ValueError(f"Invalid raw transmission for record {index}.")
        batch = collate_device_graphs([graph])
        biases.append(extract_bias_features(batch)[0])
        target = (
            resample_transmission_batch(
                batch.energy_eV,
                batch.target_transmission,
                energy,
                energy_mask=batch.energy_mask,
                target_mask=batch.target_mask,
            )
            .clamp_min(1e-12)
            .log10()
        )
        targets.append(target[0, :, 0])
        graph_ids.append(graph_id)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "graphs": graphs,
            "indices": torch.tensor(wanted),
            "graph_ids": torch.tensor(graph_ids),
            "bias": torch.stack(biases),
            "targets": torch.stack(targets),
            "energy": energy,
            "split": split,
            "audit": {
                "split_sha256": hashlib.sha256(split_bytes).hexdigest(),
                "test_used": False,
                "all_bias_invariant_groups_verified": True,
            },
        },
        args.output,
    )


if __name__ == "__main__":
    main()
