"""Extract frozen MEGNet backbone features for readout adaptation."""

import argparse
import hashlib
from pathlib import Path

import torch

from device_encoder.data import collate_device_graphs
from device_encoder.data.precomputed_dataset import _payload_to_graph
from device_encoder.models import build_encoder
from scripts.train_npz import move_batch, resolve_device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    device = resolve_device(args.device)

    package = torch.load(args.package, map_location="cpu", weights_only=False)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = build_encoder("megnet", model_size="base").to(device).eval()
    model.load_state_dict(checkpoint["model"], strict=True)
    features = []

    def capture_input(module, inputs):
        features.append(inputs[0].detach().cpu())

    with torch.inference_mode():
        hook = model.graph_proj.register_forward_pre_hook(capture_input)
        try:
            for start in range(0, len(package["graphs"]), 2):
                graphs = [
                    _payload_to_graph(item)
                    for item in package["graphs"][start : start + 2]
                ]
                batch = move_batch(collate_device_graphs(graphs), device)
                model.encode_behavior(batch)
        finally:
            hook.remove()
    cache = {key: value for key, value in package.items() if key != "graphs"}
    cache["backbone"] = torch.cat(features)[package["graph_ids"]]
    cache["checkpoint_sha256"] = hashlib.sha256(
        args.checkpoint.read_bytes()
    ).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, args.output)


if __name__ == "__main__":
    main()
