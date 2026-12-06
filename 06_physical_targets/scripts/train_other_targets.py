"""Train one physical observable from scratch or from a TRACE checkpoint."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from device_encoder.data.identifiers import export_archive_id
from device_encoder.graph import collate_device_graphs
from device_encoder.models import build_encoder
from scripts.batch import move_batch

TASKS = (
    "dos",
    "effective_potential",
    "electrostatic_difference_potential",
    "current_density",
)


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write(p, value):
    p = Path(p)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(p)


def save(p, value):
    p = Path(p)
    tmp = p.with_suffix(p.suffix + ".tmp")
    torch.save(value, tmp)
    tmp.replace(p)


def state_digest(state):
    h = hashlib.sha256()
    for k, v in sorted(state.items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def prepare_arrays(path, task):
    with np.load(path, allow_pickle=False) as f:
        a = {k: f[k] for k in f.files}
    if set(a["split"]) != {"train", "val", "test"}:
        raise ValueError("The label pack must contain train, val and test records.")
    assert len(set(a["graph_index"])) == len(a["graph_index"])
    train = a["split"] == "train"
    raw = a["target"].astype(np.float64)
    mask = a["mask"]
    allowed = np.where(mask[train], raw[train], np.nan)
    if task == "dos":
        per = raw / a["atoms"][:, None, None]
        assert (per >= 0).all()
        target = np.log1p(per)
        spec = {"kind": "log1p_per_atom", "scale": 1.0}
    elif task == "current_density":
        scale = np.maximum(np.nanpercentile(np.abs(allowed), 75, axis=(0, 1)), 1e-15)
        target = np.arcsinh(raw / scale)
        spec = {"kind": "asinh", "scale": scale.tolist()}
    else:
        center = np.nanmean(allowed, axis=(0, 1))
        scale = np.maximum(np.nanstd(allowed, axis=(0, 1)), 1e-12)
        target = (raw - center) / scale
        spec = {"kind": "standard", "scale": scale.tolist(), "center": center.tolist()}
    assert np.isfinite(target).all()
    spec.update(
        fit_split="train",
        fit_count=int(train.sum()),
        fit_graph_indices_sha256=hashlib.sha256(
            json.dumps(sorted(map(int, a["graph_index"][train]))).encode()
        ).hexdigest(),
    )
    a["physical"] = raw
    a["target"] = target.astype(np.float32)
    a["normalization"] = spec
    for split in ("train", "val", "test"):
        d = set(a["device_id"][a["split"] == split])
        for other in ("train", "val", "test"):
            if other != split:
                assert not d & set(a["device_id"][a["split"] == other])
    return a


def physical_prediction(pred, spec, atoms):
    pred = np.asarray(pred, dtype=np.float64)
    with np.errstate(over="raise", invalid="raise"):
        if spec["kind"] == "log1p_per_atom":
            return np.expm1(pred) * atoms[:, None, None]
        if spec["kind"] == "asinh":
            return np.sinh(pred) * np.asarray(spec["scale"])
        return pred * np.asarray(spec["scale"]) + np.asarray(spec["center"])


def state_errors(pred, target, mask):
    den = mask.sum(axis=1)
    assert (den > 0).all()
    return (np.where(mask, (pred - target) ** 2, 0).sum(axis=1) / den).mean(axis=1)


def macro(values, devices):
    unique, inverse = np.unique(devices, return_inverse=True)
    return float(np.mean(np.bincount(inverse, weights=values) / np.bincount(inverse)))


def metrics(pred, a, rows):
    pred = np.asarray(pred, dtype=np.float64)
    mask = a["mask"][rows]
    target = a["target"][rows].astype(np.float64)
    dev = a["device_id"][rows]
    transformed = state_errors(pred, target, mask)
    physical = physical_prediction(pred, a["normalization"], a["atoms"][rows])
    raw = a["physical"][rows]
    physical_error = state_errors(physical, raw, mask)
    result = {
        "transformed_mse": macro(transformed, dev),
        "physical_mse": macro(physical_error, dev),
        "state_pooled_transformed_mse": float(transformed.mean()),
        "state_pooled_physical_mse": float(physical_error.mean()),
    }
    result["physical_rmse"] = math.sqrt(result["physical_mse"])
    for c in range(pred.shape[2]):
        e = state_errors(
            physical[:, :, c : c + 1], raw[:, :, c : c + 1], mask[:, :, c : c + 1]
        )
        result[f"component_{c}_rmse"] = math.sqrt(macro(e, dev))
    if a["normalization"]["kind"] == "log1p_per_atom":
        e = physical_error / a["atoms"][rows] ** 2
        result["per_atom_rmse"] = math.sqrt(macro(e, dev))
    if a["normalization"]["kind"] == "standard":
        e = state_errors(physical[:, 51:205], raw[:, 51:205], mask[:, 51:205])
        result["interior_physical_rmse"] = math.sqrt(macro(e, dev))
    if a["normalization"]["kind"] == "asinh":
        for c in range(3):
            active = (
                np.abs(raw[:, :, c]) > np.asarray(a["normalization"]["scale"])[c] * 0.01
            )
            valid = mask[:, :, c] & active
            den = valid.sum(axis=1)
            keep = den > 0
            e = np.where(
                valid, np.sign(physical[:, :, c]) != np.sign(raw[:, :, c]), False
            ).sum(axis=1) / np.maximum(den, 1)
            result[f"component_{c}_active_sign_error"] = (
                macro(e[keep], dev[keep]) if keep.any() else None
            )
    result["selection_mse"] = (
        result["physical_mse"]
        if a["normalization"]["kind"] == "standard"
        else result["transformed_mse"]
    )
    assert all((v is None or math.isfinite(v) for v in result.values()))
    return (result, transformed, physical_error)


class TaskModel(nn.Module):
    def __init__(self, task, arm, checkpoint, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.backbone = build_encoder("proposed", model_size="base")
        if arm == "cl":
            state = torch.load(checkpoint, map_location="cpu", weights_only=False)
            self.backbone.load_state_dict(state["model"], strict=True)
        self.backbone.spectrum_head = nn.Identity()
        self.initial_encoder_sha256 = state_digest(self.backbone.state_dict())
        torch.manual_seed(seed + 1)
        self.points = 200 if task == "dos" else 256
        self.channels = 3 if task == "current_density" else 1
        self.head = nn.Sequential(
            nn.Linear(128, 256),
            nn.GELU(),
            nn.Linear(256, 256),
            nn.GELU(),
            nn.Linear(256, self.points * self.channels),
            nn.Softplus() if task == "dos" else nn.Identity(),
        )
        self.initial_head_sha256 = state_digest(self.head.state_dict())

    def from_features(self, h):
        return self.head(h).reshape(-1, self.points, self.channels)

    def forward(self, graph):
        return self.from_features(self.backbone.encode_behavior(graph))


class Rows(Dataset):
    def __init__(self, rows, graphs):
        self.rows = list(map(int, rows))
        self.graphs = graphs

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, k):
        i = self.rows[k]
        return (i, self.graphs[i])


def collate(items):
    return (
        torch.tensor([x[0] for x in items]),
        collate_device_graphs([x[1] for x in items]),
    )


def loader(rows, graphs, args):
    return DataLoader(
        Rows(rows, graphs),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate,
        pin_memory=str(args.device).startswith("cuda"),
    )


def weighted_loss(prediction, target, mask, weight):
    difference = torch.where(mask, prediction.float() - target, 0)
    per_component = difference.square().sum(dim=1) / mask.sum(dim=1)
    return (per_component.mean(dim=1) * weight).mean()


@torch.inference_mode()
def predict(model, rows, graphs, args, device, features=None):
    model.eval()
    if features is not None:
        parts = [
            model.from_features(features[ids].to(device)).float().cpu().numpy()
            for ids in torch.as_tensor(rows).split(256)
        ]
    else:
        parts = [
            model(move_batch(batch, device)).float().cpu().numpy()
            for _, batch in loader(rows, graphs, args)
        ]
    return np.concatenate(parts)


@torch.inference_mode()
def extract_features(model, rows, graphs, args, device):
    model.eval()
    features = torch.zeros(len(graphs), 128)
    for ids, batch in loader(rows, graphs, args):
        features[ids] = (
            model.backbone.encode_behavior(move_batch(batch, device)).float().cpu()
        )
    return features


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, required=True, help="Prepared label pack with graphs.pt."
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--arm", choices=("scratch", "cl"), required=True)
    parser.add_argument(
        "--stage2", type=Path, help="TRACE Stage 2 checkpoint for the cl arm."
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--tf32", action="store_true")
    parser.add_argument("--fused-optimizer", action="store_true")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--head-epochs", type=int, default=20)
    parser.add_argument(
        "--epochs", type=int, default=800, help="Maximum joint fine-tuning epochs."
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.arm == "cl" and args.stage2 is None:
        parser.error("--stage2 is required for --arm cl")
    if args.arm == "scratch" and args.stage2 is not None:
        parser.error("--stage2 applies only to --arm cl")
    if min(args.head_epochs, args.epochs, args.batch_size) <= 0 or args.num_workers < 0:
        parser.error("Epochs and batch size must be positive and workers nonnegative.")
    if args.seed < 0 or args.seed >= 2**32 - 11000 - args.epochs - args.head_epochs:
        parser.error("Seed is outside the supported range.")
    if torch.device(args.device).type != "cuda" and (
        args.amp or args.tf32 or args.fused_optimizer
    ):
        parser.error("--amp, --tf32 and --fused-optimizer require a CUDA device.")
    return args


def main():
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Use --device cpu.")
        if device.index is not None:
            torch.cuda.set_device(device)
        if args.amp and not torch.cuda.is_bf16_supported():
            raise RuntimeError(
                "The selected device does not support bfloat16. Omit --amp."
            )
        torch.backends.cuda.matmul.allow_tf32 = args.tf32
        torch.backends.cudnn.allow_tf32 = args.tf32
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    last_path = output / "last.pt"
    best_path = output / "best.pt"
    if (output / "result.json").exists():
        raise FileExistsError("Use a new output directory for a completed run.")
    if last_path.exists() != args.resume:
        raise ValueError(
            "Use --resume exactly when the output directory contains last.pt."
        )
    if not args.resume and best_path.exists():
        raise FileExistsError(
            "Use a fresh output directory or restore the missing last.pt."
        )

    ready = json.loads((args.data / "pack_ready.json").read_text())
    graphs_ready = json.loads((args.data / "graphs_ready.json").read_text())
    labels_path = args.data / (args.task + ".npz")
    graphs_path = args.data / "graphs.pt"
    label_hash = sha(labels_path)
    graph_hash = sha(graphs_path)
    if (
        label_hash != ready["artifacts"][args.task]["sha256"]
        or graph_hash != graphs_ready["sha256"]
    ):
        raise ValueError(
            "The prepared label or graph files fail their recorded checksum."
        )
    arrays = prepare_arrays(labels_path, args.task)
    payload = torch.load(graphs_path, map_location="cpu", weights_only=False)
    np.testing.assert_array_equal(payload["graph_indices"], arrays["graph_index"])
    graphs = payload["graphs"]
    if len(graphs) != len(arrays["graph_index"]) or any(
        graph.target_transmission is not None or graph.energy_eV is not None
        for graph in graphs
    ):
        raise ValueError(
            "Expected one structure-only graph per physical-target record."
        )

    model = TaskModel(args.task, args.arm, args.stage2, args.seed).to(device)
    contract = {
        "seed": args.seed,
        "label_seed": ready.get("seed"),
        "task": args.task,
        "arm": args.arm,
        "source_stage2_sha256": sha(args.stage2) if args.stage2 else None,
        "initial_encoder_sha256": model.initial_encoder_sha256,
        "initial_head_sha256": model.initial_head_sha256,
        "labels_sha256": label_hash,
        "graphs_sha256": graph_hash,
        "normalization": arrays["normalization"],
        "head_epochs": args.head_epochs,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "amp": args.amp,
        "tf32": args.tf32,
        "fused_optimizer": args.fused_optimizer,
    }
    if args.resume:
        previous = torch.load(last_path, map_location="cpu", weights_only=False)
        if previous["contract"] != contract or not best_path.exists():
            raise ValueError(
                "The saved run requires the same inputs and options, plus best.pt."
            )
        model.load_state_dict(previous["model"], strict=True)
        best = torch.load(best_path, map_location="cpu", weights_only=False)["best"]
    else:
        previous = None
        best = {"metric": math.inf, "phase": None, "epoch": 0}
    write(output / "contract.json", contract)
    write(output / "normalization.json", arrays["normalization"])

    train_rows = np.flatnonzero(arrays["split"] == "train")
    val_rows = np.flatnonzero(arrays["split"] == "val")
    targets = torch.from_numpy(arrays["target"]).to(device)
    masks = torch.from_numpy(arrays["mask"]).to(device)
    counts = Counter(arrays["device_id"][train_rows])
    weights = torch.ones(len(graphs), device=device)
    weights[torch.as_tensor(train_rows, device=device)] = torch.tensor(
        [
            len(train_rows) / (len(counts) * counts[d])
            for d in arrays["device_id"][train_rows]
        ],
        device=device,
    )
    started = time.monotonic()
    stop_reason = "epochs_complete"
    for phase, limit in (("head", args.head_epochs), ("finetune", args.epochs)):
        frozen = phase == "head"
        if frozen and previous and previous["phase"] == "finetune":
            continue
        if not frozen and not (previous and previous["phase"] == phase):
            model.load_state_dict(
                torch.load(best_path, map_location="cpu", weights_only=False)["model"],
                strict=True,
            )
        for param in model.backbone.parameters():
            param.requires_grad_(not frozen)
        groups = [{"params": model.head.parameters(), "lr": 5e-4, "name": "head"}]
        if not frozen:
            groups.insert(
                0,
                {"params": model.backbone.parameters(), "lr": 5e-5, "name": "encoder"},
            )
        opt = torch.optim.AdamW(groups, weight_decay=1e-5, fused=args.fused_optimizer)
        scheduler = (
            None
            if frozen
            else torch.optim.lr_scheduler.ReduceLROnPlateau(
                opt,
                mode="min",
                factor=0.5,
                patience=12,
                threshold=0.001,
                min_lr=[1e-7, 1e-6],
            )
        )
        first, stale = 1, 0
        if previous and previous["phase"] == phase:
            opt.load_state_dict(previous["optimizer"])
            first, stale = previous["epoch"] + 1, previous["stale"]
            if scheduler is not None:
                scheduler.load_state_dict(previous["scheduler"])
        if first > limit or (not frozen and stale >= 100):
            continue

        features = (
            extract_features(
                model, np.concatenate((train_rows, val_rows)), graphs, args, device
            )
            if frozen
            else None
        )
        for epoch in range(first, limit + 1):
            epoch_seed = args.seed + epoch + (0 if frozen else 10000)
            torch.manual_seed(epoch_seed)
            model.train()
            if frozen:
                model.backbone.eval()
            order = np.random.default_rng(epoch_seed).permutation(train_rows)
            if frozen:
                batches = [
                    (torch.as_tensor(ids), None)
                    for ids in np.array_split(
                        order, math.ceil(len(order) / args.batch_size)
                    )
                ]
            else:
                batches = loader(order, graphs, args)
            running_loss = 0.0
            for ids, batch in batches:
                opt.zero_grad(set_to_none=True)
                indices = ids.to(device)
                with torch.autocast(
                    device.type, enabled=args.amp, dtype=torch.bfloat16
                ):
                    if frozen:
                        prediction = model.from_features(features[ids].to(device))
                    else:
                        prediction = model(move_batch(batch, device))
                loss = weighted_loss(
                    prediction, targets[indices], masks[indices], weights[indices]
                )
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite training loss.")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                running_loss += float(loss.detach()) * len(ids)

            val = predict(model, val_rows, graphs, args, device, features)
            validation, _, _ = metrics(val, arrays, val_rows)
            metric = validation["selection_mse"]
            if scheduler is not None:
                scheduler.step(metric)
            improved = metric < best["metric"]
            if improved:
                best = {"metric": metric, "phase": phase, "epoch": epoch}
                stale = 0
            else:
                stale += 1
            state = {
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "scheduler": scheduler.state_dict() if scheduler is not None else None,
                "contract": contract,
                "phase": phase,
                "epoch": epoch,
                "best": best,
                "stale": stale,
            }
            if improved:
                save(best_path, state)
            if epoch % 10 == 0 or epoch == limit or stale >= 100:
                save(last_path, state)
            record = {
                "phase": phase,
                "epoch": epoch,
                "train_loss": running_loss / len(train_rows),
                "validation": validation,
                "best": best,
                "stale": stale,
                "learning_rates": {g["name"]: g["lr"] for g in opt.param_groups},
            }
            with (output / "history.jsonl").open("a", encoding="utf-8") as history:
                history.write(json.dumps(record) + "\n")
            print(json.dumps(record), flush=True)
            if not frozen and stale >= 100:
                stop_reason = "early_stop"
                break

    selected = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(selected["model"], strict=True)
    test_rows = np.flatnonzero(arrays["split"] == "test")
    prediction = predict(model, test_rows, graphs, args, device)
    values, transformed, physical = metrics(prediction, arrays, test_rows)
    np.savez_compressed(
        output / "test_predictions.npz",
        prediction=prediction,
        target=arrays["target"][test_rows],
        physical_target=arrays["physical"][test_rows],
        mask=arrays["mask"][test_rows],
        coordinate=arrays["coordinate"][test_rows],
        atoms=arrays["atoms"][test_rows],
        graph_index=arrays["graph_index"][test_rows],
        device_id=np.array(
            [export_archive_id(str(value)) for value in arrays["device_id"][test_rows]]
        ),
        transformed_state_mse=transformed,
        physical_state_mse=physical,
    )
    result = {
        "task": args.task,
        "arm": args.arm,
        "seed": args.seed,
        "contract": contract,
        "best": best,
        "selected_sha256": sha(best_path),
        "test": values,
        "elapsed_hours": (time.monotonic() - started) / 3600,
        "stop_reason": stop_reason,
    }
    write(output / "result.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
