"""Train a MEGNet task readout on frozen, audited backbone features.

Exports ordinary model checkpoints usable by train_npz --init-checkpoint.
No test split is evaluated, and no network architecture is changed.
"""

from __future__ import annotations
import argparse, hashlib, json, math, time
from pathlib import Path
import torch
from device_encoder.models import build_encoder
from scripts.train_npz import resolve_device


def readout_forward(model, backbone, bias, energy):
    h = model.bias_film(model.graph_proj(backbone), bias)
    return model.spectrum_head(h, energy.expand(len(h), -1))[:, :, 0]


def validate_cache(cache):
    n = len(cache["indices"])
    assert cache["backbone"].shape == (n, 384)
    assert cache["bias"].shape == (n, 2) and cache["targets"].shape == (n, 200)
    train = set(cache["split"]["train"])
    val = set(cache["split"]["val"])
    test = set(cache["split"]["test"])
    ids = cache["indices"].tolist()
    assert len(ids) == len(set(ids)) and set(ids) == train | val
    assert not train & val and (not (train | val) & test)
    assert (
        cache["audit"]["test_used"] is False
        and cache["audit"]["all_bias_invariant_groups_verified"] is True
    )
    for key in ("backbone", "bias", "targets", "energy"):
        assert torch.isfinite(cache[key]).all(), key
    return (
        torch.tensor([i for i, idx in enumerate(ids) if idx in train]),
        torch.tensor([i for i, idx in enumerate(ids) if idx in val]),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, required=True)
    args = p.parse_args()
    if args.epochs <= 0:
        p.error("--epochs must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "result.json").exists():
        print((args.output / "result.json").read_text())
        return
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    cache = torch.load(args.cache, map_location="cpu", weights_only=False)
    train_ids, val_ids = validate_cache(cache)
    source_sha = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    assert source_sha == cache["checkpoint_sha256"], (
        "Cached backbone and initialization weights differ"
    )
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = build_encoder("megnet", model_size="base").to(device)
    missing, unexpected = model.load_state_dict(
        {
            k: v
            for k, v in checkpoint["model"].items()
            if not k.startswith("spectrum_head.")
        },
        strict=False,
    )
    assert not unexpected and all((k.startswith("spectrum_head.") for k in missing))
    for param in model.parameters():
        param.requires_grad_(False)
    head = list(model.spectrum_head.parameters())
    readout = list(model.graph_proj.parameters()) + list(model.bias_film.parameters())
    for param in head:
        param.requires_grad_(True)
    for param in readout:
        param.requires_grad_(True)
    groups = [
        {"params": head, "lr": 0.001, "name": "head"},
        {"params": readout, "lr": 0.0002, "name": "readout"},
    ]
    trainable = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(groups, weight_decay=0.0001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        patience=12,
        factor=0.5,
        threshold=0.0001,
        threshold_mode="abs",
        min_lr=1e-06,
    )
    x, bias, targets, energy = [
        cache[k].to(device) for k in ("backbone", "bias", "targets", "energy")
    ]
    train_ids, val_ids = (train_ids.to(device), val_ids.to(device))

    def predict(ids):
        return readout_forward(model, x[ids], bias[ids], energy)

    @torch.no_grad()
    def evaluate(ids):
        total = torch.zeros((), dtype=torch.float64, device=device)
        for ix in ids.split(128):
            total += (predict(ix) - targets[ix]).square().double().sum()
        return float(total / (len(ids) * len(energy)))

    curve = []
    best = math.inf
    best_epoch = 0
    started = time.monotonic()
    for epoch in range(1, args.epochs + 1):
        model.train()
        generator = torch.Generator(device=device).manual_seed(args.seed + epoch)
        order = train_ids[
            torch.randperm(len(train_ids), generator=generator, device=device)
        ]
        online_sum = torch.zeros((), device=device)
        for ix in order.split(64):
            optimizer.zero_grad(set_to_none=True)
            loss = (predict(ix) - targets[ix]).square().mean()
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("Nonfinite cached-readout loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 0.5, error_if_nonfinite=True)
            optimizer.step()
            online_sum += loss.detach() * len(ix)
        model.eval()
        val = evaluate(val_ids)
        if not math.isfinite(val):
            raise FloatingPointError("Nonfinite cached-readout validation")
        row = {
            "epoch": epoch,
            "train": float(online_sum / len(train_ids)),
            "val": val,
            "elapsed_seconds": time.monotonic() - started,
        }
        curve.append(row)
        scheduler.step(val)
        if val < best:
            best = val
            best_epoch = epoch
            payload = {
                "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "epoch": epoch,
                "val_log_mse": val,
                "selection_log_mse": val,
                "metric_source": "val",
                "encoder": "megnet",
                "model_size": "base",
                "config": checkpoint["config"],
                "energy_eV": energy.cpu(),
                "cached_readout": {
                    "mode": "all_readout",
                    "source_sha256": source_sha,
                    "split_sha256": cache["audit"]["split_sha256"],
                    "test_used": False,
                },
            }
            torch.save(payload, args.output / "best.pt")
        if epoch % 10 == 0:
            print(json.dumps(row), flush=True)
        if epoch - best_epoch >= 50:
            break
    best_checkpoint = torch.load(
        args.output / "best.pt", map_location="cpu", weights_only=False
    )
    model.load_state_dict(best_checkpoint["model"], strict=True)
    model.eval()
    result = {
        "mode": "all_readout",
        "best_epoch": best_epoch,
        "best_val_log_mse": best,
        "train_at_best": evaluate(train_ids),
        "last_epoch": epoch,
        "elapsed_seconds": time.monotonic() - started,
        "train_records": len(train_ids),
        "val_records": len(val_ids),
        "test_evaluated": False,
        "source_sha256": source_sha,
        "curve": curve,
        "checkpoint": str(args.output / "best.pt"),
    }
    (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "curve"}), flush=True)


if __name__ == "__main__":
    main()
