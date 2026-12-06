from __future__ import annotations
import argparse
from collections import defaultdict
from dataclasses import asdict, is_dataclass
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time
from typing import Any
import torch
from torch.utils.data import DataLoader, Subset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from device_encoder.data import (
    NpzTransmissionDataset,
    PrecomputedDeviceGraphDataset,
    collate_device_graphs,
    common_energy_window,
    resample_transmission_batch,
)
from device_encoder.graph import DeviceGraphBuilder, DeviceGraphBuilderConfig
from device_encoder.models import build_encoder
from device_encoder.data.identifiers import public_prediction_metadata


def add_acceleration_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--amp-dtype", choices=["float16", "bfloat16"], default="float16"
    )
    parser.add_argument("--tf32", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--fused-optimizer", action=argparse.BooleanOptionalAction, default=False
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train comparable device spectrum encoders."
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument(
        "--data-format", choices=["auto", "npz", "precomputed"], default="auto"
    )
    parser.add_argument("--encoder", choices=("megnet",), default="megnet")
    parser.add_argument(
        "--model-size", choices=["lite", "base", "large"], default="base"
    )
    parser.add_argument("--output-dir", type=Path, default=Path("runs/device_encoder"))
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument(
        "--init-checkpoint",
        type=Path,
        default=None,
        help="Initialize model weights from a checkpoint.",
    )
    parser.add_argument(
        "--init-exclude-prefix",
        action="append",
        default=[],
        help="State-dict prefix to leave freshly initialized when loading --init-checkpoint; may be repeated.",
    )
    parser.add_argument(
        "--strict-init-load",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Require the initialization checkpoint to match exactly apart from --init-exclude-prefix keys.",
    )
    parser.add_argument(
        "--resume-checkpoint",
        type=Path,
        default=None,
        help="Resume training from a saved train_npz.py checkpoint, including optimizer state and epoch.",
    )
    parser.add_argument(
        "--resume-best-checkpoint",
        type=Path,
        default=None,
        help="Optional best checkpoint to preserve when resuming into a new output directory.",
    )
    parser.add_argument("--split-file", type=Path, default=None)
    parser.add_argument(
        "--train-indices-file",
        type=Path,
        default=None,
        help="JSON list of dataset indices allowed for training labels.",
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument(
        "--skip-test",
        action="store_true",
        help="Train/select on train/val only; do not evaluate or save test predictions.",
    )
    parser.add_argument(
        "--stop-after-epoch",
        type=int,
        default=None,
        help="Pause after this absolute epoch without changing the total scheduler horizon.",
    )
    parser.add_argument(
        "--batch-size", type=int, default=2, help="Per-process batch size."
    )
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--lr", type=float, default=0.0002)
    parser.add_argument(
        "--head-lr",
        type=float,
        default=None,
        help="Optional learning rate for spectrum_head; --lr remains the encoder rate.",
    )
    parser.add_argument(
        "--head-warmup-epochs",
        type=int,
        default=0,
        help="Train only spectrum_head for this many epochs before joint fine-tuning.",
    )
    parser.add_argument(
        "--bias-film-in-head-group",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Legacy option that trains bias_film with spectrum_head instead of preserving it with the encoder.",
    )
    parser.add_argument(
        "--graph-proj-in-head-group",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Train graph_proj with the supervised head group, including during head-only warmup.",
    )
    parser.add_argument(
        "--encoder-unfreeze-warmup-epochs",
        type=int,
        default=0,
        help="After head-only training, linearly restore non-head parameter groups over this many epochs.",
    )
    parser.add_argument(
        "--progressive-unfreeze-group",
        action="append",
        default=[],
        metavar="PREFIX:EPOCH:LR[:MIN_LR]",
        help="Create a named encoder parameter group that starts updating at EPOCH; may be repeated.",
    )
    parser.add_argument(
        "--freeze-unmatched-encoder",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Keep encoder parameters outside progressive groups permanently frozen.",
    )
    parser.add_argument(
        "--lr-scheduler", choices=["none", "cosine", "plateau"], default="none"
    )
    parser.add_argument(
        "--resume-cosine-from-checkpoint",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="When resuming, decay smoothly from the checkpoint LR to --min-lr at --epochs.",
    )
    parser.add_argument("--warmup-epochs", type=int, default=0)
    parser.add_argument("--min-lr", type=float, default=0.0)
    parser.add_argument("--lr-plateau-factor", type=float, default=0.5)
    parser.add_argument("--lr-plateau-patience", type=int, default=8)
    parser.add_argument("--lr-plateau-threshold", type=float, default=0.0001)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--early-stopping-patience", type=int, default=20)
    parser.add_argument("--early-stopping-min-delta", type=float, default=0.0)
    parser.add_argument("--early-stopping-start-epoch", type=int, default=1)
    parser.add_argument("--checkpoint-interval", type=int, default=0)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--test-fraction", type=float, default=0.1)
    parser.add_argument("--max-archives", type=int, default=None)
    parser.add_argument("--max-steps-per-epoch", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--prefetch-factor", type=int, default=None)
    parser.add_argument("--graph-cache-size", type=int, default=2)
    parser.add_argument(
        "--preload-graphs", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument(
        "--log-interval",
        type=int,
        default=0,
        help="Print train progress every N batches.",
    )
    parser.add_argument("--energy-min", type=float, default=None)
    parser.add_argument("--energy-max", type=float, default=None)
    parser.add_argument("--energy-points", type=int, default=200)
    parser.add_argument(
        "--no-bias-film",
        action="store_true",
        help="Disable FiLM only for CGCNN baselines.",
    )
    parser.add_argument(
        "--dropout-override",
        type=float,
        default=None,
        help="Set all nn.Dropout probabilities to this value.",
    )
    parser.add_argument(
        "--amp", action="store_true", help="Use CUDA automatic mixed precision."
    )
    add_acceleration_args(parser)
    parser.add_argument("--save-predictions", action="store_true")
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--full-metrics",
        action="store_true",
        help="Compute supplementary spectral errors.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_acceleration(args)
    if args.init_checkpoint is not None and args.resume_checkpoint is not None:
        raise ValueError(
            "--init-checkpoint and --resume-checkpoint cannot be used together"
        )
    if args.init_exclude_prefix and args.init_checkpoint is None:
        raise ValueError("--init-exclude-prefix requires --init-checkpoint")
    if args.strict_init_load and args.init_checkpoint is None:
        raise ValueError("--strict-init-load requires --init-checkpoint")
    if args.resume_cosine_from_checkpoint and args.resume_checkpoint is None:
        raise ValueError("--resume-cosine-from-checkpoint requires --resume-checkpoint")
    if args.resume_cosine_from_checkpoint and args.lr_scheduler != "cosine":
        raise ValueError(
            "--resume-cosine-from-checkpoint requires --lr-scheduler cosine"
        )
    if args.progressive_unfreeze_group and args.head_lr is None:
        raise ValueError("--progressive-unfreeze-group requires an explicit --head-lr")
    if args.early_stopping_start_epoch <= 0:
        raise ValueError("--early-stopping-start-epoch must be positive")
    if args.checkpoint_interval < 0:
        raise ValueError("--checkpoint-interval cannot be negative")
    device = resolve_device(args.device)
    set_seed(args.seed)
    output_dir = args.output_dir / args.encoder / f"seed_{args.seed}"
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset = build_dataset(args)
    if len(dataset) == 0:
        raise RuntimeError(f"No usable records found under {args.data_root}")
    split = load_or_create_split(dataset, args, output_dir, device)
    train_set = Subset(dataset, split["train"])
    val_set = Subset(dataset, split["val"])
    test_set = Subset(dataset, split["test"])
    energy_min, energy_max = resolve_energy_window(dataset, args, device)
    energy_grid = torch.linspace(
        energy_min, energy_max, args.energy_points, dtype=torch.float32, device=device
    )
    write_json(
        output_dir / "run_config.json",
        {
            "args": {
                key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()
            },
            "energy_grid": {
                "min_eV": energy_min,
                "max_eV": energy_max,
                "points": args.energy_points,
                "target": "log10(clamp_min(T_impl, 1e-12))",
            },
            "split_counts": {key: len(value) for key, value in split.items()},
        },
    )
    train_loader = make_loader(train_set, args, device, shuffle=True)
    val_loader = (
        make_loader(val_set, args, device, shuffle=False) if len(val_set) else None
    )
    test_loader = (
        make_loader(test_set, args, device, shuffle=False)
        if len(test_set) and (not args.skip_test)
        else None
    )
    set_seed(args.seed)
    model = build_encoder(
        args.encoder, model_size=args.model_size, use_bias_film=not args.no_bias_film
    ).to(device)
    dropout_changes = apply_dropout_override(model, args.dropout_override)
    if dropout_changes:
        print(
            f"dropout_override={args.dropout_override} modules_changed={dropout_changes}",
            flush=True,
        )
    resume_checkpoint = None
    if args.init_checkpoint is not None:
        load_model_state(
            model,
            args.init_checkpoint,
            device,
            exclude_prefixes=args.init_exclude_prefix,
            strict=args.strict_init_load,
        )
    if args.resume_checkpoint is not None:
        resume_checkpoint = load_checkpoint(args.resume_checkpoint, device)
        state = resume_checkpoint.get("model", resume_checkpoint)
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(
            f"resume_checkpoint={args.resume_checkpoint} missing_keys={len(missing)} unexpected_keys={len(unexpected)}",
            flush=True,
        )
    raw_model = model
    optimizer = build_optimizer(raw_model, args)
    scaler = make_grad_scaler(args, device)
    best_val = float("inf")
    best_epoch = 0
    best_metric_source = "none"
    stale_epochs = 0
    lr_plateau_best = float("inf")
    lr_plateau_bad_epochs = 0
    checkpoint_path = args.checkpoint or output_dir / "checkpoints" / "best.pt"
    if args.epochs == 0 and args.init_checkpoint is not None:
        evaluation_checkpoint = load_checkpoint(
            args.init_checkpoint, torch.device("cpu")
        )
        if not checkpoint_is_eligible(evaluation_checkpoint):
            raise RuntimeError(
                f"Refusing ineligible evaluation checkpoint: {args.init_checkpoint}"
            )
        checkpoint_path = args.init_checkpoint
        best_epoch = int(evaluation_checkpoint.get("epoch", 0))
        best_val = float(
            evaluation_checkpoint.get(
                "selection_log_mse", evaluation_checkpoint["val_log_mse"]
            )
        )
        best_metric_source = str(evaluation_checkpoint.get("metric_source", "val"))
        del evaluation_checkpoint
    last_path = output_dir / "checkpoints" / "last.pt"
    start_epoch = 1
    if resume_checkpoint is not None:
        resume_best_path = args.resume_best_checkpoint or infer_resume_best_checkpoint(
            args.resume_checkpoint
        )
        resume_best_checkpoint = resume_checkpoint
        resume_best_loaded = False
        if resume_best_path is not None and resume_best_path.exists():
            resume_best_checkpoint = load_checkpoint(resume_best_path, device)
            resume_best_loaded = checkpoint_is_eligible(resume_best_checkpoint)
            if resume_best_loaded and checkpoint_path != resume_best_path:
                checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(resume_best_path, checkpoint_path)
        if "optimizer" in resume_checkpoint:
            optimizer.load_state_dict(resume_checkpoint["optimizer"])
        start_epoch = int(resume_checkpoint.get("epoch", 0)) + 1
        if args.resume_cosine_from_checkpoint:
            for group in optimizer.param_groups:
                group["resume_cosine_lr"] = float(group["lr"])
                group["resume_cosine_epoch"] = start_epoch - 1
        best_epoch = int(
            resume_best_checkpoint.get("epoch", resume_checkpoint.get("epoch", 0))
        )
        best_val = float(
            resume_best_checkpoint.get(
                "selection_log_mse",
                resume_best_checkpoint.get("val_log_mse", float("inf")),
            )
        )
        best_metric_source = str(resume_best_checkpoint.get("metric_source", "resume"))
        if not resume_best_loaded:
            best_epoch = 0
            best_val = float("inf")
            best_metric_source = "none"
        lr_plateau_best = best_val
        training_state = resume_checkpoint.get("training_state", {})
        stale_epochs = int(training_state.get("stale_epochs", 0))
        lr_plateau_best = float(training_state.get("lr_plateau_best", lr_plateau_best))
        lr_plateau_bad_epochs = int(training_state.get("lr_plateau_bad_epochs", 0))
        if "scaler" in training_state:
            scaler.load_state_dict(training_state["scaler"])
        restore_rng_state(training_state, device)
        current_lr = float(optimizer.param_groups[0]["lr"])
        print(
            f"resumed_training=1 start_epoch={start_epoch} best_epoch={best_epoch} best_val_log_mse={best_val:.6g} lr={current_lr:.6g}",
            flush=True,
        )
        if args.resume_cosine_from_checkpoint:
            resume_lrs = ",".join(
                (
                    f"{float(group['resume_cosine_lr']):.8g}"
                    for group in optimizer.param_groups
                )
            )
            print(
                f"resume_cosine=1 anchor_epoch={start_epoch - 1} end_epoch={args.epochs} anchor_lrs={resume_lrs}",
                flush=True,
            )
    numerically_finite = True
    for epoch in range(start_epoch, args.epochs + 1):
        current_lr = set_epoch_lr(optimizer, args, epoch)
        train_metrics = run_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            energy_grid,
            args,
            device,
            phase="train",
            epoch=epoch,
        )
        train_nonfinite = bool(train_metrics.get("_nonfinite", 0.0))
        val_metrics = None
        if not train_nonfinite and val_loader is not None:
            val_metrics = run_epoch(
                model,
                val_loader,
                None,
                scaler,
                energy_grid,
                args,
                device,
                phase="val",
                epoch=epoch,
            )
        val_nonfinite = (
            bool(val_metrics.get("_nonfinite", 0.0))
            if val_metrics is not None
            else False
        )
        val_loss = (
            val_metrics["log_mse"]
            if val_metrics is not None
            else train_metrics["log_mse"]
        )
        selection_loss = val_loss
        metric_source = "val" if val_metrics is not None else "train"
        numerically_finite = (
            not train_nonfinite
            and (not val_nonfinite)
            and math.isfinite(float(selection_loss))
        )
        checkpoint_eligible = numerically_finite
        if numerically_finite:
            next_lr, lr_reduced, lr_plateau_best, lr_plateau_bad_epochs = (
                update_plateau_lr(
                    optimizer,
                    args,
                    epoch=epoch,
                    metric=selection_loss,
                    best=lr_plateau_best,
                    bad_epochs=lr_plateau_bad_epochs,
                )
            )
        else:
            next_lr, lr_reduced = (current_lr, False)
        improved = (
            checkpoint_eligible
            and selection_loss < best_val - args.early_stopping_min_delta
        )
        line = f"epoch={epoch} lr={current_lr:.6g}"
        if len(optimizer.param_groups) > 1:
            line += " " + " ".join(
                (
                    f"lr_{group.get('name', index)}={float(group['lr']):.6g}"
                    for index, group in enumerate(optimizer.param_groups)
                )
            )
        line += f" train_log_mse={train_metrics['log_mse']:.6g}"
        if val_metrics is not None:
            line += f" val_log_mse={val_metrics['log_mse']:.6g} val_log_mae={val_metrics['log_mae']:.6g}"
        if metric_source != "val":
            line += f" metric_source={metric_source}"
        if lr_reduced:
            line += f" lr_reduced_to={next_lr:.6g}"
        if not numerically_finite:
            line += " nonfinite=1 stopping"
        print(line, flush=True)
        if numerically_finite:
            extra_state = {
                "training_state": {
                    "stale_epochs": 0
                    if improved or epoch < int(args.early_stopping_start_epoch)
                    else stale_epochs + 1,
                    "lr_plateau_best": lr_plateau_best,
                    "lr_plateau_bad_epochs": lr_plateau_bad_epochs,
                    "scaler": scaler.state_dict(),
                    **capture_rng_state(device),
                }
            }
            save_checkpoint(
                last_path,
                raw_model,
                optimizer,
                args,
                epoch,
                selection_loss,
                energy_grid,
                metric_source=metric_source,
                extra_state=extra_state,
            )
            if (
                args.checkpoint_interval > 0
                and epoch % int(args.checkpoint_interval) == 0
            ):
                save_checkpoint(
                    output_dir / "checkpoints" / f"epoch_{epoch:04d}.pt",
                    raw_model,
                    optimizer,
                    args,
                    epoch,
                    selection_loss,
                    energy_grid,
                    metric_source=metric_source,
                    extra_state=extra_state,
                )
            if improved:
                checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                save_checkpoint(
                    checkpoint_path,
                    raw_model,
                    optimizer,
                    args,
                    epoch,
                    selection_loss,
                    energy_grid,
                    metric_source=metric_source,
                    extra_state=extra_state,
                )
                if checkpoint_path != output_dir / "checkpoints" / "best.pt":
                    save_checkpoint(
                        output_dir / "checkpoints" / "best.pt",
                        raw_model,
                        optimizer,
                        args,
                        epoch,
                        selection_loss,
                        energy_grid,
                        metric_source=metric_source,
                        extra_state=extra_state,
                    )
        if improved:
            best_val = selection_loss
            best_epoch = epoch
            best_metric_source = metric_source
            stale_epochs = 0
        elif epoch >= int(args.early_stopping_start_epoch):
            stale_epochs += 1
        else:
            stale_epochs = 0
        stop = not numerically_finite or (
            epoch >= int(args.early_stopping_start_epoch)
            and stale_epochs >= int(args.early_stopping_patience)
        )
        if args.stop_after_epoch is not None and epoch >= args.stop_after_epoch:
            stop = True
        if stop:
            break
    print(
        f"best_epoch={best_epoch} best_val_log_mse={best_val:.6g} best_metric_source={best_metric_source}"
    )
    if not numerically_finite:
        raise FloatingPointError(
            "Non-finite supervised training/validation; refusing successful completion"
        )
    if checkpoint_path.exists():
        try:
            checkpoint = torch.load(
                checkpoint_path, map_location=device, weights_only=False
            )
        except TypeError:
            checkpoint = torch.load(checkpoint_path, map_location=device)
        if not checkpoint_is_eligible(checkpoint):
            raise RuntimeError(
                f"Refusing ineligible best checkpoint: {checkpoint_path}"
            )
        raw_model.load_state_dict(checkpoint["model"])
    else:
        write_json(
            output_dir / "metrics_summary.json",
            {
                "best_epoch": best_epoch,
                "best_val_log_mse": best_val,
                "best_metric_source": best_metric_source,
            },
        )
        print("no_finite_checkpoint=1", flush=True)
        print(f"saved_run={output_dir}")
        return
    if test_loader is not None:
        test_metrics = run_epoch(
            model,
            test_loader,
            None,
            scaler,
            energy_grid,
            args,
            device,
            phase="test",
            epoch=0,
        )
        write_json(output_dir / "metrics_test.json", test_metrics)
        print("test_metrics=" + json.dumps(test_metrics, sort_keys=True), flush=True)
        if args.save_predictions:
            save_predictions(
                model, test_loader, energy_grid, output_dir / "predictions.pt", device
            )
    write_json(
        output_dir / "metrics_summary.json",
        {
            "best_epoch": best_epoch,
            "best_val_log_mse": best_val,
            "best_metric_source": best_metric_source,
        },
    )
    print(f"saved_run={output_dir}")


def resolve_device(requested: str) -> torch.device:
    device = torch.device(requested)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable. Use --device cpu or install CUDA-enabled PyTorch."
            )
        if device.index is not None:
            torch.cuda.set_device(device)
    return device


def apply_dropout_override(model: torch.nn.Module, value: float | None) -> int:
    if value is None:
        return 0
    if not 0.0 <= value <= 1.0:
        raise ValueError("--dropout-override must be in [0, 1]")
    changed = 0
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = float(value)
            changed += 1
    return changed


def build_optimizer(
    model: torch.nn.Module, args: argparse.Namespace
) -> torch.optim.Optimizer:
    head_lr = getattr(args, "head_lr", None)
    head_warmup_epochs = max(0, int(getattr(args, "head_warmup_epochs", 0)))
    progressive_specs = parse_progressive_unfreeze_specs(
        getattr(args, "progressive_unfreeze_group", []),
        default_min_lr=float(getattr(args, "min_lr", 0.0)),
    )
    if progressive_specs and head_lr is None:
        raise ValueError(
            "Progressive unfreezing requires an explicit head learning rate"
        )
    if head_lr is None and head_warmup_epochs == 0 and (not progressive_specs):
        optimizer = make_adamw(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay, args=args
        )
        optimizer.param_groups[0].update(
            name="encoder", base_lr=float(args.lr), min_lr=float(args.min_lr)
        )
        return optimizer
    head_modules = supervised_head_modules(model, args)
    head_param_ids = {
        id(param)
        for module in head_modules
        if module is not None
        for param in module.parameters()
    }
    head_params = [param for param in model.parameters() if id(param) in head_param_ids]
    named_encoder_params = [
        (name, param)
        for name, param in model.named_parameters()
        if id(param) not in head_param_ids
    ]
    encoder_params = [param for _, param in named_encoder_params]
    if not head_params:
        raise ValueError(
            "--head-lr/--head-warmup-epochs requires spectrum_head parameters"
        )
    if not encoder_params:
        raise ValueError(
            "No encoder parameters remain after splitting supervised head parameters"
        )
    resolved_head_lr = float(args.lr if head_lr is None else head_lr)
    if not progressive_specs:
        groups = [
            {
                "params": encoder_params,
                "lr": float(args.lr),
                "name": "encoder",
                "base_lr": float(args.lr),
                "min_lr": float(args.min_lr),
            },
            {
                "params": head_params,
                "lr": resolved_head_lr,
                "name": "head",
                "base_lr": resolved_head_lr,
                "min_lr": float(args.min_lr),
            },
        ]
        return make_adamw(groups, lr=args.lr, weight_decay=args.weight_decay, args=args)
    groups = [
        {
            "params": head_params,
            "lr": resolved_head_lr,
            "name": "head",
            "base_lr": resolved_head_lr,
            "min_lr": float(args.min_lr),
            "start_epoch": 1,
            "schedule_managed": True,
        }
    ]
    matched_param_ids: set[int] = set()
    for spec in progressive_specs:
        matched = [
            (name, param)
            for name, param in named_encoder_params
            if parameter_matches_prefix(name, spec["prefix"])
        ]
        if not matched:
            raise ValueError(
                f"Progressive prefix {spec['prefix']!r} matched no encoder parameters"
            )
        overlap = [name for name, param in matched if id(param) in matched_param_ids]
        if overlap:
            raise ValueError(
                f"Progressive prefix {spec['prefix']!r} overlaps an earlier group: {overlap[:5]}"
            )
        matched_param_ids.update((id(param) for _, param in matched))
        groups.append(
            {
                "params": [param for _, param in matched],
                "lr": float(spec["lr"]),
                "name": "encoder_" + spec["prefix"].replace(".", "_"),
                "base_lr": float(spec["lr"]),
                "min_lr": float(spec["min_lr"]),
                "start_epoch": int(spec["start_epoch"]),
                "schedule_managed": True,
                "parameter_prefix": spec["prefix"],
            }
        )
    unmatched = [
        (name, param)
        for name, param in named_encoder_params
        if id(param) not in matched_param_ids
    ]
    if bool(getattr(args, "freeze_unmatched_encoder", False)):
        for _, param in unmatched:
            param.requires_grad_(False)
    elif unmatched:
        groups.append(
            {
                "params": [param for _, param in unmatched],
                "lr": float(args.lr),
                "name": "encoder_unmatched",
                "base_lr": float(args.lr),
                "min_lr": float(args.min_lr),
                "start_epoch": head_warmup_epochs + 1,
                "schedule_managed": True,
            }
        )
    return make_adamw(groups, lr=args.lr, weight_decay=args.weight_decay, args=args)


def parse_progressive_unfreeze_specs(
    raw_specs: list[str] | tuple[str, ...], *, default_min_lr: float
) -> list[dict[str, float | int | str]]:
    parsed: list[dict[str, float | int | str]] = []
    seen: set[str] = set()
    for raw in raw_specs:
        parts = str(raw).split(":")
        if len(parts) not in {3, 4}:
            raise ValueError(
                f"Invalid progressive group {raw!r}; expected PREFIX:EPOCH:LR[:MIN_LR]"
            )
        prefix = parts[0].strip().rstrip(".")
        if not prefix or prefix in seen:
            raise ValueError(
                f"Progressive parameter prefixes must be non-empty and unique: {prefix!r}"
            )
        start_epoch = int(parts[1])
        lr = float(parts[2])
        min_lr = float(parts[3]) if len(parts) == 4 else float(default_min_lr)
        if start_epoch <= 0:
            raise ValueError(
                f"Progressive group {prefix!r} must start at a positive epoch"
            )
        if lr <= 0.0 or min_lr < 0.0 or min_lr > lr:
            raise ValueError(
                f"Invalid LR range for progressive group {prefix!r}: {lr}, {min_lr}"
            )
        seen.add(prefix)
        parsed.append(
            {"prefix": prefix, "start_epoch": start_epoch, "lr": lr, "min_lr": min_lr}
        )
    return parsed


def parameter_matches_prefix(name: str, prefix: str) -> bool:
    return name == prefix or name.startswith(prefix + ".")


def supervised_head_modules(
    model: torch.nn.Module, args: argparse.Namespace
) -> list[torch.nn.Module]:
    names = ["spectrum_head"]
    if bool(getattr(args, "bias_film_in_head_group", False)):
        names.append("bias_film")
    if bool(getattr(args, "graph_proj_in_head_group", False)):
        names.append("graph_proj")
    return [
        module for name in names if (module := getattr(model, name, None)) is not None
    ]


def make_adamw(
    params, *, lr: float, weight_decay: float, args: argparse.Namespace
) -> torch.optim.AdamW:
    kwargs: dict[str, Any] = {"lr": float(lr), "weight_decay": float(weight_decay)}
    if bool(getattr(args, "fused_optimizer", False)):
        kwargs["fused"] = True
    try:
        return torch.optim.AdamW(params, **kwargs)
    except (RuntimeError, TypeError) as exc:
        if not kwargs.pop("fused", False):
            raise
        print(f"fused_optimizer_fallback={type(exc).__name__}: {exc}", flush=True)
        return torch.optim.AdamW(params, **kwargs)


def configure_acceleration(args: argparse.Namespace) -> None:
    use_tf32 = bool(getattr(args, "tf32", False))
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high" if use_tf32 else "highest")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = use_tf32
        torch.backends.cudnn.allow_tf32 = use_tf32


def amp_dtype(args: argparse.Namespace) -> torch.dtype:
    return (
        torch.bfloat16
        if str(getattr(args, "amp_dtype", "float16")) == "bfloat16"
        else torch.float16
    )


def make_grad_scaler(
    args: argparse.Namespace, device: torch.device
) -> torch.amp.GradScaler:
    enabled = bool(
        args.amp and device.type == "cuda" and (amp_dtype(args) == torch.float16)
    )
    return torch.amp.GradScaler("cuda", enabled=enabled)


def set_epoch_lr(
    optimizer: torch.optim.Optimizer, args: argparse.Namespace, epoch: int
) -> float:
    if not any(
        (bool(group.get("schedule_managed", False)) for group in optimizer.param_groups)
    ):
        return set_epoch_lr_legacy(optimizer, args, epoch)
    for group in optimizer.param_groups:
        if bool(group.get("schedule_managed", False)):
            active = epoch >= int(group.get("start_epoch", 1))
            for param in group["params"]:
                param.requires_grad_(active)
    head_warmup_epochs = max(0, int(getattr(args, "head_warmup_epochs", 0)))
    global_warmup = max(0, int(getattr(args, "warmup_epochs", 0)))
    encoder_warmup = max(0, int(getattr(args, "encoder_unfreeze_warmup_epochs", 0)))
    for group in optimizer.param_groups:
        start_epoch = int(group.get("start_epoch", 1))
        if epoch < start_epoch:
            group["lr"] = 0.0
            continue
        base_lr = float(group.get("base_lr", args.lr))
        min_lr = float(group.get("min_lr", args.min_lr))
        is_head = group.get("name") == "head"
        warmup_epochs = (
            0
            if is_head and head_warmup_epochs > 0
            else global_warmup
            if is_head
            else max(global_warmup, encoder_warmup)
        )
        anchor_epoch = int(group.get("resume_cosine_epoch", -1))
        anchor_after_warmup = anchor_epoch >= start_epoch + warmup_epochs
        if is_head and head_warmup_epochs > 0:
            anchor_after_warmup = (
                anchor_after_warmup and anchor_epoch > head_warmup_epochs
            )
        if (
            args.lr_scheduler == "cosine"
            and bool(getattr(args, "resume_cosine_from_checkpoint", False))
            and anchor_after_warmup
        ):
            anchor_lr = float(group.get("resume_cosine_lr", group["lr"]))
            progress = min(
                1.0,
                max(
                    0.0,
                    (epoch - anchor_epoch) / max(1, int(args.epochs) - anchor_epoch),
                ),
            )
            group["lr"] = min_lr + 0.5 * (anchor_lr - min_lr) * (
                1.0 + math.cos(math.pi * progress)
            )
            continue
        active_epoch = epoch - start_epoch + 1
        if warmup_epochs > 0 and active_epoch <= warmup_epochs:
            group["lr"] = base_lr * active_epoch / warmup_epochs
            continue
        if args.lr_scheduler == "plateau":
            if active_epoch == warmup_epochs + 1 or float(group["lr"]) <= 0.0:
                group["lr"] = base_lr
            continue
        decay_start = start_epoch + warmup_epochs
        if is_head and head_warmup_epochs > 0:
            decay_start = max(decay_start, head_warmup_epochs + 1)
        lr = base_lr
        if args.lr_scheduler == "cosine":
            progress = min(
                1.0,
                max(
                    0.0, (epoch - decay_start) / max(1, int(args.epochs) - decay_start)
                ),
            )
            lr = min_lr + 0.5 * (base_lr - min_lr) * (
                1.0 + math.cos(math.pi * progress)
            )
        group["lr"] = lr
    return float(optimizer.param_groups[0]["lr"])


def set_epoch_lr_legacy(
    optimizer: torch.optim.Optimizer, args: argparse.Namespace, epoch: int
) -> float:
    head_warmup = max(0, int(getattr(args, "head_warmup_epochs", 0)))
    if head_warmup:
        for group in optimizer.param_groups:
            if group.get("name") == "encoder":
                for parameter in group["params"]:
                    parameter.requires_grad_(epoch > head_warmup)
    if args.lr_scheduler == "cosine" and bool(
        getattr(args, "resume_cosine_from_checkpoint", False)
    ):
        for group in optimizer.param_groups:
            anchor_epoch = int(group.get("resume_cosine_epoch", epoch - 1))
            anchor_lr = float(group.get("resume_cosine_lr", group["lr"]))
            min_lr = float(group.get("min_lr", args.min_lr))
            decay_epochs = max(1, int(args.epochs) - anchor_epoch)
            progress = min(1.0, max(0.0, (epoch - anchor_epoch) / decay_epochs))
            group["lr"] = min_lr + 0.5 * (anchor_lr - min_lr) * (
                1.0 + math.cos(math.pi * progress)
            )
        return float(optimizer.param_groups[0]["lr"])
    head_warmup_epochs = max(0, int(getattr(args, "head_warmup_epochs", 0)))
    warmup_epochs = max(0, int(args.warmup_epochs))
    encoder_unfreeze_warmup = max(
        0, int(getattr(args, "encoder_unfreeze_warmup_epochs", 0))
    )
    if head_warmup_epochs > 0 and epoch <= head_warmup_epochs:
        for group in optimizer.param_groups:
            group["lr"] = (
                float(group.get("base_lr", args.lr))
                if group.get("name") == "head"
                else 0.0
            )
        return float(optimizer.param_groups[0]["lr"])
    phase_epoch = epoch - head_warmup_epochs
    joint_warmup_epochs = (
        max(warmup_epochs, encoder_unfreeze_warmup)
        if head_warmup_epochs > 0
        else warmup_epochs
    )
    if joint_warmup_epochs > 0 and phase_epoch <= joint_warmup_epochs:
        scale = phase_epoch / joint_warmup_epochs
        for group in optimizer.param_groups:
            base_lr = float(group.get("base_lr", args.lr))
            if head_warmup_epochs > 0 and group.get("name") == "head":
                group["lr"] = base_lr
            else:
                group["lr"] = base_lr * scale
        return float(optimizer.param_groups[0]["lr"])
    if args.lr_scheduler == "plateau":
        if head_warmup_epochs > 0 and phase_epoch == joint_warmup_epochs + 1:
            for group in optimizer.param_groups:
                group["lr"] = float(group.get("base_lr", args.lr))
        return float(optimizer.param_groups[0]["lr"])
    for group in optimizer.param_groups:
        base_lr = float(group.get("base_lr", args.lr))
        min_lr = float(group.get("min_lr", args.min_lr))
        lr = base_lr
        if args.lr_scheduler == "cosine":
            decay_epochs = max(
                1, int(args.epochs) - head_warmup_epochs - joint_warmup_epochs
            )
            progress = min(
                1.0, max(0.0, (phase_epoch - joint_warmup_epochs - 1) / decay_epochs)
            )
            lr = min_lr + 0.5 * (base_lr - min_lr) * (
                1.0 + math.cos(math.pi * progress)
            )
        group["lr"] = lr
    return float(optimizer.param_groups[0]["lr"])


def update_plateau_lr(
    optimizer: torch.optim.Optimizer,
    args: argparse.Namespace,
    *,
    epoch: int,
    metric: float,
    best: float,
    bad_epochs: int,
) -> tuple[float, bool, float, int]:
    current_lr = float(optimizer.param_groups[0]["lr"])
    if not any(
        (bool(group.get("schedule_managed", False)) for group in optimizer.param_groups)
    ):
        head_warmup_epochs = max(0, int(getattr(args, "head_warmup_epochs", 0)))
        warmup_epochs = max(0, int(args.warmup_epochs))
        encoder_unfreeze_warmup = max(
            0, int(getattr(args, "encoder_unfreeze_warmup_epochs", 0))
        )
        joint_warmup_epochs = (
            max(warmup_epochs, encoder_unfreeze_warmup)
            if head_warmup_epochs > 0
            else warmup_epochs
        )
        if (
            args.lr_scheduler != "plateau"
            or epoch <= head_warmup_epochs + joint_warmup_epochs
        ):
            return (current_lr, False, best, bad_epochs)
    active_groups = [
        group
        for group in optimizer.param_groups
        if epoch >= int(group.get("start_epoch", 1))
    ]
    head_warmup_epochs = max(0, int(getattr(args, "head_warmup_epochs", 0)))
    global_warmup = max(0, int(getattr(args, "warmup_epochs", 0)))
    encoder_warmup = max(0, int(getattr(args, "encoder_unfreeze_warmup_epochs", 0)))
    schedule_ready_epoch = head_warmup_epochs
    for group in optimizer.param_groups:
        is_head = group.get("name") == "head"
        warmup = (
            0
            if is_head and head_warmup_epochs > 0
            else global_warmup
            if is_head
            else max(global_warmup, encoder_warmup)
        )
        schedule_ready_epoch = max(
            schedule_ready_epoch, int(group.get("start_epoch", 1)) + warmup - 1
        )
    if (
        args.lr_scheduler != "plateau"
        or not active_groups
        or epoch <= schedule_ready_epoch
    ):
        return (current_lr, False, best, bad_epochs)
    threshold = float(args.lr_plateau_threshold)
    if metric < best - threshold:
        return (current_lr, False, float(metric), 0)
    bad_epochs += 1
    if bad_epochs < max(1, int(args.lr_plateau_patience)):
        return (current_lr, False, best, bad_epochs)
    next_lrs = {
        id(group): max(
            float(group.get("min_lr", args.min_lr)),
            float(group["lr"]) * float(args.lr_plateau_factor),
        )
        for group in active_groups
    }
    if all(
        (next_lrs[id(group)] >= float(group["lr"]) - 1e-12 for group in active_groups)
    ):
        return (current_lr, False, best, 0)
    for group in active_groups:
        group["lr"] = next_lrs[id(group)]
    return (float(optimizer.param_groups[0]["lr"]), True, best, 0)


def build_dataset(args: argparse.Namespace):
    if args.data_format == "precomputed" or (
        args.data_format == "auto" and (args.data_root / "manifest.jsonl").exists()
    ):
        if args.max_archives is not None:
            raise ValueError("--max-archives is only supported for raw npz data")
        dataset = PrecomputedDeviceGraphDataset(
            args.data_root, cache_size=max(1, int(getattr(args, "graph_cache_size", 2)))
        )
        if bool(getattr(args, "preload_graphs", False)):
            dataset.preload()
        return dataset
    builder = DeviceGraphBuilder(DeviceGraphBuilderConfig())
    return NpzTransmissionDataset(
        args.data_root, builder=builder, max_archives=args.max_archives
    )


def load_or_create_split(
    dataset, args: argparse.Namespace, output_dir: Path | None, device: torch.device
) -> dict[str, list[int]]:
    if args.split_file is not None:
        split = json.loads(args.split_file.read_text(encoding="utf-8"))
        split = {key: [int(i) for i in value] for key, value in split.items()}
        return restrict_train_split(split, args.train_indices_file)
    split = make_group_split(dataset, args.seed, args.val_fraction, args.test_fraction)
    split_path = output_dir / "split.json" if output_dir is not None else None
    if split_path is not None:
        split_path.parent.mkdir(parents=True, exist_ok=True)
        write_json(split_path, split)
    return restrict_train_split(split, args.train_indices_file)


def restrict_train_split(
    split: dict[str, list[int]], train_indices_file: Path | None
) -> dict[str, list[int]]:
    if train_indices_file is None:
        return split
    payload = json.loads(train_indices_file.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        raw_indices = (
            payload.get("indices") or payload.get("train") or payload.get("anchors")
        )
    else:
        raw_indices = payload
    if not isinstance(raw_indices, list):
        raise ValueError(f"{train_indices_file} must contain a list of dataset indices")
    allowed = {int(value) for value in raw_indices}
    restricted = dict(split)
    restricted["train"] = [idx for idx in split["train"] if idx in allowed]
    if not restricted["train"]:
        raise ValueError(
            f"No train split samples remain after applying {train_indices_file}"
        )
    return restricted


def make_group_split(
    dataset, seed: int, val_fraction: float, test_fraction: float
) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = defaultdict(list)
    for idx in range(len(dataset)):
        groups[group_key_for_index(dataset, idx)].append(idx)
    keys = list(groups)
    random.Random(seed).shuffle(keys)
    total = len(dataset)
    target_test = int(round(total * test_fraction))
    target_val = int(round(total * val_fraction))
    split = {"train": [], "val": [], "test": []}
    for key in keys:
        destination = "train"
        if len(split["test"]) < target_test:
            destination = "test"
        elif len(split["val"]) < target_val:
            destination = "val"
        split[destination].extend(groups[key])
    if not split["train"]:
        raise ValueError("Empty train split; reduce val/test fractions")
    for values in split.values():
        values.sort()
    return split


def group_key_for_index(dataset, idx: int) -> str:
    if hasattr(dataset, "metadata_at"):
        meta = dataset.metadata_at(idx)
        return str(
            meta.get("archive_path")
            or meta.get("npz_path")
            or meta.get("source")
            or idx
        )
    if hasattr(dataset, "index"):
        item = dataset.index[idx]
        if isinstance(item, tuple) and item:
            return str(item[0])
    graph = dataset[idx]
    return str(graph.metadata.get("archive_path") or idx)


def resolve_energy_window(
    dataset, args: argparse.Namespace, device: torch.device
) -> tuple[float, float]:
    if args.energy_min is not None or args.energy_max is not None:
        if args.energy_min is None or args.energy_max is None:
            raise ValueError("--energy-min and --energy-max must be set together")
        return (float(args.energy_min), float(args.energy_max))
    energy_min, energy_max = common_energy_window(dataset)
    return (float(energy_min), float(energy_max))


def make_loader(
    dataset, args: argparse.Namespace, device: torch.device, *, shuffle: bool
) -> DataLoader:
    kwargs: dict[str, Any] = {}
    if args.prefetch_factor is not None and args.num_workers > 0:
        kwargs["prefetch_factor"] = args.prefetch_factor
    elif args.num_workers > 0:
        kwargs["prefetch_factor"] = 2
    if args.num_workers > 0:
        kwargs["persistent_workers"] = True
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate_device_graphs,
        **kwargs,
    )


def run_epoch(
    model: torch.nn.Module,
    loader: DataLoader | None,
    optimizer: torch.optim.Optimizer | None,
    scaler: torch.amp.GradScaler,
    energy_grid: torch.Tensor,
    args: argparse.Namespace,
    device: torch.device,
    *,
    phase: str,
    epoch: int,
) -> dict[str, float]:
    if loader is None:
        return {}
    training = optimizer is not None
    model.train(training)
    if training:
        keep_frozen_modules_eval(model, args, epoch)
    state = MetricState(
        device=device,
        full=args.full_metrics and not training,
    )
    if training:
        optimizer.zero_grad(set_to_none=True)
    start_time = time.perf_counter()
    last_log_time = start_time
    steps_completed = 0
    for step, batch in enumerate(loader):
        if (
            training
            and args.max_steps_per_epoch is not None
            and (step >= args.max_steps_per_epoch)
        ):
            break
        batch = move_batch(batch, device)
        target_linear = resample_transmission_batch(
            batch.energy_eV,
            batch.target_transmission,
            energy_grid,
            energy_mask=batch.energy_mask,
            target_mask=batch.target_mask,
        )
        target_log = torch.log10(target_linear.clamp_min(1e-12))
        energy_input = energy_grid.unsqueeze(0).expand(batch.num_graphs, -1)
        with torch.set_grad_enabled(training):
            with torch.amp.autocast(
                "cuda",
                enabled=args.amp and device.type == "cuda",
                dtype=amp_dtype(args),
            ):
                pred_log = model(batch, energy_input)
                loss = F_mse(pred_log, target_log)
        finite_step = (
            torch.isfinite(loss)
            & torch.isfinite(pred_log).all()
            & torch.isfinite(target_log).all()
        )
        nonfinite_step = torch.tensor(
            [0 if bool(finite_step.detach().item()) else 1],
            dtype=torch.int64,
            device=device,
        )
        if int(nonfinite_step.item()) > 0:
            if training:
                optimizer.zero_grad(set_to_none=True)
            print(
                f"epoch={epoch} phase={phase} step={step + 1}/{len(loader)} nonfinite=1 loss={float(loss.detach().item()):.6g}",
                flush=True,
            )
            return nonfinite_metrics()
        if training:
            scaled_loss = loss / max(1, args.grad_accum_steps)
            scaler.scale(scaled_loss).backward()
            if (step + 1) % args.grad_accum_steps == 0:
                scaler.unscale_(optimizer)
                mask_encoder_gradients_for_head_warmup(model, args, epoch, optimizer)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), args.max_grad_norm, error_if_nonfinite=True
                )
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
        state.update(pred_log.detach(), target_log.detach(), energy_grid)
        if training and args.log_interval > 0 and ((step + 1) % args.log_interval == 0):
            now = time.perf_counter()
            batch_time = (now - last_log_time) / args.log_interval
            elapsed = now - start_time
            print(
                f"epoch={epoch} phase={phase} step={step + 1}/{len(loader)} loss={float(loss.detach().item()):.6g} batch_s={batch_time:.3f} elapsed_s={elapsed:.1f}",
                flush=True,
            )
            last_log_time = now
        steps_completed = step + 1
    if (
        training
        and steps_completed > 0
        and (steps_completed % max(1, args.grad_accum_steps) != 0)
    ):
        scaler.unscale_(optimizer)
        mask_encoder_gradients_for_head_warmup(model, args, epoch, optimizer)
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), args.max_grad_norm, error_if_nonfinite=True
        )
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
    output = state.compute(device)
    return output


def keep_frozen_modules_eval(
    model: torch.nn.Module, args: argparse.Namespace, epoch: int
) -> None:
    """Freeze buffers/dropout as well as weights, including legacy head warmup."""
    raw = model
    if epoch <= max(0, int(getattr(args, "head_warmup_epochs", 0))):
        raw.eval()
        for module in supervised_head_modules(raw, args):
            module.train()
        return

    def visit(module: torch.nn.Module) -> None:
        parameters = list(module.parameters())
        if parameters and (not any((p.requires_grad for p in parameters))):
            module.eval()
            return
        for child in module.children():
            visit(child)

    visit(raw)


def mask_encoder_gradients_for_head_warmup(
    model: torch.nn.Module,
    args: argparse.Namespace,
    epoch: int,
    optimizer: torch.optim.Optimizer | None = None,
) -> None:
    if optimizer is not None:
        for group in optimizer.param_groups:
            if epoch < int(group.get("start_epoch", 1)):
                for param in group["params"]:
                    param.grad = None
    if epoch > max(0, int(getattr(args, "head_warmup_epochs", 0))):
        return
    raw_model = model
    head_modules = supervised_head_modules(raw_model, args)
    head_param_ids = {
        id(param)
        for module in head_modules
        if module is not None
        for param in module.parameters()
    }
    for param in raw_model.parameters():
        if id(param) not in head_param_ids:
            param.grad = None


def F_mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.mean((pred - target) ** 2)


def nonfinite_metrics() -> dict[str, float]:
    return {
        "log_mse": math.inf,
        "log_rmse": math.inf,
        "log_mae": math.inf,
        "log_r2": -math.inf,
        "linear_mse": math.inf,
        "linear_rmse": math.inf,
        "linear_mae": math.inf,
        "near_fermi_log_rmse": math.inf,
        "spectral_integral_mae": math.inf,
        "spectral_trend_corr": math.nan,
        "high_transmission_linear_mae": math.inf,
        "_nonfinite": 1.0,
    }


class MetricState:
    keys = (
        "count",
        "log_sse",
        "log_sae",
        "log_sum_y",
        "log_sum_y2",
        "linear_sse",
        "linear_sae",
        "near_count",
        "near_log_sse",
        "integral_abs",
        "integral_count",
        "corr_sum",
        "corr_count",
        "high_count",
        "high_linear_sae",
    )

    def __init__(self, device: torch.device, *, full: bool = True) -> None:
        self.full = full
        self.values = {
            key: torch.zeros((), dtype=torch.float64, device=device)
            for key in self.keys
        }

    def update(
        self,
        pred_log: torch.Tensor,
        target_log: torch.Tensor,
        energy_grid: torch.Tensor,
    ) -> None:
        pred = pred_log.double()
        target = target_log.double()
        err = pred - target
        self.values["count"] += err.numel()
        self.values["log_sse"] += torch.sum(err**2)
        self.values["log_sae"] += torch.sum(torch.abs(err))
        self.values["log_sum_y"] += torch.sum(target)
        self.values["log_sum_y2"] += torch.sum(target**2)
        if not self.full:
            return
        pred_linear = torch.pow(10.0, pred).clamp_min(0.0)
        target_linear = torch.pow(10.0, target).clamp_min(0.0)
        linear_err = pred_linear - target_linear
        self.values["linear_sse"] += torch.sum(linear_err**2)
        self.values["linear_sae"] += torch.sum(torch.abs(linear_err))
        near = torch.abs(energy_grid.double()) <= 0.1
        if near.any():
            near_err = err[:, near, :]
            self.values["near_count"] += near_err.numel()
            self.values["near_log_sse"] += torch.sum(near_err**2)
        integral_pred = torch.trapz(
            pred_linear.squeeze(-1), energy_grid.double(), dim=1
        )
        integral_target = torch.trapz(
            target_linear.squeeze(-1), energy_grid.double(), dim=1
        )
        self.values["integral_abs"] += torch.sum(
            torch.abs(integral_pred - integral_target)
        )
        self.values["integral_count"] += pred.shape[0]
        flat_pred = pred.squeeze(-1)
        flat_target = target.squeeze(-1)
        for row in range(flat_pred.shape[0]):
            centered_pred = flat_pred[row] - flat_pred[row].mean()
            centered_target = flat_target[row] - flat_target[row].mean()
            denom = torch.linalg.norm(centered_pred) * torch.linalg.norm(
                centered_target
            )
            if float(denom.item()) > 1e-12:
                self.values["corr_sum"] += (
                    torch.sum(centered_pred * centered_target) / denom
                )
                self.values["corr_count"] += 1.0
        threshold = torch.quantile(target_linear.reshape(-1), 0.9)
        high = target_linear >= threshold
        if high.any():
            self.values["high_count"] += high.sum()
            self.values["high_linear_sae"] += torch.sum(torch.abs(linear_err[high]))

    def compute(self, device: torch.device) -> dict[str, float]:
        stacked = torch.stack([self.values[key] for key in self.keys])
        values = {
            key: float(value.item())
            for key, value in zip(self.keys, stacked, strict=True)
        }
        count = max(values["count"], 1.0)
        mean_y = values["log_sum_y"] / count
        sst = max(values["log_sum_y2"] - count * mean_y * mean_y, 1e-12)
        return {
            "log_mse": values["log_sse"] / count,
            "log_rmse": (values["log_sse"] / count) ** 0.5,
            "log_mae": values["log_sae"] / count,
            "log_r2": 1.0 - values["log_sse"] / sst,
            "linear_mse": values["linear_sse"] / count,
            "linear_rmse": (values["linear_sse"] / count) ** 0.5,
            "linear_mae": values["linear_sae"] / count,
            "near_fermi_log_rmse": (
                values["near_log_sse"] / max(values["near_count"], 1.0)
            )
            ** 0.5,
            "spectral_integral_mae": values["integral_abs"]
            / max(values["integral_count"], 1.0),
            "spectral_trend_corr": values["corr_sum"] / max(values["corr_count"], 1.0),
            "high_transmission_linear_mae": values["high_linear_sae"]
            / max(values["high_count"], 1.0),
        }


def save_predictions(
    model: torch.nn.Module,
    loader: DataLoader,
    energy_grid: torch.Tensor,
    path: Path,
    device: torch.device,
) -> None:
    model.eval()
    records = []
    with torch.no_grad():
        for batch in loader:
            batch = move_batch(batch, device)
            target_linear = resample_transmission_batch(
                batch.energy_eV,
                batch.target_transmission,
                energy_grid,
                energy_mask=batch.energy_mask,
                target_mask=batch.target_mask,
            )
            energy_input = energy_grid.unsqueeze(0).expand(batch.num_graphs, -1)
            pred_log = model(batch, energy_input).detach().cpu()
            target_log = torch.log10(target_linear.clamp_min(1e-12)).detach().cpu()
            for idx, metadata in enumerate(batch.metadata):
                records.append(
                    {
                        "metadata": public_prediction_metadata(metadata),
                        "pred_log": pred_log[idx],
                        "target_log": target_log[idx],
                    }
                )
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"energy_eV": energy_grid.detach().cpu(), "records": records}, path)


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    args: argparse.Namespace,
    epoch: int,
    val_loss: float,
    energy_grid: torch.Tensor,
    metric_source: str = "val",
    extra_state: dict[str, Any] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    config = getattr(model, "config", None)
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "val_log_mse": val_loss,
        "selection_log_mse": val_loss,
        "metric_source": metric_source,
        "encoder": args.encoder,
        "model_size": args.model_size,
        "config": asdict(config) if is_dataclass(config) else config,
        "energy_eV": energy_grid.detach().cpu(),
    }
    if extra_state:
        payload.update(extra_state)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def move_batch(batch, device: torch.device):
    for store_name in ("x", "pos", "batch", "edge_index", "edge_vec"):
        store = getattr(batch, store_name)
        for key, value in store.items():
            store[key] = value.to(device, non_blocking=True)
    batch.atomic_numbers = batch.atomic_numbers.to(device, non_blocking=True)
    batch.atom_graph_index = batch.atom_graph_index.to(device, non_blocking=True)
    batch.lattice = batch.lattice.to(device, non_blocking=True)
    if batch.energy_eV is not None:
        batch.energy_eV = batch.energy_eV.to(device, non_blocking=True)
    if batch.energy_mask is not None:
        batch.energy_mask = batch.energy_mask.to(device, non_blocking=True)
    if batch.target_transmission is not None:
        batch.target_transmission = batch.target_transmission.to(
            device, non_blocking=True
        )
    if batch.target_mask is not None:
        batch.target_mask = batch.target_mask.to(device, non_blocking=True)
    return batch


def capture_rng_state(device: torch.device) -> dict[str, Any]:
    return {
        "python_rng": random.getstate(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def restore_rng_state(state: dict[str, Any], device: torch.device) -> None:
    if "python_rng" in state:
        random.setstate(state["python_rng"])
    if "torch_rng" in state:
        torch.set_rng_state(state["torch_rng"].cpu())
    saved_cuda = state.get("cuda_rng")
    if isinstance(saved_cuda, (list, tuple)):
        # Older single-device checkpoints saved CUDA state in a one-element list.
        saved_cuda = saved_cuda[0] if saved_cuda else None
    if device.type == "cuda" and saved_cuda is not None:
        torch.cuda.set_rng_state(saved_cuda.cpu(), device)


def checkpoint_is_eligible(checkpoint: dict[str, Any]) -> bool:
    return (
        math.isfinite(
            float(
                checkpoint.get(
                    "selection_log_mse", checkpoint.get("val_log_mse", math.inf)
                )
            )
        )
        and ("fallback" not in str(checkpoint.get("metric_source", "val")))
        and ("rejected" not in str(checkpoint.get("metric_source", "val")))
    )


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def load_checkpoint(checkpoint_path: Path, device: torch.device) -> dict[str, Any]:
    try:
        checkpoint = torch.load(
            checkpoint_path, map_location=device, weights_only=False
        )
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)
    if not isinstance(checkpoint, dict):
        raise TypeError(
            f"Expected checkpoint dict at {checkpoint_path}, got {type(checkpoint)!r}"
        )
    return checkpoint


def infer_resume_best_checkpoint(resume_checkpoint: Path | None) -> Path | None:
    if resume_checkpoint is None:
        return None
    if resume_checkpoint.name == "last.pt":
        candidate = resume_checkpoint.with_name("best.pt")
        if candidate.exists():
            return candidate
        return None
    return resume_checkpoint


def filter_state_dict_prefixes(
    state: dict[str, torch.Tensor], exclude_prefixes: list[str] | tuple[str, ...]
) -> tuple[dict[str, torch.Tensor], list[str]]:
    prefixes = tuple(
        (prefix.rstrip(".") for prefix in exclude_prefixes if prefix.rstrip("."))
    )
    if not prefixes:
        return (state, [])
    excluded = [
        key
        for key in state
        if any((key == prefix or key.startswith(prefix + ".") for prefix in prefixes))
    ]
    excluded_set = set(excluded)
    return (
        {key: value for key, value in state.items() if key not in excluded_set},
        excluded,
    )


def load_model_state(
    model: torch.nn.Module,
    checkpoint_path: Path,
    device: torch.device,
    *,
    exclude_prefixes: list[str] | tuple[str, ...] = (),
    strict: bool = False,
) -> None:
    checkpoint = load_checkpoint(checkpoint_path, device)
    state = checkpoint.get("model", checkpoint)
    source_state = state
    state, excluded = filter_state_dict_prefixes(source_state, exclude_prefixes)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if strict:
        validate_filtered_state_load(
            model_state=model.state_dict(),
            checkpoint_state=source_state,
            exclude_prefixes=exclude_prefixes,
            missing_keys=missing,
            unexpected_keys=unexpected,
        )
    print(
        f"init_checkpoint={checkpoint_path} excluded_keys={len(excluded)} missing_keys={len(missing)} unexpected_keys={len(unexpected)} strict={strict}",
        flush=True,
    )
    if excluded:
        print(f"init_exclude_prefixes={','.join(exclude_prefixes)}", flush=True)


def validate_filtered_state_load(
    *,
    model_state: dict[str, torch.Tensor],
    checkpoint_state: dict[str, torch.Tensor],
    exclude_prefixes: list[str] | tuple[str, ...],
    missing_keys: list[str],
    unexpected_keys: list[str],
) -> None:
    prefixes = tuple(
        (prefix.rstrip(".") for prefix in exclude_prefixes if prefix.rstrip("."))
    )

    def is_excluded(key: str) -> bool:
        return any(
            (key == prefix or key.startswith(prefix + ".") for prefix in prefixes)
        )

    expected_excluded = {key for key in model_state if is_excluded(key)}
    source_excluded = {key for key in checkpoint_state if is_excluded(key)}
    actual_missing = set(missing_keys)
    actual_unexpected = set(unexpected_keys)
    errors: list[str] = []
    unmatched_prefixes = [
        prefix
        for prefix in prefixes
        if not any(
            (key == prefix or key.startswith(prefix + ".") for key in model_state)
        )
    ]
    if unmatched_prefixes:
        errors.append(f"exclude prefixes matched no target keys={unmatched_prefixes}")
    if source_excluded != expected_excluded:
        errors.append(
            f"excluded source keys differ from target: missing={sorted(expected_excluded - source_excluded)[:8]} extra={sorted(source_excluded - expected_excluded)[:8]}"
        )
    if actual_missing != expected_excluded:
        errors.append(
            f"loaded model missing keys differ from exclusions: unexpected_missing={sorted(actual_missing - expected_excluded)[:8]} not_missing={sorted(expected_excluded - actual_missing)[:8]}"
        )
    if actual_unexpected:
        errors.append(f"unexpected checkpoint keys={sorted(actual_unexpected)[:8]}")
    if errors:
        raise RuntimeError("Strict initialization load failed: " + "; ".join(errors))


if __name__ == "__main__":
    main()
