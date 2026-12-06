from __future__ import annotations
import argparse
import math
from pathlib import Path
import random
import sys
import time
from typing import Any
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from device_encoder.data import PrecomputedDeviceGraphDataset, collate_device_graphs
from device_encoder.models import build_encoder
from scripts.build_operator_prior import (
    make_category_arrays,
    operator_distance_matrix,
    standardize_block,
)
from scripts.pretrain_resume import (
    add_pretrain_resume_args,
    restore_pretrain_run,
    pretrain_checkpoint_state,
)
from scripts.train_npz import (
    add_acceleration_args,
    amp_dtype,
    apply_dropout_override,
    configure_acceleration,
    resolve_device,
    load_checkpoint,
    load_model_state,
    make_adamw,
    make_grad_scaler,
    move_batch,
    save_checkpoint,
    set_epoch_lr,
    set_seed,
    update_plateau_lr,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 1 encoder training with an operator-prior soft graph."
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--prior-graph", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--encoder", choices=("alignn",), default="alignn")
    parser.add_argument(
        "--model-size", choices=["lite", "base", "large"], default="base"
    )
    parser.add_argument("--init-checkpoint", type=Path, default=None)
    parser.add_argument("--split", choices=["train", "val"], default="train")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--anchor-batch-size", type=int, default=2)
    parser.add_argument("--prior-topk", type=int, default=10)
    parser.add_argument("--background-samples", type=int, default=16)
    parser.add_argument("--background-margin", type=float, default=3.0)
    parser.add_argument("--tau-p", type=float, default=1.0)
    parser.add_argument("--tau-z", type=float, default=0.15)
    parser.add_argument("--neighbor-weight", type=float, default=0.2)
    parser.add_argument("--variance-weight", type=float, default=1.0)
    parser.add_argument("--covariance-weight", type=float, default=0.02)
    parser.add_argument("--lr", type=float, default=0.0002)
    parser.add_argument(
        "--lr-scheduler", choices=["none", "cosine", "plateau"], default="plateau"
    )
    parser.add_argument("--warmup-epochs", type=int, default=0)
    parser.add_argument("--min-lr", type=float, default=1e-06)
    parser.add_argument("--lr-plateau-factor", type=float, default=0.5)
    parser.add_argument("--lr-plateau-patience", type=int, default=8)
    parser.add_argument("--lr-plateau-threshold", type=float, default=0.0001)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--graph-cache-size", type=int, default=16)
    parser.add_argument(
        "--preload-graphs", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument("--max-steps-per-epoch", type=int, default=None)
    parser.add_argument("--max-val-steps", type=int, default=None)
    parser.add_argument("--early-stopping-patience", type=int, default=30)
    parser.add_argument("--early-stopping-min-delta", type=float, default=0.0)
    parser.add_argument("--dropout-override", type=float, default=None)
    parser.add_argument(
        "--projection-dim",
        type=int,
        default=0,
        help="Contrastive projection size; 0 uses the behavior embedding directly.",
    )
    parser.add_argument("--projection-hidden-dim", type=int, default=256)
    parser.add_argument(
        "--projection-lr",
        type=float,
        default=None,
        help="Optional projection-head LR; --lr remains the encoder LR.",
    )
    parser.add_argument(
        "--freeze-bias-film",
        action="store_true",
        help="Keep CGCNN BiasFiLM unchanged during contrastive pretraining.",
    )
    parser.add_argument("--amp", action="store_true")
    add_acceleration_args(parser)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    add_pretrain_resume_args(parser)
    return parser.parse_args()


class BehaviorWrapper(nn.Module):
    def __init__(
        self, base: nn.Module, projection_dim: int = 0, projection_hidden_dim: int = 256
    ) -> None:
        super().__init__()
        self.base = base
        self.projection_dim = max(0, int(projection_dim))
        self.projection_hidden_dim = int(projection_hidden_dim)
        if self.projection_dim > 0:
            behavior_dim = infer_behavior_dim(base)
            if self.projection_hidden_dim <= 0:
                raise ValueError(
                    "projection_hidden_dim must be positive when projection_dim is enabled"
                )
            self.projection_head: nn.Module | None = nn.Sequential(
                nn.Linear(behavior_dim, self.projection_hidden_dim),
                nn.SiLU(),
                nn.Linear(self.projection_hidden_dim, self.projection_dim),
                nn.LayerNorm(self.projection_dim),
            )
        else:
            self.projection_head = None

    def forward(self, batch) -> torch.Tensor:
        behavior = self.base.encode_behavior(batch)
        return (
            self.projection_head(behavior)
            if self.projection_head is not None
            else behavior
        )


def infer_behavior_dim(model: nn.Module) -> int:
    config = getattr(model, "config", None)
    readout = getattr(config, "readout", None)
    if readout is not None and hasattr(readout, "token_dim"):
        return int(readout.token_dim)
    if config is not None and hasattr(config, "hidden_dim"):
        return int(config.hidden_dim)
    raise ValueError(
        f"Cannot infer behavior embedding size from {type(model).__name__}"
    )


class IndexDataset(Dataset[int]):
    def __init__(self, indices: list[int]) -> None:
        self.indices = [int(i) for i in indices]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> int:
        return self.indices[idx]


def main() -> None:
    args = parse_args()
    configure_acceleration(args)
    device = resolve_device(args.device)
    set_seed(args.seed)
    output_dir = args.output_dir / args.encoder / f"seed_{args.seed}"
    output_dir.mkdir(parents=True, exist_ok=True)
    prior = load_prior(args.prior_graph, device)
    split_indices = [int(i) for i in prior["split"].get(args.split, [])]
    val_indices = [int(i) for i in prior["split"].get("val", [])]
    if not split_indices:
        raise RuntimeError(
            f"No indices found for split={args.split} in {args.prior_graph}"
        )
    dataset = PrecomputedDeviceGraphDataset(
        args.data_root, cache_size=args.graph_cache_size
    )
    if args.preload_graphs:
        dataset.preload()
    set_seed(args.seed)
    model_base = build_encoder(args.encoder, model_size=args.model_size).to(device)
    apply_dropout_override(model_base, args.dropout_override)
    freeze_spectrum_head(model_base)
    if args.freeze_bias_film:
        freeze_named_module(model_base, "bias_film")
    initial_checkpoint = args.resume_checkpoint or args.init_checkpoint
    if initial_checkpoint is not None:
        load_model_state(model_base, initial_checkpoint, device, strict=True)
    behavior_model: nn.Module = BehaviorWrapper(
        model_base,
        projection_dim=args.projection_dim,
        projection_hidden_dim=args.projection_hidden_dim,
    ).to(device)
    raw_behavior = behavior_model
    if args.resume_checkpoint is not None:
        load_projection_state(behavior_model, args.resume_checkpoint, device)
    raw_base = model_base
    optimizer = build_contrastive_optimizer(raw_behavior, args)
    scaler = make_grad_scaler(args, device)
    train_loader = make_index_loader(split_indices, args, device, shuffle=True)
    val_loader = (
        make_index_loader(val_indices, args, device, shuffle=False)
        if val_indices
        else None
    )
    write_json(
        output_dir / "run_config.json",
        {
            "args": {
                key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()
            },
            "train_count": len(split_indices),
            "val_count": len(val_indices),
            "prior_summary": prior.get("build_summary", {}),
        },
    )
    best = float("inf")
    best_epoch = 0
    stale = 0
    lr_plateau_best = float("inf")
    lr_plateau_bad_epochs = 0
    last_train_metrics: dict[str, float] | None = None
    last_val_metrics: dict[str, float] | None = None
    rng = random.Random(args.seed)
    recovered = restore_pretrain_run(args, optimizer, scaler, rng, device)
    best, best_epoch, stale = (
        recovered["best"],
        recovered["best_epoch"],
        recovered["stale"],
    )
    lr_plateau_best, lr_plateau_bad_epochs = (
        recovered["plateau_best"],
        recovered["plateau_bad"],
    )
    last_train_metrics, last_val_metrics = (
        recovered["last_train"],
        recovered["last_val"],
    )
    stop_reason = "epochs_complete"
    epoch = recovered["start_epoch"] - 1
    for epoch in range(recovered["start_epoch"], args.epochs + 1):
        current_lr = set_epoch_lr(optimizer, args, epoch)
        train_metrics = run_epoch(
            behavior_model,
            dataset,
            train_loader,
            prior,
            split_indices,
            optimizer,
            scaler,
            args,
            device,
            rng,
            epoch,
            "train",
        )
        last_train_metrics = train_metrics
        val_metrics = None
        if val_loader is not None:
            val_metrics = run_epoch(
                behavior_model,
                dataset,
                val_loader,
                prior,
                val_indices,
                None,
                scaler,
                args,
                device,
                rng,
                epoch,
                "val",
            )
        last_val_metrics = val_metrics
        metric = (
            val_metrics["loss"] if val_metrics is not None else train_metrics["loss"]
        )
        finite_epoch = math.isfinite(metric)
        if finite_epoch:
            next_lr, lr_reduced, lr_plateau_best, lr_plateau_bad_epochs = (
                update_plateau_lr(
                    optimizer,
                    args,
                    epoch=epoch,
                    metric=metric,
                    best=lr_plateau_best,
                    bad_epochs=lr_plateau_bad_epochs,
                )
            )
        else:
            next_lr, lr_reduced = (current_lr, False)
        improved = finite_epoch and metric < best - args.early_stopping_min_delta
        line = f"epoch={epoch} lr={current_lr:.6g} train_loss={train_metrics['loss']:.6g} train_kl={train_metrics['kl']:.6g} train_neighbor={train_metrics['neighbor']:.6g} train_var={train_metrics['var']:.6g} train_cov={train_metrics['cov']:.6g} train_sec={train_metrics['elapsed_sec']:.1f}"
        if len(optimizer.param_groups) > 1:
            line += " " + " ".join(
                (
                    f"lr_{group.get('name', index)}={float(group['lr']):.6g}"
                    for index, group in enumerate(optimizer.param_groups)
                )
            )
        if val_metrics is not None:
            line += f" val_loss={val_metrics['loss']:.6g} val_kl={val_metrics['kl']:.6g} val_neighbor={val_metrics['neighbor']:.6g} val_var={val_metrics['var']:.6g} val_cov={val_metrics['cov']:.6g} val_sec={val_metrics['elapsed_sec']:.1f}"
        if lr_reduced:
            line += f" lr_reduced_to={next_lr:.6g}"
        if not finite_epoch:
            line += " nonfinite=1 stopping"
        print(line, flush=True)
        if finite_epoch:
            extra_state = projection_checkpoint_state(raw_behavior)
            extra_state["args"] = {
                k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
            }
            extra_state.update(
                pretrain_checkpoint_state(
                    device=device,
                    best=best,
                    best_epoch=best_epoch,
                    stale=stale,
                    improved=improved,
                    metric=metric,
                    epoch=epoch,
                    plateau_best=lr_plateau_best,
                    plateau_bad=lr_plateau_bad_epochs,
                    scaler=scaler,
                    rng=rng,
                    train_metrics=train_metrics,
                    val_metrics=val_metrics,
                )
            )
            save_checkpoint(
                output_dir / "checkpoints" / "last.pt",
                raw_base,
                optimizer,
                args,
                epoch,
                metric,
                torch.empty(0),
                extra_state=extra_state,
            )
            if improved:
                save_checkpoint(
                    output_dir / "checkpoints" / "best.pt",
                    raw_base,
                    optimizer,
                    args,
                    epoch,
                    metric,
                    torch.empty(0),
                    extra_state=extra_state,
                )
        if improved:
            best = metric
            best_epoch = epoch
            stale = 0
        else:
            stale += 1
        if not finite_epoch or stale >= args.early_stopping_patience:
            stop_reason = "early_stop" if finite_epoch else "nonfinite"
            break
        if epoch < args.epochs and (
            args.stop_after_epoch is not None and epoch >= args.stop_after_epoch
        ):
            stop_reason = "paused"
            break
    write_json(
        output_dir / "metrics_summary.json",
        {
            "best_epoch": best_epoch,
            "last_epoch": epoch,
            "completed": stop_reason in ("epochs_complete", "early_stop"),
            "stop_reason": stop_reason,
            "best_stage1_loss": best,
            "last_lr": float(optimizer.param_groups[0]["lr"]),
            "last_train_metrics": last_train_metrics,
            "last_val_metrics": last_val_metrics,
        },
    )
    print(f"saved_stage1={output_dir}")
    if stop_reason == "nonfinite":
        raise FloatingPointError(
            "Non-finite Stage1 validation; stopped without promoting a checkpoint"
        )


def load_prior(path: Path, device: torch.device | None = None) -> dict[str, Any]:
    try:
        prior = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        prior = torch.load(path, map_location="cpu")
    for key in (
        "neighbor_indices",
        "neighbor_distances",
        "neighbor_weights",
        "neighbor_confidence",
    ):
        if key in prior:
            prior[key] = prior[key].cpu().contiguous()
    prior["_operator_context"] = prepare_operator_context(prior)
    return prior


def prepare_operator_context(prior: dict[str, Any]) -> dict[str, Any] | None:
    raw_features = prior.get("features")
    metadata = prior.get("sample_metadata")
    weights = prior.get("weights")
    if (
        not isinstance(raw_features, dict)
        or not isinstance(metadata, list)
        or (not isinstance(weights, dict))
    ):
        return None
    stats_indices = np.asarray(
        prior.get("split", {}).get("train") or list(range(len(metadata))),
        dtype=np.int64,
    )
    standardized = {
        name: standardize_block(
            value.detach().cpu().numpy()
            if torch.is_tensor(value)
            else np.asarray(value),
            stats_indices,
        )
        for name, value in raw_features.items()
    }
    return {
        "features": {
            name: torch.from_numpy(value.astype(np.float32, copy=False))
            for name, value in standardized.items()
        },
        "category": make_category_arrays(metadata),
        "weights": {str(name): float(value) for name, value in weights.items()},
    }


def build_contrastive_optimizer(
    wrapper: nn.Module, args: argparse.Namespace
) -> torch.optim.Optimizer:
    projection = getattr(wrapper, "projection_head", None)
    projection_params = (
        [param for param in projection.parameters() if param.requires_grad]
        if projection is not None
        else []
    )
    projection_ids = {id(param) for param in projection_params}
    encoder_params = [
        param
        for param in wrapper.parameters()
        if param.requires_grad and id(param) not in projection_ids
    ]
    if not projection_params or args.projection_lr is None:
        optimizer = make_adamw(
            (param for param in wrapper.parameters() if param.requires_grad),
            lr=args.lr,
            weight_decay=args.weight_decay,
            args=args,
        )
        optimizer.param_groups[0].update(
            name="encoder", base_lr=float(args.lr), min_lr=float(args.min_lr)
        )
        return optimizer
    groups = [
        {
            "params": encoder_params,
            "lr": float(args.lr),
            "name": "encoder",
            "base_lr": float(args.lr),
            "min_lr": float(args.min_lr),
        },
        {
            "params": projection_params,
            "lr": float(args.projection_lr),
            "name": "projection",
            "base_lr": float(args.projection_lr),
            "min_lr": float(args.min_lr),
        },
    ]
    return make_adamw(groups, lr=args.lr, weight_decay=args.weight_decay, args=args)


def freeze_spectrum_head(model: nn.Module) -> None:
    head = getattr(model, "spectrum_head", None)
    if head is None:
        return
    for param in head.parameters():
        param.requires_grad = False


def freeze_named_module(model: nn.Module, name: str) -> bool:
    module = getattr(model, name, None)
    if module is None:
        return False
    for param in module.parameters():
        param.requires_grad = False
    return True


def projection_checkpoint_state(wrapper: nn.Module) -> dict[str, Any]:
    projection_head = getattr(wrapper, "projection_head", None)
    if projection_head is None:
        return {}
    return {
        "contrastive_projection_head": projection_head.state_dict(),
        "contrastive_projection_config": {
            "projection_dim": int(getattr(wrapper, "projection_dim")),
            "projection_hidden_dim": int(getattr(wrapper, "projection_hidden_dim")),
        },
    }


def load_projection_state(wrapper: nn.Module, checkpoint_path: Path, device) -> None:
    projection_head = getattr(wrapper, "projection_head", None)
    if projection_head is None:
        return
    checkpoint = load_checkpoint(checkpoint_path, device)
    state = checkpoint.get("contrastive_projection_head")
    if state is None:
        raise KeyError(f"Missing contrastive_projection_head in {checkpoint_path}")
    projection_head.load_state_dict(state, strict=True)
    print(f"projection_checkpoint={checkpoint_path} loaded=1", flush=True)


def make_index_loader(
    indices: list[int], args: argparse.Namespace, device, *, shuffle: bool
) -> DataLoader:
    data = IndexDataset(indices)
    return DataLoader(
        data,
        batch_size=args.anchor_batch_size,
        shuffle=shuffle,
        num_workers=args.num_workers,
        collate_fn=lambda values: [int(v) for v in values],
    )


def run_epoch(
    model: nn.Module,
    dataset: PrecomputedDeviceGraphDataset,
    loader: DataLoader,
    prior: dict[str, Any],
    pool_indices: list[int],
    optimizer: torch.optim.Optimizer | None,
    scaler: torch.amp.GradScaler,
    args: argparse.Namespace,
    device,
    rng: random.Random,
    epoch: int,
    phase: str,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    totals = torch.zeros(6, dtype=torch.float64, device=device)
    pool_set = set((int(i) for i in pool_indices))
    max_steps = args.max_steps_per_epoch if training else args.max_val_steps
    start_time = time.perf_counter()
    last_log_time = start_time
    last_log_step = 0
    candidate_rng = random.Random(
        args.seed + 1000003 * epoch if training else args.seed + 91827
    )
    for step, anchors in enumerate(loader, start=1):
        if max_steps is not None and step > max_steps:
            break
        candidates, distances, candidate_weights, candidate_confidence = (
            make_candidate_rows(
                anchors, prior, pool_indices, pool_set, args, candidate_rng, device
            )
        )
        unique_ids = sorted(
            set(anchors).union((int(i) for row in candidates for i in row))
        )
        batch_graph = collate_device_graphs([dataset[idx] for idx in unique_ids])
        batch_graph = move_batch(batch_graph, device)
        pos = {idx: item for item, idx in enumerate(unique_ids)}
        anchor_pos = torch.tensor(
            [pos[int(idx)] for idx in anchors], dtype=torch.long, device=device
        )
        candidate_pos = torch.tensor(
            [[pos[int(idx)] for idx in row] for row in candidates],
            dtype=torch.long,
            device=device,
        )
        distances_t = torch.tensor(distances, dtype=torch.float32, device=device)
        candidate_weights_t = torch.tensor(
            candidate_weights, dtype=torch.float32, device=device
        )
        candidate_confidence_t = torch.tensor(
            candidate_confidence, dtype=torch.float32, device=device
        )
        with torch.set_grad_enabled(training):
            with torch.amp.autocast(
                "cuda",
                enabled=args.amp and device.type == "cuda",
                dtype=amp_dtype(args),
            ):
                raw_z = model(batch_graph)
                z = F.normalize(raw_z, dim=-1)
                z_anchor = z.index_select(0, anchor_pos)
                flat_candidates = candidate_pos.reshape(-1)
                z_candidate = z.index_select(0, flat_candidates).reshape(
                    candidate_pos.shape[0], candidate_pos.shape[1], -1
                )
                logits = torch.sum(z_anchor[:, None, :] * z_candidate, dim=-1) / max(
                    args.tau_z, 1e-06
                )
                log_q = F.log_softmax(logits, dim=-1)
                target_logits = -distances_t / max(args.tau_p, 1e-06)
                target_logits = (
                    target_logits - target_logits.max(dim=-1, keepdim=True).values
                )
                target_mass = torch.exp(
                    target_logits
                ) * candidate_confidence_t.clamp_min(1e-06)
                p = target_mass / target_mass.sum(dim=-1, keepdim=True).clamp_min(1e-08)
                kl = F.kl_div(log_q, p, reduction="batchmean")
                neighbor = weighted_neighbor_loss(
                    z_anchor, z_candidate, candidate_weights_t
                )
                var_loss, cov_loss = variance_covariance_loss(raw_z)
                loss = (
                    kl
                    + args.neighbor_weight * neighbor
                    + args.variance_weight * var_loss
                    + args.covariance_weight * cov_loss
                )
        if training:
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), args.max_grad_norm, error_if_nonfinite=True
            )
            scaler.step(optimizer)
            scaler.update()
        count = float(len(anchors))
        totals += torch.tensor(
            [
                float(loss.detach()) * count,
                float(kl.detach()) * count,
                float(neighbor.detach()) * count,
                float(var_loss.detach()) * count,
                float(cov_loss.detach()) * count,
                count,
            ],
            dtype=torch.float64,
            device=device,
        )
        if training and args.log_interval > 0 and (step % args.log_interval == 0):
            now = time.perf_counter()
            recent_steps = max(1, step - last_log_step)
            sec_per_step = (now - last_log_time) / recent_steps
            print(
                f"epoch={epoch} phase={phase} step={step}/{len(loader)} loss={float(loss.detach()):.6g} sec_per_step={sec_per_step:.3f}",
                flush=True,
            )
            last_log_time = now
            last_log_step = step
    denom = max(float(totals[5].item()), 1.0)
    return {
        "loss": float(totals[0].item() / denom),
        "kl": float(totals[1].item() / denom),
        "neighbor": float(totals[2].item() / denom),
        "var": float(totals[3].item() / denom),
        "cov": float(totals[4].item() / denom),
        "elapsed_sec": float(time.perf_counter() - start_time),
    }


def make_candidate_rows(
    anchors: list[int],
    prior: dict[str, Any],
    pool_indices: list[int],
    pool_set: set[int],
    args: argparse.Namespace,
    rng: random.Random,
    device: torch.device,
) -> tuple[list[list[int]], list[list[float]], list[list[float]], list[list[float]]]:
    neighbor_indices = prior["neighbor_indices"]
    neighbor_distances = prior["neighbor_distances"]
    neighbor_weights = prior["neighbor_weights"]
    neighbor_confidence = prior.get("neighbor_confidence")
    tau_op = max(float(prior.get("tau_op", 1.0)), 1e-06)
    operator_context = prior.get("_operator_context")
    rows: list[list[int]] = []
    distances: list[list[float]] = []
    weight_rows: list[list[float]] = []
    confidence_rows: list[list[float]] = []
    max_candidates = args.prior_topk + args.background_samples
    if max_candidates >= len(pool_indices):
        raise ValueError(
            f"Need more pool samples than candidates: pool={len(pool_indices)} candidates={max_candidates}"
        )
    for anchor in anchors:
        raw_neighbors = neighbor_indices[anchor, : args.prior_topk].tolist()
        raw_dist = neighbor_distances[anchor, : args.prior_topk].tolist()
        raw_weights = neighbor_weights[anchor, : args.prior_topk].tolist()
        if neighbor_confidence is not None:
            raw_confidence = neighbor_confidence[anchor, : args.prior_topk].tolist()
        else:
            raw_confidence = [
                float(weight) / max(math.exp(-float(distance) / tau_op), 1e-12)
                if math.isfinite(float(distance))
                else 0.0
                for weight, distance in zip(raw_weights, raw_dist, strict=True)
            ]
        candidates = []
        dists = []
        weights = []
        confidences = []
        for idx, value, weight, confidence in zip(
            raw_neighbors, raw_dist, raw_weights, raw_confidence, strict=True
        ):
            idx = int(idx)
            if idx >= 0 and idx in pool_set and (idx != int(anchor)):
                candidates.append(idx)
                dists.append(float(value))
                weights.append(float(weight))
                confidences.append(float(confidence))
        base_distance = (
            max([d for d in dists if math.isfinite(d)] or [1.0])
            + args.background_margin
        )
        blocked = set(candidates)
        blocked.add(int(anchor))
        background_ids: list[int] = []
        while len(candidates) < max_candidates:
            idx = int(pool_indices[rng.randrange(len(pool_indices))])
            if idx in blocked:
                continue
            blocked.add(idx)
            candidates.append(idx)
            background_ids.append(idx)
            weights.append(0.0)
        if background_ids and operator_context is not None:
            background_distances = operator_distance_matrix(
                torch.tensor([int(anchor)], dtype=torch.long),
                torch.tensor(background_ids, dtype=torch.long),
                operator_context["features"],
                operator_context["category"],
                operator_context["weights"],
            ).squeeze(0)
            anchor_confidence = float(
                operator_context["category"]["confidence"][int(anchor)]
            )
            for idx, value in zip(
                background_ids, background_distances.tolist(), strict=True
            ):
                dists.append(float(value))
                confidences.append(
                    min(
                        anchor_confidence,
                        float(operator_context["category"]["confidence"][idx]),
                    )
                )
        else:
            dists.extend([base_distance] * len(background_ids))
            confidences.extend([1.0] * len(background_ids))
        rows.append(candidates[:max_candidates])
        distances.append(dists[:max_candidates])
        weight_rows.append(weights[:max_candidates])
        confidence_rows.append(confidences[:max_candidates])
    return (rows, distances, weight_rows, confidence_rows)


def weighted_neighbor_loss(
    z_anchor: torch.Tensor, z_candidate: torch.Tensor, candidate_weights: torch.Tensor
) -> torch.Tensor:
    weight_sum = candidate_weights.sum(dim=1)
    valid = weight_sum > 0.0
    if not bool(valid.any()):
        return z_anchor.new_zeros(())
    weights = candidate_weights[valid] / weight_sum[valid, None].clamp_min(1e-08)
    cosine = torch.sum(z_anchor[valid, None, :] * z_candidate[valid], dim=-1)
    return torch.sum(weights * (1.0 - cosine), dim=1).mean()


def variance_covariance_loss(z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if z.shape[0] < 2:
        return (z.new_zeros(()), z.new_zeros(()))
    centered = z - z.mean(dim=0, keepdim=True)
    std = torch.sqrt(centered.var(dim=0, unbiased=False) + 0.0001)
    var_loss = torch.mean(F.relu(1.0 - std))
    cov = centered.T @ centered / max(z.shape[0] - 1, 1)
    cov_loss = off_diagonal(cov).pow(2).mean()
    return (var_loss, cov_loss)


def off_diagonal(x: torch.Tensor) -> torch.Tensor:
    n, m = x.shape
    if n != m:
        raise ValueError("off_diagonal expects a square matrix")
    return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()


if __name__ == "__main__":
    main()
