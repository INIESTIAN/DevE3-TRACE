from __future__ import annotations
import argparse
import json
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
    load_model_state,
    make_grad_scaler,
    move_batch,
    save_checkpoint,
    set_epoch_lr,
    set_seed,
    update_plateau_lr,
    write_json,
)
from scripts.train_stage1_op_prior import (
    BehaviorWrapper,
    build_contrastive_optimizer,
    freeze_named_module,
    freeze_spectrum_head,
    load_projection_state,
    load_prior,
    projection_checkpoint_state,
    variance_covariance_loss,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 2 exact-spectrum metric calibration for a device encoder."
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--prior-graph", type=Path, required=True)
    parser.add_argument("--anchors-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--encoder", choices=("alignn",), default="alignn")
    parser.add_argument(
        "--model-size", choices=["lite", "base", "large"], default="base"
    )
    parser.add_argument("--init-checkpoint", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--anchor-batch-size", type=int, default=2)
    parser.add_argument("--exact-topk", type=int, default=10)
    parser.add_argument("--op-topk", type=int, default=5)
    parser.add_argument(
        "--op-search-topk",
        type=int,
        default=0,
        help="Stored prior neighbors to scan before taking op-topk; 0 scans all stored neighbors.",
    )
    parser.add_argument(
        "--op-pool-scope",
        choices=["anchors", "split"],
        default="split",
        help="Choose operator-prior positives from only Stage2 anchors or from a full prior split.",
    )
    parser.add_argument(
        "--op-pool-split",
        default="train",
        help="Prior split used when --op-pool-scope=split.",
    )
    parser.add_argument("--background-samples", type=int, default=16)
    parser.add_argument("--background-margin", type=float, default=3.0)
    parser.add_argument("--anchor-val-fraction", type=float, default=0.1)
    parser.add_argument("--tau-t", type=float, default=1.0)
    parser.add_argument("--tau-z", type=float, default=0.15)
    parser.add_argument("--exact-pull-weight", type=float, default=0.0)
    parser.add_argument(
        "--exact-pull-tau",
        type=float,
        default=None,
        help="Distance temperature for exact cosine pull; defaults to --tau-t.",
    )
    parser.add_argument("--op-prior-weight", type=float, default=0.1)
    parser.add_argument("--variance-weight", type=float, default=0.5)
    parser.add_argument("--covariance-weight", type=float, default=0.01)
    parser.add_argument("--lr", type=float, default=0.0001)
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
    parser.add_argument("--energy-min", type=float, default=-0.800559937953949)
    parser.add_argument("--energy-max", type=float, default=0.7936465740203857)
    parser.add_argument("--energy-points", type=int, default=200)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--graph-cache-size", type=int, default=16)
    parser.add_argument(
        "--preload-graphs", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument("--max-steps-per-epoch", type=int, default=None)
    parser.add_argument("--max-val-steps", type=int, default=None)
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument("--early-stopping-patience", type=int, default=25)
    parser.add_argument("--early-stopping-min-delta", type=float, default=0.0)
    parser.add_argument("--dropout-override", type=float, default=None)
    parser.add_argument(
        "--projection-dim",
        type=int,
        default=0,
        help="Must match the Stage1 contrastive projection size.",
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
        help="Keep CGCNN BiasFiLM unchanged during Stage2.",
    )
    parser.add_argument("--amp", action="store_true")
    add_acceleration_args(parser)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    add_pretrain_resume_args(parser)
    return parser.parse_args()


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
    dataset = PrecomputedDeviceGraphDataset(
        args.data_root, cache_size=args.graph_cache_size
    )
    if args.preload_graphs:
        dataset.preload()
    anchors = load_anchor_indices(args.anchors_file)
    train_anchors, val_anchors = split_anchor_indices(
        anchors, args.anchor_val_fraction, args.seed
    )
    op_pool_indices = make_op_pool_indices(prior, args, train_anchors + val_anchors)
    exact_graph_path = output_dir / "exact_anchor_graph.pt"
    exact_graph = build_exact_graph_package(dataset, train_anchors, val_anchors, args)
    exact_graph_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(exact_graph, exact_graph_path)
    write_json(
        output_dir / "run_config.json",
        {
            "args": {
                key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()
            },
            "anchor_count": len(anchors),
            "train_anchor_count": len(train_anchors),
            "val_anchor_count": len(val_anchors),
            "op_pool_count": len(op_pool_indices),
            "exact_graph_summary": exact_graph["summary"],
        },
    )
    exact_graphs = torch.load(exact_graph_path, map_location="cpu", weights_only=False)
    exact_graphs = prepare_exact_graph(exact_graphs)
    set_seed(args.seed)
    model_base = build_encoder(args.encoder, model_size=args.model_size).to(device)
    apply_dropout_override(model_base, args.dropout_override)
    freeze_spectrum_head(model_base)
    if args.freeze_bias_film:
        freeze_named_module(model_base, "bias_film")
    initial_checkpoint = args.resume_checkpoint or args.init_checkpoint
    load_model_state(model_base, initial_checkpoint, device, strict=True)
    behavior_model: nn.Module = BehaviorWrapper(
        model_base,
        projection_dim=args.projection_dim,
        projection_hidden_dim=args.projection_hidden_dim,
    ).to(device)
    load_projection_state(behavior_model, initial_checkpoint, device)
    raw_behavior = behavior_model
    raw_base = model_base
    optimizer = build_contrastive_optimizer(raw_behavior, args)
    scaler = make_grad_scaler(args, device)
    train_loader = make_loader(train_anchors, args, device, shuffle=True)
    val_loader = (
        make_loader(val_anchors, args, device, shuffle=False) if val_anchors else None
    )
    rng = random.Random(args.seed)
    best = float("inf")
    best_epoch = 0
    stale = 0
    lr_plateau_best = float("inf")
    lr_plateau_bad_epochs = 0
    last_train_metrics: dict[str, float] | None = None
    last_val_metrics: dict[str, float] | None = None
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
            select_exact_graph(exact_graphs, "train"),
            prior,
            train_anchors,
            op_pool_indices,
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
                select_exact_graph(exact_graphs, "val"),
                prior,
                train_anchors,
                op_pool_indices,
                None,
                scaler,
                args,
                device,
                rng,
                epoch,
                "val",
            )
        last_val_metrics = val_metrics
        source_metric = (
            val_metrics["loss"] if val_metrics is not None else train_metrics["loss"]
        )
        metric = source_metric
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
        line = f"epoch={epoch} lr={current_lr:.6g} train_loss={train_metrics['loss']:.6g} train_exact_kl={train_metrics['exact_kl']:.6g} train_exact_pull={train_metrics['exact_pull']:.6g} train_op_loss={train_metrics['op_loss']:.6g} train_exact_n={train_metrics['exact_neighbor_count_mean']:.3g} train_op_n={train_metrics['op_neighbor_count_mean']:.3g} train_var={train_metrics['var']:.6g} train_cov={train_metrics['cov']:.6g} train_op_external={train_metrics['op_neighbor_external_fraction']:.3g} train_sec={train_metrics['elapsed_sec']:.1f}"
        if len(optimizer.param_groups) > 1:
            line += " " + " ".join(
                (
                    f"lr_{group.get('name', index)}={float(group['lr']):.6g}"
                    for index, group in enumerate(optimizer.param_groups)
                )
            )
        if val_metrics is not None:
            line += f" val_loss={val_metrics['loss']:.6g} val_exact_kl={val_metrics['exact_kl']:.6g} val_exact_pull={val_metrics['exact_pull']:.6g} val_op_loss={val_metrics['op_loss']:.6g} val_exact_n={val_metrics['exact_neighbor_count_mean']:.3g} val_op_n={val_metrics['op_neighbor_count_mean']:.3g} val_var={val_metrics['var']:.6g} val_cov={val_metrics['cov']:.6g} val_op_external={val_metrics['op_neighbor_external_fraction']:.3g} val_sec={val_metrics['elapsed_sec']:.1f}"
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
            "best_stage2_loss": best,
            "last_lr": float(optimizer.param_groups[0]["lr"]),
            "last_train_metrics": last_train_metrics,
            "last_val_metrics": last_val_metrics,
        },
    )
    print(f"saved_stage2={output_dir}")
    if stop_reason == "nonfinite":
        raise FloatingPointError(
            "Non-finite Stage2 validation; stopped without promoting a checkpoint"
        )


def load_anchor_indices(path: Path) -> list[int]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    raw = payload.get("indices") if isinstance(payload, dict) else payload
    if not isinstance(raw, list):
        raise ValueError(f"{path} must contain a list of indices or an indices field")
    return sorted((int(i) for i in raw))


def split_anchor_indices(
    indices: list[int], val_fraction: float, seed: int
) -> tuple[list[int], list[int]]:
    rng = random.Random(seed)
    shuffled = list(indices)
    rng.shuffle(shuffled)
    n_val = int(round(len(shuffled) * val_fraction))
    val = sorted(shuffled[:n_val])
    train = sorted(shuffled[n_val:])
    return (train, val)


def make_op_pool_indices(
    prior: dict[str, Any], args: argparse.Namespace, fallback: list[int]
) -> list[int]:
    if args.op_pool_scope == "anchors":
        return sorted(set((int(i) for i in fallback)))
    raw = prior.get("split", {}).get(args.op_pool_split, [])
    if not raw:
        return sorted(set((int(i) for i in fallback)))
    return sorted(set((int(i) for i in raw)))


def build_exact_graph_package(
    dataset: PrecomputedDeviceGraphDataset,
    train_anchors: list[int],
    val_anchors: list[int],
    args: argparse.Namespace,
) -> dict[str, Any]:
    graphs: dict[str, dict[str, Any] | None] = {
        "train": build_exact_anchor_graph(dataset, train_anchors, args),
        "val": build_exact_query_graph(dataset, val_anchors, train_anchors, args)
        if val_anchors
        else None,
    }
    return {
        "version": 3,
        "split_scoped": True,
        "validation_reference": "train",
        "graphs": graphs,
        "summary": {
            name: graph["summary"] if graph is not None else None
            for name, graph in graphs.items()
        },
    }


def select_exact_graph(package: dict[str, Any], split: str) -> dict[str, Any]:
    if "graphs" not in package:
        return package
    graph = package["graphs"].get(split)
    if graph is None:
        raise RuntimeError(f"No exact graph available for split={split}")
    return graph


def build_exact_anchor_graph(
    dataset: PrecomputedDeviceGraphDataset, anchors: list[int], args: argparse.Namespace
) -> dict[str, Any]:
    return build_exact_query_graph(dataset, anchors, anchors, args)


def build_exact_query_graph(
    dataset: PrecomputedDeviceGraphDataset,
    query_anchors: list[int],
    reference_anchors: list[int],
    args: argparse.Namespace,
) -> dict[str, Any]:
    query_arr = np.asarray(query_anchors, dtype=np.int64)
    reference_arr = np.asarray(reference_anchors, dtype=np.int64)
    query_set = set((int(idx) for idx in query_anchors))
    reference_set = set((int(idx) for idx in reference_anchors))
    excludes_self = bool(query_set.intersection(reference_set))
    available = len(reference_anchors) - (1 if excludes_self else 0)
    if not query_anchors or available <= 0 or args.exact_topk <= 0:
        return {
            "version": 3,
            "anchors": torch.from_numpy(query_arr),
            "reference_indices": torch.from_numpy(reference_arr),
            "anchor_to_row": {int(idx): row for row, idx in enumerate(query_anchors)},
            "neighbor_indices": torch.empty((len(query_anchors), 0), dtype=torch.long),
            "neighbor_distances": torch.empty(
                (len(query_anchors), 0), dtype=torch.float32
            ),
            "summary": {
                "anchor_count": len(query_anchors),
                "query_count": len(query_anchors),
                "reference_count": len(reference_anchors),
                "topk": 0,
                "mean_exact_neighbor_distance": 0.0,
                "median_exact_neighbor_distance": 0.0,
            },
        }
    query_spectra = load_log_spectra(
        dataset, query_anchors, args.energy_min, args.energy_max, args.energy_points
    )
    if query_anchors == reference_anchors:
        reference_spectra = query_spectra
    else:
        reference_spectra = load_log_spectra(
            dataset,
            reference_anchors,
            args.energy_min,
            args.energy_max,
            args.energy_points,
        )
    d_mag = pairwise_l2_cross(query_spectra, reference_spectra)
    d_shape = pairwise_shape_distance_cross(query_spectra, reference_spectra)
    distance = d_mag + 0.5 * d_shape
    reference_positions = {int(idx): pos for pos, idx in enumerate(reference_anchors)}
    for row, idx in enumerate(query_anchors):
        position = reference_positions.get(int(idx))
        if position is not None:
            distance[row, position] = np.inf
    topk = min(args.exact_topk, available)
    positions = np.argpartition(distance, kth=max(topk - 1, 0), axis=1)[:, :topk]
    sorted_order = np.take_along_axis(distance, positions, axis=1).argsort(axis=1)
    positions = np.take_along_axis(positions, sorted_order, axis=1)
    distances = np.take_along_axis(distance, positions, axis=1)
    neighbor_indices = reference_arr[positions]
    finite = distances[np.isfinite(distances)]
    return {
        "version": 3,
        "anchors": torch.from_numpy(query_arr),
        "reference_indices": torch.from_numpy(reference_arr),
        "distance_matrix": torch.from_numpy(distance.astype(np.float32, copy=False)),
        "anchor_to_row": {int(idx): row for row, idx in enumerate(query_anchors)},
        "neighbor_indices": torch.from_numpy(
            neighbor_indices.astype(np.int64, copy=False)
        ),
        "neighbor_distances": torch.from_numpy(
            distances.astype(np.float32, copy=False)
        ),
        "summary": {
            "anchor_count": len(query_anchors),
            "query_count": len(query_anchors),
            "reference_count": len(reference_anchors),
            "topk": topk,
            "mean_exact_neighbor_distance": float(finite.mean())
            if finite.size
            else 0.0,
            "median_exact_neighbor_distance": float(np.median(finite))
            if finite.size
            else 0.0,
        },
    }


def load_log_spectra(
    dataset: PrecomputedDeviceGraphDataset,
    indices: list[int],
    energy_min: float,
    energy_max: float,
    energy_points: int,
) -> np.ndarray:
    grid = np.linspace(energy_min, energy_max, energy_points, dtype=np.float32)
    rows = []
    for idx in indices:
        graph = dataset[int(idx)]
        energy = graph.energy_eV.detach().cpu().numpy().astype(np.float64)
        target = (
            graph.target_transmission.detach()
            .cpu()
            .numpy()
            .reshape(-1)
            .astype(np.float64)
        )
        order = np.argsort(energy)
        interp = np.interp(grid, energy[order], target[order])
        rows.append(np.log10(np.maximum(interp, 1e-12)).astype(np.float32))
    return np.vstack(rows)


def pairwise_l2(x: np.ndarray, chunk: int = 512) -> np.ndarray:
    return pairwise_l2_cross(x, x, chunk=chunk)


def pairwise_l2_cross(
    query: np.ndarray, reference: np.ndarray, chunk: int = 512
) -> np.ndarray:
    query_t = torch.from_numpy(query.astype(np.float32, copy=False))
    reference_t = torch.from_numpy(reference.astype(np.float32, copy=False))
    out = np.empty((query.shape[0], reference.shape[0]), dtype=np.float32)
    reference_sq = torch.sum(reference_t * reference_t, dim=1, keepdim=True).T
    for start in range(0, query.shape[0], chunk):
        q = query_t[start : start + chunk]
        q2 = torch.sum(q * q, dim=1, keepdim=True)
        dist = (
            (q2 + reference_sq - 2.0 * q @ reference_t.T).clamp_min(0.0)
            / float(query.shape[1])
        ).sqrt()
        out[start : start + chunk] = dist.numpy()
    return out


def pairwise_shape_distance(x: np.ndarray) -> np.ndarray:
    return pairwise_shape_distance_cross(x, x)


def pairwise_shape_distance_cross(
    query: np.ndarray, reference: np.ndarray
) -> np.ndarray:
    query_centered = query - query.mean(axis=1, keepdims=True)
    reference_centered = reference - reference.mean(axis=1, keepdims=True)
    query_norm = np.linalg.norm(query_centered, axis=1, keepdims=True)
    reference_norm = np.linalg.norm(reference_centered, axis=1, keepdims=True)
    query_flat = query_norm[:, 0] < 1e-08
    reference_flat = reference_norm[:, 0] < 1e-08
    query_normalized = query_centered / np.maximum(query_norm, 1e-08)
    reference_normalized = reference_centered / np.maximum(reference_norm, 1e-08)
    corr = np.clip(query_normalized @ reference_normalized.T, -1.0, 1.0)
    distance = 1.0 - corr
    both_flat = query_flat[:, None] & reference_flat[None, :]
    distance[both_flat] = 0.0
    return distance.astype(np.float32)


def make_loader(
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


def prepare_exact_graph(exact_graph: dict[str, Any]) -> dict[str, Any]:
    if "graphs" in exact_graph:
        exact_graph["graphs"] = {
            split: prepare_exact_graph(graph) if graph is not None else None
            for split, graph in exact_graph["graphs"].items()
        }
        return exact_graph
    if "anchor_to_row" in exact_graph:
        exact_graph["anchor_to_row"] = {
            int(k): int(v) for k, v in exact_graph["anchor_to_row"].items()
        }
    else:
        anchors = exact_graph.get("anchors")
        if anchors is None:
            raise KeyError("anchor_to_row")
        if torch.is_tensor(anchors):
            anchors_iter = anchors.cpu().tolist()
        else:
            anchors_iter = anchors
        exact_graph["anchor_to_row"] = {
            int(idx): row for row, idx in enumerate(anchors_iter)
        }
    for key in (
        "anchors",
        "reference_indices",
        "distance_matrix",
        "neighbor_indices",
        "neighbor_distances",
    ):
        if key in exact_graph and torch.is_tensor(exact_graph[key]):
            exact_graph[key] = exact_graph[key].cpu().contiguous()
    if "reference_indices" in exact_graph:
        exact_graph["reference_to_col"] = {
            int(idx): col
            for col, idx in enumerate(exact_graph["reference_indices"].tolist())
        }
    return exact_graph


def run_epoch(
    model: nn.Module,
    dataset: PrecomputedDeviceGraphDataset,
    loader: DataLoader,
    exact_graph: dict[str, Any],
    prior: dict[str, Any],
    exact_pool_indices: list[int],
    op_pool_indices: list[int],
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
    totals = torch.zeros(12, dtype=torch.float64, device=device)
    exact_pool_set = set((int(i) for i in exact_pool_indices))
    op_pool_set = set((int(i) for i in op_pool_indices))
    max_steps = args.max_steps_per_epoch if training else args.max_val_steps
    start_time = time.perf_counter()
    last_log_time = start_time
    last_log_step = 0
    candidate_rng = random.Random(
        args.seed + 1000003 * epoch if training else args.seed + 73331
    )
    for step, anchors in enumerate(loader, start=1):
        if max_steps is not None and step > max_steps:
            break
        (
            exact_candidates,
            exact_distances,
            exact_counts,
            op_candidates,
            op_weights,
            op_counts,
            op_external_counts,
        ) = make_candidate_rows(
            anchors,
            exact_graph,
            prior,
            exact_pool_indices,
            exact_pool_set,
            op_pool_indices,
            op_pool_set,
            args,
            candidate_rng,
        )
        unique_ids = sorted(
            set(anchors)
            .union((int(i) for row in exact_candidates for i in row))
            .union((int(i) for row in op_candidates for i in row))
        )
        batch_graph = collate_device_graphs([dataset[idx] for idx in unique_ids])
        batch_graph = move_batch(batch_graph, device)
        pos = {idx: item for item, idx in enumerate(unique_ids)}
        anchor_pos = torch.tensor(
            [pos[int(idx)] for idx in anchors], dtype=torch.long, device=device
        )
        exact_pos = torch.tensor(
            [[pos[int(idx)] for idx in row] for row in exact_candidates],
            dtype=torch.long,
            device=device,
        )
        op_pos = torch.tensor(
            [[pos[int(idx)] for idx in row] for row in op_candidates],
            dtype=torch.long,
            device=device,
        )
        exact_dist = torch.tensor(exact_distances, dtype=torch.float32, device=device)
        op_weight_t = torch.tensor(op_weights, dtype=torch.float32, device=device)
        with torch.set_grad_enabled(training):
            with torch.amp.autocast(
                "cuda",
                enabled=args.amp and device.type == "cuda",
                dtype=amp_dtype(args),
            ):
                raw_z = model(batch_graph)
                z = F.normalize(raw_z, dim=-1)
                z_anchor = z.index_select(0, anchor_pos)
                z_exact = z.index_select(0, exact_pos.reshape(-1)).reshape(
                    exact_pos.shape[0], exact_pos.shape[1], -1
                )
                logits = torch.sum(z_anchor[:, None, :] * z_exact, dim=-1) / max(
                    args.tau_z, 1e-06
                )
                log_q = F.log_softmax(logits, dim=-1)
                p = F.softmax(-exact_dist / max(args.tau_t, 1e-06), dim=-1)
                exact_kl = F.kl_div(log_q, p, reduction="batchmean")
                exact_pull = exact_neighbor_pull_loss(
                    z_anchor,
                    z_exact,
                    exact_dist,
                    exact_counts,
                    tau=float(
                        args.exact_pull_tau
                        if args.exact_pull_tau is not None
                        else args.tau_t
                    ),
                )
                z_op = z.index_select(0, op_pos.reshape(-1)).reshape(
                    op_pos.shape[0], op_pos.shape[1], -1
                )
                op_loss = op_neighbor_loss(z_anchor, z_op, op_weight_t)
                var_loss, cov_loss = variance_covariance_loss(raw_z)
                loss = (
                    exact_kl
                    + args.exact_pull_weight * exact_pull
                    + args.op_prior_weight * op_loss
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
                float(exact_kl.detach()) * count,
                float(exact_pull.detach()) * count,
                float(op_loss.detach()) * count,
                float(var_loss.detach()) * count,
                float(cov_loss.detach()) * count,
                count,
                float(sum(exact_counts)),
                float(sum(op_counts)),
                float(sum((1 for item in op_counts if item > 0))),
                float(sum(op_external_counts)),
                float(sum((1 for item in op_external_counts if item > 0))),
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
    denom = max(float(totals[6].item()), 1.0)
    op_count = max(float(totals[8].item()), 1.0)
    return {
        "loss": float(totals[0].item() / denom),
        "exact_kl": float(totals[1].item() / denom),
        "exact_pull": float(totals[2].item() / denom),
        "op_loss": float(totals[3].item() / denom),
        "var": float(totals[4].item() / denom),
        "cov": float(totals[5].item() / denom),
        "exact_neighbor_count_mean": float(totals[7].item() / denom),
        "op_neighbor_count_mean": float(totals[8].item() / denom),
        "op_neighbor_row_fraction": float(totals[9].item() / denom),
        "op_neighbor_external_count_mean": float(totals[10].item() / denom),
        "op_neighbor_external_fraction": float(totals[10].item() / op_count),
        "op_neighbor_external_row_fraction": float(totals[11].item() / denom),
        "elapsed_sec": float(time.perf_counter() - start_time),
    }


def make_candidate_rows(
    anchors: list[int],
    exact_graph: dict[str, Any],
    prior: dict[str, Any],
    exact_pool_indices: list[int],
    exact_pool_set: set[int],
    op_pool_indices: list[int],
    op_pool_set: set[int],
    args: argparse.Namespace,
    rng: random.Random,
) -> tuple[
    list[list[int]],
    list[list[float]],
    list[int],
    list[list[int]],
    list[list[float]],
    list[int],
    list[int],
]:
    anchor_to_row = exact_graph["anchor_to_row"]
    exact_neighbors = exact_graph["neighbor_indices"]
    exact_distances = exact_graph["neighbor_distances"]
    exact_distance_matrix = exact_graph.get("distance_matrix")
    reference_to_col = exact_graph.get("reference_to_col", {})
    prior_neighbors = prior["neighbor_indices"]
    prior_distances = prior["neighbor_distances"]
    prior_weights = prior["neighbor_weights"]
    exact_rows: list[list[int]] = []
    exact_dists: list[list[float]] = []
    exact_counts: list[int] = []
    op_rows: list[list[int]] = []
    op_weight_rows: list[list[float]] = []
    op_counts: list[int] = []
    op_external_counts: list[int] = []
    max_exact = args.exact_topk + args.background_samples
    if max_exact >= len(exact_pool_indices):
        raise ValueError(
            f"Need more exact-pool samples than candidates: pool={len(exact_pool_indices)} candidates={max_exact}"
        )
    op_search_topk = (
        int(args.op_search_topk)
        if int(args.op_search_topk) > 0
        else int(prior_neighbors.shape[1])
    )
    op_search_topk = max(0, min(op_search_topk, int(prior_neighbors.shape[1])))
    for anchor in anchors:
        row = anchor_to_row[int(anchor)]
        candidates = []
        dists = []
        for idx, dist_value in zip(
            exact_neighbors[row].tolist(), exact_distances[row].tolist(), strict=True
        ):
            idx = int(idx)
            if idx >= 0 and idx in exact_pool_set and (idx != int(anchor)):
                candidates.append(idx)
                dists.append(float(dist_value))
            if len(candidates) >= args.exact_topk:
                break
        n_exact = len(candidates)
        base_distance = (
            max([d for d in dists if math.isfinite(d)] or [1.0])
            + args.background_margin
        )
        blocked = set(candidates)
        blocked.add(int(anchor))
        while len(candidates) < max_exact:
            idx = int(exact_pool_indices[rng.randrange(len(exact_pool_indices))])
            if idx in blocked:
                continue
            blocked.add(idx)
            candidates.append(idx)
            if exact_distance_matrix is not None and idx in reference_to_col:
                dists.append(float(exact_distance_matrix[row, reference_to_col[idx]]))
            else:
                dists.append(base_distance)
        exact_rows.append(candidates[:max_exact])
        exact_dists.append(dists[:max_exact])
        exact_counts.append(min(n_exact, args.exact_topk))
        op_candidates = []
        op_weights = []
        op_blocked = {int(anchor)}
        raw_neighbors = prior_neighbors[int(anchor), :op_search_topk].tolist()
        raw_distances = prior_distances[int(anchor), :op_search_topk].tolist()
        raw_weights = prior_weights[int(anchor), :op_search_topk].tolist()
        for idx, dist_value, weight_value in zip(
            raw_neighbors, raw_distances, raw_weights, strict=True
        ):
            idx = int(idx)
            weight = float(weight_value)
            if (
                idx >= 0
                and idx in op_pool_set
                and (idx not in op_blocked)
                and math.isfinite(float(dist_value))
                and math.isfinite(weight)
                and (weight > 0.0)
            ):
                op_candidates.append(idx)
                op_weights.append(weight)
                op_blocked.add(idx)
            if len(op_candidates) >= args.op_topk:
                break
        n_op = len(op_candidates)
        n_external = sum((1 for idx in op_candidates if idx not in exact_pool_set))
        while len(op_candidates) < args.op_topk:
            idx = int(op_pool_indices[rng.randrange(len(op_pool_indices))])
            if idx not in op_blocked:
                op_candidates.append(idx)
                op_weights.append(0.0)
                op_blocked.add(idx)
        op_rows.append(op_candidates[: args.op_topk])
        op_weight_rows.append(op_weights[: args.op_topk])
        op_counts.append(min(n_op, args.op_topk))
        op_external_counts.append(min(n_external, args.op_topk))
    return (
        exact_rows,
        exact_dists,
        exact_counts,
        op_rows,
        op_weight_rows,
        op_counts,
        op_external_counts,
    )


def op_neighbor_loss(
    z_anchor: torch.Tensor, z_op: torch.Tensor, op_weights: torch.Tensor
) -> torch.Tensor:
    weight_sum = op_weights.sum(dim=1)
    valid = weight_sum > 0.0
    if not bool(valid.any()):
        return z_anchor.new_zeros(())
    weights = op_weights[valid] / weight_sum[valid, None].clamp_min(1e-08)
    cosine = torch.sum(z_anchor[valid, None, :] * z_op[valid], dim=-1)
    return torch.sum(weights * (1.0 - cosine), dim=1).mean()


def exact_neighbor_pull_loss(
    z_anchor: torch.Tensor,
    z_exact: torch.Tensor,
    exact_distances: torch.Tensor,
    exact_counts: list[int],
    *,
    tau: float,
) -> torch.Tensor:
    positions = torch.arange(z_exact.shape[1], device=z_exact.device).unsqueeze(0)
    counts = torch.tensor(
        exact_counts, dtype=torch.long, device=z_exact.device
    ).unsqueeze(1)
    mask = positions < counts
    valid = mask.any(dim=1)
    if not bool(valid.any()):
        return z_anchor.new_zeros(())
    logits = -exact_distances / max(float(tau), 1e-06)
    logits = logits.masked_fill(~mask, torch.finfo(logits.dtype).min)
    weights = F.softmax(logits[valid], dim=-1)
    cosine = torch.sum(z_anchor[valid, None, :] * z_exact[valid], dim=-1)
    return torch.sum(weights * (1.0 - cosine), dim=1).mean()


if __name__ == "__main__":
    main()
