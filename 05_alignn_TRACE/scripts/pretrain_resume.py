"""Single-GPU epoch-boundary recovery for the two contrastive stages."""

from pathlib import Path
import math
import numpy as np
import torch
from scripts.train_npz import capture_rng_state, restore_rng_state


def add_pretrain_resume_args(parser):
    parser.add_argument("--resume-checkpoint", type=Path)
    parser.add_argument("--stop-after-epoch", type=int)


def restore_pretrain_run(args, optimizer, scaler, rng, device):
    defaults = dict(
        best=math.inf,
        best_epoch=0,
        stale=0,
        plateau_best=math.inf,
        plateau_bad=0,
        start_epoch=1,
        last_train=None,
        last_val=None,
    )
    if args.resume_checkpoint is None:
        return defaults
    checkpoint = torch.load(
        args.resume_checkpoint, map_location="cpu", weights_only=False
    )
    state = checkpoint.get("pretrain_state")
    if state is None:
        raise ValueError(
            "Checkpoint lacks complete pretraining recovery state; cannot silently restart optimizer/schedule"
        )
    old_args = checkpoint["args"]
    ignored = {
        "resume_checkpoint",
        "stop_after_epoch",
        "output_dir",
        "log_interval",
        "device",
        "graph_cache_size",
        "preload_graphs",
        "num_workers",
    }
    for key, value in vars(args).items():
        if (
            key not in ignored
            and key in old_args
            and (str(value) != str(old_args[key]))
        ):
            raise ValueError(f"Resume configuration changed: {key}")
    optimizer.load_state_dict(checkpoint["optimizer"])
    scaler.load_state_dict(state["scaler"])
    rng.setstate(state["candidate_rng"])
    np.random.set_state(state["numpy_rng"])
    restore_rng_state(state["rng"], device)
    defaults.update({k: state[k] for k in defaults if k in state})
    defaults["start_epoch"] = int(checkpoint["epoch"]) + 1
    return defaults


def pretrain_checkpoint_state(
    *,
    device,
    best,
    best_epoch,
    stale,
    improved,
    metric,
    epoch,
    plateau_best,
    plateau_bad,
    scaler,
    rng,
    train_metrics,
    val_metrics,
):
    return {
        "pretrain_state": dict(
            best=metric if improved else best,
            best_epoch=epoch if improved else best_epoch,
            stale=0 if improved else stale + 1,
            plateau_best=plateau_best,
            plateau_bad=plateau_bad,
            scaler=scaler.state_dict(),
            candidate_rng=rng.getstate(),
            numpy_rng=np.random.get_state(),
            rng=capture_rng_state(device),
            last_train=train_metrics,
            last_val=val_metrics,
        )
    }
