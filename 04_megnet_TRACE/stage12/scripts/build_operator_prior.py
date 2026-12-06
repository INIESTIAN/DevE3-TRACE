from __future__ import annotations

from device_encoder.data.identifiers import archive_name, export_archive_id

import argparse
import csv
import json
import math
from pathlib import Path
import random
import sys
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


HBAR2_OVER_2M0_EV_A2 = 3.80998212
EPS = 1.0e-8

CRITICAL_FLOAT_GROUPS: dict[str, tuple[str, ...]] = {
    "channel_length": ("channel_length_A", "Lg_A_assuming_nm"),
    "gate_length": ("Lg_file_value", "Lg_A_assuming_nm", "channel_length_A"),
    "oxide_thickness": ("EOT_file_value",),
    "doping_density": ("Nd_cm3",),
    "gate_voltage": ("Vg_V",),
    "drain_voltage": ("Vd_V",),
    "band_edge": ("effective_Ec0_eV", "Ec0_eV"),
    "gate_region_start": ("gate_start_A",),
    "gate_region_end": ("gate_end_A",),
    "source_doping_end": ("source_doping_end_A",),
    "drain_doping_start": ("drain_doping_start_A",),
    "gate_coupling": ("gate_coupling_alpha",),
    "doping_shift": ("doping_shift_eV",),
}

OPTIONAL_FLOAT_FIELDS: tuple[str, ...] = (
    "Egap_eV",
    "hopping_eV",
    "me",
)

AUDITED_FLOAT_FIELDS = tuple(
    sorted(
        {field for fields in CRITICAL_FLOAT_GROUPS.values() for field in fields}.union(
            OPTIONAL_FLOAT_FIELDS
        )
    )
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build spectrum-free operator-prior graph for Proposed Stage 1."
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--parameter-csv", type=Path, required=True)
    parser.add_argument("--split-file", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", choices=("full-op",), default="full-op")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument(
        "--search-top-k",
        type=int,
        default=0,
        help="Candidate neighbors searched before robust filtering; 0 uses --top-k.",
    )
    parser.add_argument("--tau-op", type=float, default=1.0)
    parser.add_argument("--mutual-edge-weight", type=float, default=1.0)
    parser.add_argument("--oneway-edge-weight", type=float, default=1.0)
    parser.add_argument(
        "--distance-quantile",
        type=float,
        default=1.0,
        help="Per-split distance cutoff quantile in (0, 1].",
    )
    parser.add_argument("--min-neighbors", type=int, default=1)
    parser.add_argument(
        "--cross-device-quota",
        type=int,
        default=0,
        help="Prefer this many cross-device edges at the front of each row.",
    )
    parser.add_argument("--grid-points", type=int, default=64)
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument(
        "--compute-device",
        choices=["cpu", "cuda", "auto"],
        default="cpu",
        help="Device used for pairwise prior distances; cpu preserves the historical behavior.",
    )
    parser.add_argument("--seed", type=int, required=True)

    parser.add_argument(
        "--missing-field-policy", choices=["error", "warn", "ignore"], default="error"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    compute_device = resolve_compute_device(args.compute_device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    records = dataset_records_from_manifest(args.data_root)
    params = load_parameter_rows(args.parameter_csv)
    rows = match_parameter_rows(records, params)
    for record in records:
        record["archive_path"] = export_archive_id(str(record["archive_path"]))
    parameter_field_audit = audit_parameter_fields(rows)
    enforce_parameter_audit(parameter_field_audit, args.missing_field_policy)
    split = load_split(args.split_file, len(records))
    features, meta = compute_features(rows, args.grid_points)
    weights = full_operator_weights()
    topk = build_topk_graph(
        features,
        meta,
        split,
        weights,
        args.top_k,
        args.tau_op,
        args.chunk_size,
        search_top_k=args.search_top_k,
        mutual_edge_weight=args.mutual_edge_weight,
        oneway_edge_weight=args.oneway_edge_weight,
        distance_quantile=args.distance_quantile,
        min_neighbors=args.min_neighbors,
        cross_device_quota=args.cross_device_quota,
        compute_device=compute_device,
    )
    payload = {
        "version": 2,
        "variant": args.variant,
        "top_k": args.top_k,
        "tau_op": args.tau_op,
        "grid_points": args.grid_points,
        "compute_device": str(compute_device),
        "weights": weights,
        "records": records,
        "sample_metadata": meta,
        "parameter_field_audit": parameter_field_audit,
        "feature_names": list(features),
        "features": {
            key: torch.from_numpy(value.astype(np.float32, copy=False))
            for key, value in features.items()
        },
        "split": split,
        "neighbor_indices": torch.from_numpy(
            topk["indices"].astype(np.int64, copy=False)
        ),
        "neighbor_distances": torch.from_numpy(
            topk["distances"].astype(np.float32, copy=False)
        ),
        "neighbor_weights": torch.from_numpy(
            topk["weights"].astype(np.float32, copy=False)
        ),
        "neighbor_confidence": torch.from_numpy(
            topk["confidence"].astype(np.float32, copy=False)
        ),
        "neighbor_is_mutual": torch.from_numpy(
            topk["is_mutual"].astype(np.bool_, copy=False)
        ),
        "neighbor_is_cross_device": torch.from_numpy(
            topk["is_cross_device"].astype(np.bool_, copy=False)
        ),
        "robust_graph_config": topk["config"],
        "build_summary": topk["summary"],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output)
    write_json(args.output.with_suffix(".summary.json"), serializable_summary(payload))
    print(f"saved_operator_prior={args.output}")
    print(json.dumps(payload["build_summary"], indent=2, sort_keys=True))


def dataset_records_from_manifest(data_root: Path) -> list[dict[str, Any]]:
    manifest = data_root / "manifest.jsonl"
    if not manifest.exists():
        raise FileNotFoundError(f"Expected precomputed manifest at {manifest}")
    records: list[dict[str, Any]] = []
    with manifest.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            entry = json.loads(line)
            for bias_index in entry["bias_indices"]:
                records.append(
                    {
                        "archive_path": entry["archive_path"],
                        "source_npz": archive_name(entry["archive_path"]),
                        "bias_index": int(bias_index),
                        "source_id": entry.get("source_id"),
                        "shard_path": entry.get("shard_path"),
                    }
                )
    return records


def load_parameter_rows(path: Path) -> dict[tuple[str, int], dict[str, str]]:
    out: dict[tuple[str, int], dict[str, str]] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            try:
                key = (row["source_path"], int(row["config_index"]))
            except (KeyError, TypeError, ValueError):
                continue
            out[key] = row
    return out


def match_parameter_rows(
    records: list[dict[str, Any]], params: dict[tuple[str, int], dict[str, str]]
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    missing: list[tuple[str, int]] = []
    by_filename: dict[tuple[str, int], list[dict[str, str]]] = {}
    for (path, bias), row in params.items():
        by_filename.setdefault((archive_name(path), bias), []).append(row)
    archive_counts: dict[str, set[str]] = {}
    for record in records:
        path = str(record["archive_path"])
        archive_counts.setdefault(archive_name(path), set()).add(path)
    for record in records:
        key = (str(record["archive_path"]), int(record["bias_index"]))
        row = params.get(key)
        filename = archive_name(key[0])
        if row is None:
            candidates = by_filename.get((filename, key[1]), [])
            if len(candidates) == 1 and len(archive_counts[filename]) == 1:
                row = candidates[0]
        if row is None:
            missing.append(key)
        else:
            rows.append(
                {
                    **row,
                    "source_path": export_archive_id(key[0]),
                    "source_npz": filename,
                }
            )
    if missing:
        sample = "\n".join(f"{path} bias={bias}" for path, bias in missing[:10])
        raise RuntimeError(
            f"Missing parameter rows for {len(missing)} records. First missing:\n{sample}"
        )
    return rows


def audit_parameter_fields(rows: list[dict[str, str]]) -> dict[str, Any]:
    fields: dict[str, dict[str, Any]] = {}
    for key in AUDITED_FLOAT_FIELDS:
        missing = 0
        invalid = 0
        for row in rows:
            value = row.get(key)
            if is_missing_value(value):
                missing += 1
            elif not is_valid_float(value):
                invalid += 1
        fields[key] = {
            "missing": missing,
            "invalid": invalid,
            "missing_fraction": missing / max(len(rows), 1),
            "invalid_fraction": invalid / max(len(rows), 1),
        }
    groups: dict[str, dict[str, Any]] = {}
    for name, keys in CRITICAL_FLOAT_GROUPS.items():
        bad_indices = [
            idx
            for idx, row in enumerate(rows)
            if not any(is_valid_float(row.get(key)) for key in keys)
        ]
        groups[name] = {
            "fields": list(keys),
            "missing_rows": len(bad_indices),
            "missing_fraction": len(bad_indices) / max(len(rows), 1),
            "first_bad_indices": bad_indices[:10],
        }
    return {
        "row_count": len(rows),
        "field_stats": fields,
        "critical_groups": groups,
    }


def enforce_parameter_audit(audit: dict[str, Any], policy: str) -> None:
    bad = {
        name: item
        for name, item in audit["critical_groups"].items()
        if int(item.get("missing_rows", 0)) > 0
    }
    if not bad or policy == "ignore":
        return
    lines = [
        f"{name}: missing_rows={item['missing_rows']} fields={','.join(item['fields'])} first_bad_indices={item['first_bad_indices']}"
        for name, item in sorted(bad.items())
    ]
    message = "Critical parameter fields are missing or invalid:\n" + "\n".join(
        lines[:20]
    )
    if policy == "error":
        raise RuntimeError(message)
    print("warning: " + message, file=sys.stderr)


def is_missing_value(value: Any) -> bool:
    return value in (None, "", "None", "none", "NULL", "null")


def is_valid_float(value: Any) -> bool:
    if is_missing_value(value):
        return False
    try:
        out = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(out)


def load_split(path: Path | None, n: int) -> dict[str, list[int]]:
    if path is None:
        return {"train": list(range(n)), "val": [], "test": []}
    raw = json.loads(path.read_text(encoding="utf-8"))
    split = {key: [int(i) for i in values] for key, values in raw.items()}
    seen = set()
    for values in split.values():
        seen.update(values)
    missing = set(range(n)) - seen
    if missing:
        split.setdefault("unspecified", []).extend(sorted(missing))
    return split


def compute_features(
    rows: list[dict[str, str]], n_grid: int
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    ec_abs = []
    ec_shape = []
    ec_norm = []
    action = []
    barrier = []
    h_operator = []
    window = []
    basic = []
    meta: list[dict[str, Any]] = []
    u_grid = np.linspace(0.0, 1.0, n_grid, dtype=np.float64)
    for row in rows:
        length = max(
            get_float(
                row, "channel_length_A", get_float(row, "Lg_A_assuming_nm", 10.0)
            ),
            1.0,
        )
        z = u_grid * length
        profile = build_ec_profile(row, z, length)
        mean = float(profile.mean())
        std = float(profile.std())
        centered = profile - mean
        mass = max(get_float(row, "me", 1.0), 1.0e-4)
        hopping = get_float(row, "hopping_eV", math.nan)
        if not math.isfinite(hopping) or hopping <= 0.0:
            dz = max(length / max(n_grid - 1, 1), 1.0e-6)
            hopping = HBAR2_OVER_2M0_EV_A2 / (mass * dz * dz)
        gate_mask = mask_range(
            z,
            get_float(row, "gate_start_A", 0.25 * length),
            get_float(row, "gate_end_A", 0.75 * length),
        )
        source_mask = z <= get_float(row, "source_doping_end_A", 0.15 * length)
        drain_mask = z >= get_float(row, "drain_doping_start_A", 0.85 * length)
        channel_mask = ~(source_mask | drain_mask)
        if not channel_mask.any():
            channel_mask = np.ones_like(source_mask)
        ec_top = float(profile[gate_mask].max() if gate_mask.any() else profile.max())
        ec_source = float(
            profile[source_mask].mean()
            if source_mask.any()
            else profile[: max(1, n_grid // 10)].mean()
        )
        ec_drain = float(
            profile[drain_mask].mean()
            if drain_mask.any()
            else profile[-max(1, n_grid // 10) :].mean()
        )
        vds = abs(get_float(row, "Vd_V", 0.0))
        mu_s = 0.5 * vds
        mu_d = -0.5 * vds
        mu_center = 0.0
        barrier_height = ec_top - min(ec_source, ec_drain)
        barrier_width = float(np.mean(profile > (mu_center + 0.05)))
        barrier_center = float(u_grid[int(np.argmax(profile))])
        barrier_asym = float(
            profile[: n_grid // 2].mean() - profile[n_grid // 2 :].mean()
        )
        field_slope = vds / length
        source_ratio = get_float(row, "source_doping_end_A", 0.15 * length) / length
        drain_ratio = (
            length - get_float(row, "drain_doping_start_A", 0.85 * length)
        ) / length
        gate_ratio = (
            get_float(row, "gate_end_A", 0.75 * length)
            - get_float(row, "gate_start_A", 0.25 * length)
        ) / length
        offsets = np.asarray([0.05, 0.10, 0.20, 0.40, 0.80], dtype=np.float64)
        dz_eff = length / max(n_grid - 1, 1)
        actions = []
        for offset in offsets:
            energy = ec_top - offset
            actions.append(
                float(
                    np.sum(np.sqrt(mass * np.maximum(profile - energy, 0.0))) * dz_eff
                )
            )
        onsite = profile + 2.0 * hopping
        egap = max(get_float(row, "Egap_eV", 1.0), 1.0e-3)
        ec_abs.append(profile.astype(np.float32))
        ec_shape.append(centered.astype(np.float32))
        ec_norm.append((centered / (std + EPS)).astype(np.float32))
        action.append(np.asarray(actions, dtype=np.float32))
        barrier.append(
            np.asarray(
                [
                    ec_top,
                    ec_top - mu_s,
                    ec_top - mu_d,
                    barrier_height,
                    barrier_width,
                    barrier_center,
                    barrier_asym,
                    field_slope,
                    gate_ratio,
                    source_ratio,
                    drain_ratio,
                ],
                dtype=np.float32,
            )
        )
        h_operator.append(
            np.asarray(
                [
                    math.log(max(hopping, 1.0e-12)),
                    4.0 * hopping,
                    float(onsite.mean()),
                    float(onsite.std()),
                    float(onsite.max()),
                    float(onsite.min()),
                    barrier_height / max(hopping, 1.0e-6),
                    float(np.mean(actions)) / math.sqrt(max(hopping, 1.0e-6)),
                ],
                dtype=np.float32,
            )
        )
        window.append(
            np.asarray(
                [
                    mu_s - ec_top,
                    mu_d - ec_top,
                    mu_center - ec_top,
                    vds / egap,
                    (ec_top - mu_s) / egap,
                    (ec_top - mu_d) / egap,
                ],
                dtype=np.float32,
            )
        )
        basic.append(
            np.asarray(
                [
                    get_float(row, "Lg_file_value", 0.0),
                    get_float(row, "EOT_file_value", 0.0),
                    math.log10(max(get_float(row, "Nd_cm3", 1.0), 1.0)),
                    get_float(row, "Vg_V", 0.0),
                    get_float(row, "Vd_V", 0.0),
                    get_float(row, "gate_coupling_alpha", 0.0),
                    get_float(row, "doping_shift_eV", 0.0),
                ],
                dtype=np.float32,
            )
        )
        nd_cm3 = get_float(row, "Nd_cm3", 1.0)
        meta.append(
            {
                "source_path": row.get("source_path"),
                "source_npz": row.get("source_npz"),
                "config_index": int(float(row.get("config_index", 0))),
                "batch_id": row.get("batch_id"),
                "material": row.get("material"),
                "material_family": row.get("material_family") or row.get("material"),
                "material_param_key": row.get("material_param_key")
                or row.get("material"),
                "branch_model": row.get("branch_model") or "electron_only",
                "include_hole_branch": str(row.get("include_hole_branch")).lower()
                == "true",
                "parameter_confidence": row.get("parameter_confidence") or "unknown",
                "Nd_token": row.get("Nd_token"),
                "Nd_cm3": nd_cm3,
                "Nd_log10": math.log10(max(nd_cm3, 1.0)),
                "Vg_V": get_float(row, "Vg_V", 0.0),
                "Vd_V": get_float(row, "Vd_V", 0.0),
                "profile_min_eV": float(profile.min()),
                "profile_max_eV": float(profile.max()),
            }
        )
    features = {
        "ec_abs": np.vstack(ec_abs),
        "ec_shape": np.vstack(ec_shape),
        "ec_norm": np.vstack(ec_norm),
        "action": np.vstack(action),
        "barrier": np.vstack(barrier),
        "h_operator": np.vstack(h_operator),
        "window": np.vstack(window),
        "basic": np.vstack(basic),
    }
    return features, meta


def build_ec_profile(row: dict[str, str], z: np.ndarray, length: float) -> np.ndarray:
    ec0 = get_float(row, "effective_Ec0_eV", get_float(row, "Ec0_eV", 0.3))
    v_g = get_float(row, "Vg_V", 0.0)
    v_d = get_float(row, "Vd_V", 0.0)
    alpha = get_float(row, "gate_coupling_alpha", 1.0)
    doping_shift = get_float(row, "doping_shift_eV", 0.0)
    profile = np.full_like(z, ec0, dtype=np.float64)
    profile[
        mask_range(
            z,
            get_float(row, "gate_start_A", 0.25 * length),
            get_float(row, "gate_end_A", 0.75 * length),
        )
    ] -= alpha * v_g
    profile += 0.5 * v_d - v_d * (z / max(length, 1.0e-6))
    profile[z <= get_float(row, "source_doping_end_A", 0.15 * length)] -= doping_shift
    profile[z >= get_float(row, "drain_doping_start_A", 0.85 * length)] -= doping_shift
    return profile


def mask_range(z: np.ndarray, start: float, end: float) -> np.ndarray:
    lo = min(start, end)
    hi = max(start, end)
    return (z >= lo) & (z <= hi)


def get_float(row: dict[str, str], key: str, default: float) -> float:
    value = row.get(key)
    if value in (None, "", "None", "null"):
        return default
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def full_operator_weights() -> dict[str, float]:
    return {
        "ec_abs": 0.80,
        "ec_shape": 0.45,
        "action": 1.00,
        "h_operator": 0.70,
        "barrier": 0.60,
        "window": 0.20,
        "basic": 0.10,
        "contact": 0.40,
        "mode": 0.30,
    }


def build_topk_graph(
    features: dict[str, np.ndarray],
    meta: list[dict[str, Any]],
    split: dict[str, list[int]],
    weights: dict[str, float],
    top_k: int,
    tau_op: float,
    chunk_size: int,
    *,
    search_top_k: int = 0,
    mutual_edge_weight: float = 1.0,
    oneway_edge_weight: float = 1.0,
    distance_quantile: float = 1.0,
    min_neighbors: int = 1,
    cross_device_quota: int = 0,
    compute_device: torch.device | str = "cpu",
) -> dict[str, Any]:
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    if not 0.0 < float(distance_quantile) <= 1.0:
        raise ValueError("distance_quantile must be in (0, 1]")
    if min(mutual_edge_weight, oneway_edge_weight) < 0.0:
        raise ValueError("mutual and one-way edge weights must be non-negative")
    n = len(meta)
    search_k = max(top_k, int(search_top_k) if int(search_top_k) > 0 else top_k)
    min_neighbors = max(0, min(int(min_neighbors), top_k))
    cross_device_quota = max(0, min(int(cross_device_quota), top_k))
    split_name = np.full((n,), "train", dtype=object)
    for name, indices in split.items():
        for idx in indices:
            if 0 <= idx < n:
                split_name[idx] = name
    stats_indices = np.asarray(split.get("train") or list(range(n)), dtype=np.int64)
    standardized = {
        name: standardize_block(value, stats_indices)
        for name, value in features.items()
    }
    device = torch.device(compute_device)
    tensors = {
        name: torch.from_numpy(value.astype(np.float32, copy=False)).to(device)
        for name, value in standardized.items()
    }
    category = {
        name: value.to(device) for name, value in make_category_arrays(meta).items()
    }
    raw_indices = np.full((n, search_k), -1, dtype=np.int64)
    raw_distances = np.full((n, search_k), np.inf, dtype=np.float32)
    summary: dict[str, Any] = {
        "num_samples": n,
        "split_counts": {},
        "top_k": top_k,
        "search_top_k": search_k,
        "distance_thresholds": {},
    }
    for name in sorted(set(split_name.tolist())):
        query_indices = np.where(split_name == name)[0]
        candidate_indices = query_indices
        if len(query_indices) <= 1:
            continue
        summary["split_counts"][name] = int(len(query_indices))
        cand_t = torch.from_numpy(candidate_indices.astype(np.int64)).to(device)
        for start in range(0, len(query_indices), chunk_size):
            query = query_indices[start : start + chunk_size]
            query_t = torch.from_numpy(query.astype(np.int64)).to(device)
            dist = operator_distance_matrix(query_t, cand_t, tensors, category, weights)
            same = query_t[:, None] == cand_t[None, :]
            dist = dist.masked_fill(same, float("inf"))
            k_eff = min(search_k, max(1, len(candidate_indices) - 1))
            values, positions = torch.topk(dist, k=k_eff, largest=False, dim=1)
            ids = cand_t.index_select(0, positions.reshape(-1)).reshape(positions.shape)
            raw_indices[query, :k_eff] = ids.cpu().numpy()
            raw_distances[query, :k_eff] = values.cpu().numpy().astype(np.float32)

    raw_sets = [set(int(idx) for idx in row if int(idx) >= 0) for row in raw_indices]
    device_keys = np.asarray([device_key(item) for item in meta], dtype=object)
    neighbor_indices = np.full((n, top_k), -1, dtype=np.int64)
    neighbor_distances = np.full((n, top_k), np.inf, dtype=np.float32)
    is_mutual = np.zeros((n, top_k), dtype=np.bool_)
    is_cross_device = np.zeros((n, top_k), dtype=np.bool_)
    confidence_arr = np.zeros((n, top_k), dtype=np.float32)
    parameter_confidence = np.asarray(
        [confidence_weight(item.get("parameter_confidence")) for item in meta],
        dtype=np.float32,
    )

    for name in sorted(set(split_name.tolist())):
        rows = np.where(split_name == name)[0]
        finite = raw_distances[rows][np.isfinite(raw_distances[rows])]
        threshold = (
            float(np.quantile(finite, distance_quantile))
            if finite.size
            else float("inf")
        )
        summary["distance_thresholds"][name] = threshold
        for row in rows:
            valid_positions = [
                pos
                for pos, (idx, distance) in enumerate(
                    zip(raw_indices[row], raw_distances[row], strict=True)
                )
                if int(idx) >= 0 and math.isfinite(float(distance))
            ]
            eligible = [
                pos
                for pos in valid_positions
                if float(raw_distances[row, pos]) <= threshold
            ]
            for pos in valid_positions[:min_neighbors]:
                if pos not in eligible:
                    eligible.append(pos)
            eligible.sort(key=lambda pos: float(raw_distances[row, pos]))
            cross_positions = [
                pos
                for pos in eligible
                if device_keys[int(raw_indices[row, pos])] != device_keys[row]
            ]
            selected: list[int] = []
            for pos in cross_positions[:cross_device_quota]:
                selected.append(pos)
            for pos in eligible:
                if pos not in selected:
                    selected.append(pos)
                if len(selected) >= top_k:
                    break
            for out_pos, raw_pos in enumerate(selected[:top_k]):
                idx = int(raw_indices[row, raw_pos])
                mutual = row in raw_sets[idx]
                cross_device = device_keys[idx] != device_keys[row]
                pair_confidence = min(
                    float(parameter_confidence[row]), float(parameter_confidence[idx])
                )
                direction_weight = float(
                    mutual_edge_weight if mutual else oneway_edge_weight
                )
                neighbor_indices[row, out_pos] = idx
                neighbor_distances[row, out_pos] = float(raw_distances[row, raw_pos])
                is_mutual[row, out_pos] = mutual
                is_cross_device[row, out_pos] = cross_device
                confidence_arr[row, out_pos] = pair_confidence * direction_weight

    weights_arr = np.exp(-neighbor_distances / max(tau_op, 1.0e-6))
    weights_arr[~np.isfinite(neighbor_distances)] = 0.0
    weights_arr *= confidence_arr
    valid_mask = neighbor_indices >= 0
    degrees = valid_mask.sum(axis=1)
    summary["valid_edges"] = int(np.sum(neighbor_indices >= 0))
    summary["mean_degree"] = float(degrees.mean()) if degrees.size else 0.0
    summary["min_degree"] = int(degrees.min()) if degrees.size else 0
    summary["isolated_samples"] = int(np.sum(degrees == 0))
    summary["mean_edge_weight"] = (
        float(weights_arr[valid_mask].mean()) if summary["valid_edges"] else 0.0
    )
    summary["mean_edge_confidence"] = (
        float(confidence_arr[valid_mask].mean()) if summary["valid_edges"] else 0.0
    )
    summary["mutual_edge_fraction"] = (
        float(is_mutual[valid_mask].mean()) if summary["valid_edges"] else 0.0
    )
    summary["cross_device_edge_fraction"] = (
        float(is_cross_device[valid_mask].mean()) if summary["valid_edges"] else 0.0
    )
    return {
        "indices": neighbor_indices,
        "distances": neighbor_distances,
        "weights": weights_arr,
        "confidence": confidence_arr,
        "is_mutual": is_mutual,
        "is_cross_device": is_cross_device,
        "summary": summary,
        "config": {
            "search_top_k": search_k,
            "mutual_edge_weight": float(mutual_edge_weight),
            "oneway_edge_weight": float(oneway_edge_weight),
            "distance_quantile": float(distance_quantile),
            "min_neighbors": min_neighbors,
            "cross_device_quota": cross_device_quota,
            "compute_device": str(device),
        },
    }


def device_key(item: dict[str, Any]) -> str:
    return str(
        item.get("source_path") or item.get("source_npz") or item.get("batch_id") or ""
    )


def standardize_block(value: np.ndarray, stats_indices: np.ndarray) -> np.ndarray:
    x = np.asarray(value, dtype=np.float32)
    ref = x[stats_indices] if stats_indices.size else x
    mean = np.nanmean(ref, axis=0, keepdims=True)
    std = np.nanstd(ref, axis=0, keepdims=True)
    std = np.where(std < 1.0e-6, 1.0, std)
    out = (np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0) - mean) / std
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def make_category_arrays(meta: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    def ids(key: str) -> torch.Tensor:
        values = [str(item.get(key) or "") for item in meta]
        vocab = {value: idx for idx, value in enumerate(sorted(set(values)))}
        return torch.tensor([vocab[value] for value in values], dtype=torch.long)

    hole = torch.tensor(
        [1 if item.get("include_hole_branch") else 0 for item in meta], dtype=torch.long
    )
    conf = torch.tensor(
        [confidence_weight(item.get("parameter_confidence")) for item in meta],
        dtype=torch.float32,
    )
    nd_values = [nd_contact_value(item) for item in meta]
    return {
        "material_family": ids("material_family"),
        "material": ids("material"),
        "branch_model": ids("branch_model"),
        "hole": hole,
        "confidence": conf,
        "nd": torch.tensor(nd_values, dtype=torch.float32),
    }


def nd_contact_value(item: dict[str, Any]) -> float:
    for key in ("Nd_log10",):
        value = item.get(key)
        if is_valid_float(value):
            return float(value)
    value = item.get("Nd_cm3")
    if is_valid_float(value) and float(value) > 0.0:
        return math.log10(float(value))
    token = str(item.get("Nd_token") or "").strip()
    if token and is_valid_float(token):
        parsed = float(token)
        if parsed > 0.0:
            return math.log10(parsed) if parsed > 100.0 else parsed
    return 0.0


def confidence_weight(value: Any) -> float:
    key = str(value or "").lower()
    if key == "high":
        return 1.0
    if key == "medium":
        return 0.9
    if key == "low":
        return 0.7
    return 0.8


def operator_distance_matrix(
    query: torch.Tensor,
    candidate: torch.Tensor,
    features: dict[str, torch.Tensor],
    category: dict[str, torch.Tensor],
    weights: dict[str, float],
) -> torch.Tensor:
    out = torch.zeros(
        (query.numel(), candidate.numel()), dtype=torch.float32, device=query.device
    )
    for name in (
        "ec_abs",
        "ec_shape",
        "action",
        "h_operator",
        "barrier",
        "window",
        "basic",
    ):
        weight = float(weights.get(name, 0.0))
        if weight == 0.0:
            continue
        block = features[name]
        out += weight * mean_sqdist(
            block.index_select(0, query), block.index_select(0, candidate)
        )
    contact_weight = float(weights.get("contact", 0.0))
    if contact_weight:
        fam = category["material_family"]
        material = category["material"]
        branch = category["branch_model"]
        nd = category["nd"]
        contact = (
            0.35
            * (
                fam.index_select(0, query)[:, None]
                != fam.index_select(0, candidate)[None, :]
            ).float()
        )
        contact += (
            0.15
            * (
                material.index_select(0, query)[:, None]
                != material.index_select(0, candidate)[None, :]
            ).float()
        )
        contact += (
            0.20
            * (
                branch.index_select(0, query)[:, None]
                != branch.index_select(0, candidate)[None, :]
            ).float()
        )
        contact += 0.05 * torch.abs(
            nd.index_select(0, query)[:, None] - nd.index_select(0, candidate)[None, :]
        )
        out += contact_weight * contact
    mode_weight = float(weights.get("mode", 0.0))
    if mode_weight:
        hole = category["hole"]
        out += (
            mode_weight
            * (
                hole.index_select(0, query)[:, None]
                != hole.index_select(0, candidate)[None, :]
            ).float()
        )
    return out.clamp_min(0.0)


def mean_sqdist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    dim = max(1, a.shape[1])
    a2 = torch.sum(a * a, dim=1, keepdim=True)
    b2 = torch.sum(b * b, dim=1, keepdim=True).T
    return (a2 + b2 - 2.0 * (a @ b.T)).clamp_min(0.0) / float(dim)


def resolve_compute_device(value: str | torch.device) -> torch.device:
    if isinstance(value, torch.device):
        device = value
    elif str(value) == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(str(value))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--compute-device cuda requested, but CUDA is unavailable")
    return device


def serializable_summary(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "version": payload["version"],
        "data_root": payload["data_root"],
        "parameter_csv": payload["parameter_csv"],
        "variant": payload["variant"],
        "top_k": payload["top_k"],
        "tau_op": payload["tau_op"],
        "grid_points": payload["grid_points"],
        "compute_device": payload.get("compute_device", "cpu"),
        "weights": payload["weights"],
        "robust_graph_config": payload.get("robust_graph_config"),
        "parameter_field_audit": payload.get("parameter_field_audit"),
        "build_summary": payload["build_summary"],
    }


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
