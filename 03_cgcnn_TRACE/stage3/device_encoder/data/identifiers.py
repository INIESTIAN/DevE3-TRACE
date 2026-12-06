"""Stable dataset identifiers for exported artifacts."""

from hashlib import sha256
from pathlib import PurePosixPath, PureWindowsPath
import re


def archive_name(value: str) -> str:
    return value.replace("\\", "/").rsplit("/", 1)[-1]


def export_archive_id(value: str) -> str:
    path = value.replace("\\", "/")
    if (
        PureWindowsPath(value).drive
        or path.startswith("/")
        or ".." in PurePosixPath(path).parts
    ):
        # Preserve identity across configurations without publishing the source path.
        digest = sha256(path.encode("utf-8")).hexdigest()[:16]
        return f"{digest}/{archive_name(path)}"
    if len(PurePosixPath(path).parts) > 2:
        digest = sha256(path.encode("utf-8")).hexdigest()[:16]
        return f"{digest}/{archive_name(path)}"
    return path


def portable_archive_id(source_id: str, archive: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", source_id) or source_id in {".", ".."}:
        raise ValueError(
            "Use a simple source ID containing letters, digits, dots, hyphens or underscores."
        )
    return f"{source_id}/{archive_name(archive)}"


def public_prediction_metadata(metadata: dict) -> dict:
    public = {
        k: metadata[k]
        for k in ("bias_index", "v_gs", "v_ds", "material")
        if k in metadata
    }
    archive_path = metadata.get("archive_path")
    if archive_path:
        public["archive_path"] = export_archive_id(str(archive_path))
    return public
