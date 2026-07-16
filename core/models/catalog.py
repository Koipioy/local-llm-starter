"""Scan MODELS_DIR for .gguf files."""

from __future__ import annotations

import os
from typing import Any

from core.env import models_dir
from core.models.index import INDEX_DIR, iter_gguf_under, sync_model_index as _sync_model_index

_MMPROJ_HINTS = ("mmproj", "vision", "clip")


def _format_size(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    size = float(num_bytes)
    for unit in ("KB", "MB", "GB", "TB"):
        size /= 1024
        if size < 1024:
            return f"{size:.1f} {unit}"
    return f"{size:.1f} TB"


def _is_mmproj_name(name: str) -> bool:
    lower = name.lower()
    return any(h in lower for h in _MMPROJ_HINTS)


def _posix_relpath(path: str, root: str) -> str:
    rel = os.path.relpath(path, root)
    return rel.replace(os.sep, "/")


def _path_under_root(path: str, root: str) -> bool:
    root = os.path.abspath(root)
    path = os.path.abspath(path)
    return path == root or path.startswith(root + os.sep)


def _has_path_traversal(rel_path: str) -> bool:
    parts = rel_path.replace("\\", "/").split("/")
    return ".." in parts or rel_path.startswith("/")


def sync_model_index(root: str | None = None) -> dict[str, int]:
    return _sync_model_index(os.path.abspath(root or models_dir()))


def _gguf_entry(rel_path: str, abs_path: str) -> dict[str, str | int]:
    name = os.path.basename(rel_path)
    size = os.path.getsize(abs_path)
    return {
        "rel_path": rel_path,
        "name": name,
        "path": abs_path,
        "size": size,
        "size_label": _format_size(size),
    }


def list_gguf_files(*, directory: str | None = None, sync_index: bool = True) -> list[dict[str, str | int]]:
    root = os.path.abspath(directory or models_dir())
    if not os.path.isdir(root):
        return []
    if sync_index:
        _sync_model_index(root)
    return [_gguf_entry(rel, path) for rel, path in iter_gguf_under(root)]


def list_model_files(*, directory: str | None = None) -> dict[str, Any]:
    root = os.path.abspath(directory or models_dir())
    all_files = list_gguf_files(directory=root)
    models = [f for f in all_files if not _is_mmproj_name(str(f["name"]))]
    mmproj = [f for f in all_files if _is_mmproj_name(str(f["name"]))]
    return {
        "models_dir": root,
        "gguf": all_files,
        "models": models,
        "mmproj": mmproj,
    }


def resolve_gguf_under_models_dir(name: str, *, root: str | None = None) -> str | None:
    raw = name.strip()
    if not raw:
        return None
    root = os.path.abspath(root or models_dir())
    expanded = os.path.abspath(os.path.expanduser(raw))
    if os.path.isfile(expanded) and _path_under_root(expanded, root):
        return expanded

    rel = raw.replace("\\", "/").lstrip("/")
    if _has_path_traversal(rel):
        return None

    for candidate in (
        os.path.join(root, rel),
        os.path.join(root, INDEX_DIR, rel.replace("/", os.sep)),
        os.path.join(root, os.path.basename(rel)),
    ):
        if os.path.isfile(candidate):
            return os.path.abspath(candidate)
    return None


def validate_optional_gguf_basename(name: str) -> str | None:
    raw = name.strip()
    if not raw:
        return None
    return validate_gguf_basename(raw)


def validate_gguf_basename(name: str) -> str | None:
    raw = name.strip()
    if not raw:
        return "Choose a .gguf file."
    if not raw.lower().endswith(".gguf"):
        return "File must be a .gguf model."
    if _has_path_traversal(raw.replace("\\", "/")):
        return "Invalid path."

    if resolve_gguf_under_models_dir(raw) is None:
        root = os.path.abspath(models_dir())
        return f"File not found under models dir: {root}"
    return None


def gguf_basename_for_env(name: str) -> str:
    raw = name.strip()
    if not raw:
        return raw
    resolved = resolve_gguf_under_models_dir(raw)
    if resolved:
        root = os.path.abspath(models_dir())
        return _posix_relpath(resolved, root)
    rel = raw.replace("\\", "/").lstrip("/")
    if _has_path_traversal(rel):
        return os.path.basename(raw)
    return rel
