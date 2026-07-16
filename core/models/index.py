"""Rebuild .local-llm-index/ symlinks under a models directory."""

from __future__ import annotations

import os
import shutil
from collections.abc import Iterator

MODEL_EXTENSIONS = (".gguf",)
INDEX_DIR = ".local-llm-index"


def _posix_relpath(path: str, root: str) -> str:
    rel = os.path.relpath(path, root)
    return rel.replace(os.sep, "/")


def _has_path_traversal(rel_path: str) -> bool:
    parts = rel_path.replace("\\", "/").split("/")
    return ".." in parts or rel_path.startswith("/")


def iter_gguf_under(root: str) -> Iterator[tuple[str, str]]:
    root = os.path.abspath(root)
    if not os.path.isdir(root):
        return
    index_abs = os.path.join(root, INDEX_DIR)
    for dirpath, dirnames, filenames in os.walk(root, topdown=True):
        dirnames[:] = [
            d
            for d in sorted(dirnames)
            if d != INDEX_DIR and not d.startswith(".")
        ]
        if os.path.abspath(dirpath) == index_abs:
            dirnames.clear()
            continue
        for name in sorted(filenames):
            if not name.lower().endswith(MODEL_EXTENSIONS):
                continue
            abs_path = os.path.join(dirpath, name)
            if not os.path.isfile(abs_path):
                continue
            rel = _posix_relpath(abs_path, root)
            if _has_path_traversal(rel):
                continue
            yield rel, abs_path


def _models_dir_writable(root: str) -> bool:
    if not os.access(root, os.W_OK):
        return False
    probe = os.path.join(root, INDEX_DIR, ".write-probe")
    try:
        os.makedirs(os.path.dirname(probe), exist_ok=True)
        with open(probe, "w", encoding="utf-8") as f:
            f.write("")
        os.remove(probe)
        return True
    except OSError:
        return False


def sync_model_index(root: str) -> dict[str, int]:
    root = os.path.abspath(root)
    stats: dict[str, int] = {"created": 0, "removed": 0, "skipped": 0}
    if not os.path.isdir(root):
        return stats

    desired = dict(iter_gguf_under(root))
    if not _models_dir_writable(root):
        stats["skipped"] = len(desired)
        return stats

    index_root = os.path.join(root, INDEX_DIR)
    try:
        if os.path.isdir(index_root):
            shutil.rmtree(index_root)
            stats["removed"] = 1

        if not desired:
            return stats

        for rel_path, abs_path in sorted(desired.items()):
            link_abs = os.path.join(index_root, rel_path.replace("/", os.sep))
            os.makedirs(os.path.dirname(link_abs), exist_ok=True)
            link_target = os.path.relpath(abs_path, os.path.dirname(link_abs))
            os.symlink(link_target, link_abs)
            stats["created"] += 1
    except OSError:
        stats["skipped"] = len(desired)
        stats["created"] = 0
        stats["removed"] = 0

    return stats
