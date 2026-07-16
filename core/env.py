"""Read and write the repo .env file."""

from __future__ import annotations

import os

from core.paths import ENV_FILE, ENV_EXAMPLE


def read_env_file(*, env_file: str | None = None) -> dict[str, str]:
    path = env_file or ENV_FILE
    values: dict[str, str] = {}
    if not os.path.isfile(path):
        return values
    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            values[key.strip()] = val.strip().strip('"').strip("'")
    return values


def write_env_key(key: str, value: str, *, env_file: str | None = None) -> None:
    path = env_file or ENV_FILE
    lines: list[str] = []
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            lines = f.readlines()
    found = False
    for i, raw in enumerate(lines):
        stripped = raw.strip()
        if stripped.startswith("#") or "=" not in stripped:
            continue
        k, _, _ = stripped.partition("=")
        if k.strip() == key:
            lines[i] = f"{key}={value}\n"
            found = True
            break
    if not found:
        if lines and not lines[-1].endswith("\n"):
            lines[-1] = lines[-1] + "\n"
        lines.append(f"{key}={value}\n")
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(lines)
    os.environ[key] = value


def write_env_keys(values: dict[str, str], *, env_file: str | None = None) -> None:
    for key, value in values.items():
        write_env_key(key, value, env_file=env_file)


def expand_path(raw: str) -> str:
    """Expand ~ and ${VAR} / $VAR in a path from .env (docker compose does this; Python must too)."""
    value = str(raw or "").strip()
    if not value:
        return value
    return os.path.abspath(os.path.expandvars(os.path.expanduser(value)))


def models_dir() -> str:
    env = read_env_file()
    raw = env.get("MODELS_DIR", "").strip() or os.environ.get("MODELS_DIR", "").strip()
    if raw:
        return expand_path(raw)
    return os.path.expanduser("~/models")
