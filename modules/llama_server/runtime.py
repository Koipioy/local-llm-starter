"""Resolve llama-server model paths and CLI args from environment (host + Docker)."""

from __future__ import annotations

import os
import re
import sys


def _parse_bool_env(value: str) -> bool | None:
    v = value.strip().lower()
    if v in ("1", "true", "yes", "on"):
        return True
    if v in ("0", "false", "no", "off"):
        return False
    return None


def resolve_model_path(raw: str, *, models_root: str = "/models") -> str:
    """Return absolute model path inside models_root or as given."""
    stripped = raw.strip()
    path = os.path.abspath(os.path.expanduser(stripped))
    if os.path.isfile(path):
        return path
    rel = stripped.replace("\\", "/").lstrip("/")
    joined = os.path.join(models_root, rel)
    if os.path.isfile(joined):
        return os.path.abspath(joined)
    index_joined = os.path.join(models_root, ".local-llm-index", rel.replace("/", os.sep))
    if os.path.isfile(index_joined):
        return os.path.abspath(index_joined)
    candidate = os.path.join(models_root, os.path.basename(stripped))
    if os.path.isfile(candidate):
        return os.path.abspath(candidate)
    return path


def _mmproj_env_keys(*, port_env: str = "LLAMA_PORT") -> tuple[str, ...]:
    port = os.environ.get(port_env, "8080").strip() or "8080"
    if port == "8081":
        return ("BROWSER_USE_MMPROJ", "LLAMA_MMPROJ")
    return ("LLAMA_MMPROJ", "BROWSER_USE_MMPROJ")


def rank_mmproj_candidates(model_path: str, candidates: list[str]) -> list[str]:
    """Prefer mmproj files whose names match the text model over generic projectors."""
    base = os.path.splitext(os.path.basename(model_path))[0].lower()
    tokens = [t for t in re.split(r"[-_+.]", base) if len(t) > 2]

    def score(path: str) -> tuple[int, str]:
        name = os.path.basename(path).lower()
        points = 0
        if base in name:
            points += 100
        for token in tokens:
            if token in name:
                points += 10
        generic = {
            "mmproj-f32.gguf",
            "mmproj-f16.gguf",
            "mmproj-model-f16.gguf",
        }
        if name in generic:
            points -= 80
        elif name.startswith("mmproj") and base not in name and not any(t in name for t in tokens):
            points -= 40
        return (-points, name)

    return sorted(candidates, key=score)


def find_mmproj(
    model_path: str,
    *,
    port_env: str = "LLAMA_PORT",
    models_root: str | None = None,
) -> str | None:
    """Return mmproj path from env or auto-detect next to the model file."""
    env_root = (models_root or os.environ.get("LLAMA_MODELS_ROOT", "/models")).rstrip(os.sep) or "/models"
    model_dir = os.path.dirname(model_path)
    for env_key in _mmproj_env_keys(port_env=port_env):
        env_mmproj = os.environ.get(env_key, "").strip()
        if env_mmproj:
            for root in (env_root, model_dir):
                path = resolve_model_path(env_mmproj, models_root=root)
                if os.path.isfile(path):
                    return path
            return None

    directory = model_dir
    if not os.path.isdir(directory):
        return None

    base = os.path.splitext(os.path.basename(model_path))[0]
    for pref in ("mmproj-model-f16.gguf", "mmproj-f16.gguf"):
        path = os.path.join(directory, pref)
        if os.path.isfile(path):
            return path

    candidates: list[str] = []
    for name in sorted(os.listdir(directory)):
        if not name.lower().endswith(".gguf"):
            continue
        lower = name.lower()
        if "mmproj" not in lower and "vision" not in lower and "clip" not in lower:
            continue
        if base in name or "mmproj" in lower:
            candidates.append(os.path.join(directory, name))

    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]
    return rank_mmproj_candidates(model_path, candidates)[0]


def vision_enabled(env_key: str = "LLAMA_VISION", *, default: bool = False) -> bool:
    raw = os.environ.get(env_key, "").strip()
    parsed = _parse_bool_env(raw) if raw else None
    if parsed is not None:
        return parsed
    return default


def _normalize_spec_type(value: str) -> str:
    lower = value.lower().strip()
    if lower in ("0", "false", "no", "off", "n", "none", ""):
        return ""
    if lower in ("1", "true", "yes", "on", "y", "draft-mtp", "mtp"):
        return "draft-mtp"
    return value


def _draft_model_argv(*, browser: bool = False, models_root: str = "/models") -> list[str]:
    if browser:
        raw = os.environ.get("BROWSER_USE_LLAMA_MODEL_DRAFT", "").strip()
        if not raw:
            raw = os.environ.get("LLAMA_MODEL_DRAFT", "").strip()
    else:
        raw = os.environ.get("LLAMA_MODEL_DRAFT", "").strip()
    if not raw:
        return []
    draft_path = resolve_model_path(raw, models_root=models_root)
    if os.path.isfile(draft_path):
        return ["--model-draft", draft_path]
    return []


def server_extra_args(*, browser: bool = False) -> list[str]:
    """Build extra llama-server CLI args from LLAMA_* or BROWSER_USE_LLAMA_* env vars."""
    extra: list[str] = []

    def _fb(primary: str, fallback: str, default: str = "") -> str:
        raw = os.environ.get(primary, "").strip()
        if raw:
            return raw
        return os.environ.get(fallback, "").strip() or default

    if browser:
        ctx = _fb("BROWSER_USE_LLAMA_CTX_SIZE", "LLAMA_CTX_SIZE")
        ngl = _fb("BROWSER_USE_LLAMA_NGL", "LLAMA_NGL")
        spec_raw = _fb("BROWSER_USE_LLAMA_SPEC_TYPE", "LLAMA_SPEC_TYPE", "1")
        draft = _fb("BROWSER_USE_LLAMA_SPEC_DRAFT_N_MAX", "LLAMA_SPEC_DRAFT_N_MAX", "1")
        np_val = _fb("BROWSER_USE_LLAMA_NP", "LLAMA_NP", "1")
        batch = _fb("BROWSER_USE_LLAMA_BATCH_SIZE", "LLAMA_BATCH_SIZE")
    else:
        ctx = os.environ.get("LLAMA_CTX_SIZE", "").strip()
        ngl = os.environ.get("LLAMA_NGL", "").strip()
        spec_raw = os.environ.get("LLAMA_SPEC_TYPE", "1")
        draft = os.environ.get("LLAMA_SPEC_DRAFT_N_MAX", "").strip()
        np_val = os.environ.get("LLAMA_NP", "").strip() or os.environ.get("LLAMA_PARALLEL", "").strip()
        batch = os.environ.get("LLAMA_BATCH_SIZE", "").strip()

    if ctx:
        extra.extend(["--ctx-size", ctx])
    if batch:
        extra.extend(["--batch-size", batch])
    if ngl:
        extra.extend(["-ngl", ngl])
    spec = _normalize_spec_type(spec_raw)
    if spec:
        extra.extend(["--spec-type", spec])
    if draft:
        extra.extend(["--spec-draft-n-max", draft])
    if np_val:
        extra.extend(["-np", np_val])

    slot_path = os.environ.get("LLAMA_SLOT_SAVE_PATH", "").strip()
    if slot_path:
        extra.extend(["--slot-save-path", slot_path])
    sps = os.environ.get("LLAMA_SLOT_PROMPT_SIMILARITY", "").strip()
    if sps:
        extra.extend(["-sps", sps])

    extra.append("--metrics")
    extra.append("--jinja")

    return extra


def _same_browser_model_values() -> frozenset[str]:
    return frozenset({"same", "flow", "default", "0"})


def dual_llama_mode() -> bool:
    """True when a separate vision model runs on :8081."""
    browser = os.environ.get("BROWSER_USE_LLAMA_MODEL", "same").strip().lower()
    return browser not in _same_browser_model_values() and bool(browser)


def build_server_argv(
    *,
    models_root: str = "/models",
    port_env: str = "LLAMA_PORT",
    model_env: str = "LLAMA_MODEL",
    vision_env: str = "LLAMA_VISION",
    vision_default: bool = False,
    browser_options: bool = False,
) -> list[str]:
    """Return llama-server argv (without the binary name)."""
    raw_model = os.environ.get(model_env, "").strip()
    if not raw_model:
        print(f"Error: {model_env} is not set.", file=sys.stderr)
        sys.exit(1)

    model_path = resolve_model_path(raw_model, models_root=models_root)
    if not os.path.isfile(model_path):
        print(f"Error: model not found: {model_path}", file=sys.stderr)
        sys.exit(1)

    port = os.environ.get(port_env, "8080").strip() or "8080"
    argv = [
        "-m",
        model_path,
    ]
    draft_argv = _draft_model_argv(browser=browser_options, models_root=models_root)
    if draft_argv:
        argv.extend(draft_argv)
    argv.extend(
        [
            "--host",
            "0.0.0.0",
            "--port",
            port,
            *server_extra_args(browser=browser_options),
        ]
    )

    if vision_enabled(vision_env, default=vision_default):
        mmproj = find_mmproj(model_path, port_env=port_env, models_root=models_root)
        if mmproj and os.path.isfile(mmproj):
            argv.extend(["--mmproj", mmproj])
        elif os.environ.get(vision_env, "").strip():
            print(
                f"Warning: {vision_env}=1 but no mmproj found for {model_path}",
                file=sys.stderr,
            )

    return argv


def build_browser_server_argv(*, models_root: str = "/models") -> list[str]:
    """Return llama-server argv for the browser vision server on :8081."""
    port = os.environ.get("BROWSER_USE_LLAMA_PORT", "8081").strip() or "8081"
    saved_port = os.environ.get("LLAMA_PORT")
    os.environ["LLAMA_PORT"] = port
    try:
        return build_server_argv(
            models_root=models_root,
            port_env="LLAMA_PORT",
            model_env="BROWSER_USE_LLAMA_MODEL",
            vision_env="BROWSER_USE_VISION",
            vision_default=True,
            browser_options=True,
        )
    finally:
        if saved_port is None:
            os.environ.pop("LLAMA_PORT", None)
        else:
            os.environ["LLAMA_PORT"] = saved_port


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Build llama-server argv from environment")
    parser.add_argument(
        "--models-root",
        default=os.environ.get("LLAMA_MODELS_ROOT", "/models"),
    )
    parser.add_argument("--port-env", default="LLAMA_PORT")
    parser.add_argument("--model-env", default="LLAMA_MODEL")
    parser.add_argument("--vision-env", default="LLAMA_VISION")
    parser.add_argument(
        "--vision-default",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--exec",
        action="store_true",
        help="Replace process with llama-server",
    )
    args = parser.parse_args()

    argv = build_server_argv(
        models_root=args.models_root,
        port_env=args.port_env,
        model_env=args.model_env,
        vision_env=args.vision_env,
        vision_default=args.vision_default,
    )

    if args.exec:
        os.execvp("llama-server", ["llama-server", *argv])

    print(" ".join(argv))


if __name__ == "__main__":
    main()
