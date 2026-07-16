#!/usr/bin/env python3
"""Start local llama-server containers from the setup UI, .env, or a JSON agents file."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import webbrowser

from core.compose_agents import stop_all_agents
from core.env import ENV_EXAMPLE, ENV_FILE, read_env_file, write_env_key
from core.gpu import (
    build_mode_label,
    compose_up_plan,
    gpu_backend_label,
    normalize_build_mode,
    resolve_gpu_backend,
    validate_backend_available,
)
from core.models.catalog import sync_model_index
from core.paths import ROOT

from modules.launch import launch_agents_from_file


def _ensure_env_file() -> None:
    if not os.path.isfile(ENV_FILE) and os.path.isfile(ENV_EXAMPLE):
        shutil.copy(ENV_EXAMPLE, ENV_FILE)


def _docker_ok() -> bool:
    try:
        subprocess.run(
            ["docker", "info"],
            capture_output=True,
            check=True,
            timeout=30,
        )
        return True
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
        return False


def _apply_ngl_defaults(env_vals: dict[str, str], gpu_backend: str) -> None:
    if env_vals.get("LLAMA_NGL", "").strip():
        return
    write_env_key("LLAMA_NGL", "999" if gpu_backend in ("nvidia", "vulkan") else "0")


def _run_compose(*, gpu_backend: str, build_mode: str) -> None:
    for cmd in compose_up_plan(gpu_backend=gpu_backend, build_mode=build_mode):
        subprocess.run(cmd, cwd=ROOT, check=True)


def _start_from_env(*, cpu: bool, nvidia: bool, vulkan: bool, build_mode: str) -> None:
    if not _docker_ok():
        print("Docker daemon is not running. Start Docker and retry.", file=sys.stderr)
        sys.exit(1)

    _ensure_env_file()
    env_vals = read_env_file()
    if not env_vals.get("LLAMA_MODEL", "").strip():
        print("LLAMA_MODEL is not set in .env.", file=sys.stderr)
        sys.exit(1)

    try:
        gpu_backend = resolve_gpu_backend(
            cli_cpu=cpu,
            cli_nvidia=nvidia,
            cli_vulkan=vulkan,
            env=env_vals,
        )
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)

    backend_err = validate_backend_available(gpu_backend)
    if backend_err:
        print(backend_err, file=sys.stderr)
        sys.exit(1)

    _apply_ngl_defaults(env_vals, gpu_backend)
    env_vals = read_env_file()

    models_dir_path = env_vals.get("MODELS_DIR", "").strip()
    if models_dir_path:
        sync_model_index(os.path.expanduser(models_dir_path))

    print(
        f"Starting llama-server ({gpu_backend_label(gpu_backend)}, "
        f"{build_mode_label(build_mode)})…"
    )
    try:
        _run_compose(gpu_backend=gpu_backend, build_mode=build_mode)
    except subprocess.CalledProcessError:
        print("docker compose failed. Check logs: docker compose logs local-llm", file=sys.stderr)
        sys.exit(1)

    port = env_vals.get("LLAMA_PORT", "8080").strip() or "8080"
    print(f"llama-server running on http://127.0.0.1:{port}/v1/models")


def _open_setup_ui(*, no_browser: bool, port: int | None) -> None:
    from modules.setup_ui.config import ui_host, ui_port
    from modules.setup_ui.server import resolve_bind_port, run_server

    host = ui_host()
    requested_port = port if port is not None else ui_port()
    bind_port = resolve_bind_port(host=host, port=requested_port)
    url = f"http://{host}:{bind_port}/"
    if not no_browser:
        webbrowser.open(url)
    print(f"Opening local-llm-starter setup UI at {url}")
    run_server(host=host, port=bind_port)


def _start_agents(path: str) -> None:
    ok, message = launch_agents_from_file(path)
    if not ok:
        print(message, file=sys.stderr)
        sys.exit(1)
    print(message)


def _stop_all() -> None:
    stop_all_agents()
    print("Stopped local-llm and agent containers.")


def main() -> None:
    parser = argparse.ArgumentParser(description="local-llm-starter — llama-server Docker launcher")
    parser.add_argument(
        "--use-env",
        action="store_true",
        help="Skip UI; start local-llm from existing .env",
    )
    parser.add_argument(
        "--agents",
        metavar="FILE",
        help="Start multiple llama-server instances from a JSON config file",
    )
    parser.add_argument(
        "--stop",
        action="store_true",
        help="Stop the single-service container and all agent containers",
    )
    parser.add_argument("--no-browser", action="store_true", help="Do not open a browser tab")
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Setup UI port (default 8765; overridable via LOCAL_LLM_UI_PORT)",
    )
    parser.add_argument("--cpu", action="store_true", help="Force CPU llama image")
    parser.add_argument("--nvidia", action="store_true", help="Force NVIDIA CUDA llama image")
    parser.add_argument("--vulkan", action="store_true", help="Force Vulkan llama image")
    parser.add_argument(
        "--build-mode",
        choices=["existing", "rebuild", "no-cache"],
        default="rebuild",
        help="Docker image strategy: existing (skip build), rebuild (default), "
        "no-cache (full rebuild from scratch)",
    )
    args = parser.parse_args()

    if args.stop:
        _stop_all()
        return

    if args.agents:
        _start_agents(args.agents)
        return

    if args.use_env:
        _start_from_env(
            cpu=args.cpu,
            nvidia=args.nvidia,
            vulkan=args.vulkan,
            build_mode=normalize_build_mode(args.build_mode),
        )
        return

    _open_setup_ui(no_browser=args.no_browser, port=args.port)


if __name__ == "__main__":
    main()
