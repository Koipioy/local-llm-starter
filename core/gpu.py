"""GPU backend detection and docker compose selection."""

from __future__ import annotations

import glob
import os
import shutil
import subprocess
from typing import Any

from core.env import read_env_file
from core.paths import ROOT

COMPOSE_FILE = os.path.join(ROOT, "docker-compose.yml")
COMPOSE_NVIDIA = os.path.join(ROOT, "docker-compose.nvidia.yml")
COMPOSE_VULKAN = os.path.join(ROOT, "docker-compose.vulkan.yml")

GPU_BACKENDS = frozenset({"cpu", "nvidia", "vulkan", "auto"})
EXPLICIT_BACKENDS = frozenset({"cpu", "nvidia", "vulkan"})
BUILD_MODES = frozenset({"existing", "rebuild", "no-cache"})


def normalize_build_mode(raw: str) -> str:
    value = str(raw or "").strip().lower()
    if value in ("existing", "current", "use-existing"):
        return "existing"
    if value in ("no-cache", "clean", "scratch", "full"):
        return "no-cache"
    if value in BUILD_MODES:
        return value
    return "rebuild"


def build_mode_label(mode: str) -> str:
    labels = {
        "existing": "existing image",
        "rebuild": "rebuild",
        "no-cache": "full rebuild (no cache)",
    }
    return labels.get(normalize_build_mode(mode), "rebuild")


def compose_cmd(*, gpu_backend: str) -> list[str]:
    cmd = ["docker", "compose", "-f", COMPOSE_FILE]
    if gpu_backend == "nvidia" and os.path.isfile(COMPOSE_NVIDIA):
        cmd.extend(["-f", COMPOSE_NVIDIA])
    elif gpu_backend == "vulkan" and os.path.isfile(COMPOSE_VULKAN):
        cmd.extend(["-f", COMPOSE_VULKAN])
    return cmd


def compose_up_plan(*, gpu_backend: str, build_mode: str = "rebuild") -> list[list[str]]:
    """Return docker compose argv lists to start local-llm."""
    mode = normalize_build_mode(build_mode)
    base = compose_cmd(gpu_backend=gpu_backend)
    if mode == "no-cache":
        return [
            base + ["build", "--no-cache", "--pull", "local-llm"],
            base + ["up", "-d", "--force-recreate", "local-llm"],
        ]
    up = base + ["up", "-d", "--force-recreate"]
    if mode == "rebuild":
        up.append("--build")
    up.append("local-llm")
    return [up]


def nvidia_docker_ok() -> bool:
    if not shutil.which("nvidia-smi"):
        return False
    try:
        subprocess.run(["nvidia-smi"], capture_output=True, check=True, timeout=10)
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
        return False
    if not shutil.which("docker"):
        return False
    try:
        subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                "--gpus",
                "all",
                "nvidia/cuda:12.4.1-base-ubuntu22.04",
                "nvidia-smi",
            ],
            capture_output=True,
            check=True,
            timeout=60,
        )
        return True
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError):
        return False


def vulkan_host_ok() -> bool:
    return bool(glob.glob("/dev/dri/renderD*"))


def vulkan_docker_ok() -> bool:
    if not vulkan_host_ok():
        return False
    if not shutil.which("docker"):
        return False
    try:
        subprocess.run(["docker", "info"], capture_output=True, check=True, timeout=30)
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
        return False
    return True


def auto_detect_backend() -> str:
    if nvidia_docker_ok():
        return "nvidia"
    if vulkan_docker_ok():
        return "vulkan"
    return "cpu"


def _normalize_backend(raw: str) -> str:
    value = str(raw or "").strip().lower()
    if value in GPU_BACKENDS:
        return value
    return "auto"


def resolve_gpu_backend(
    *,
    cli_cpu: bool = False,
    cli_nvidia: bool = False,
    cli_vulkan: bool = False,
    env: dict[str, str] | None = None,
    wizard: str | None = None,
) -> str:
    flags = sum((cli_cpu, cli_nvidia, cli_vulkan))
    if flags > 1:
        raise ValueError("Use only one of --cpu, --nvidia, or --vulkan.")
    if cli_cpu:
        return "cpu"
    if cli_nvidia:
        return "nvidia"
    if cli_vulkan:
        return "vulkan"

    wizard_choice = _normalize_backend(wizard or "")
    if wizard_choice in EXPLICIT_BACKENDS:
        return wizard_choice

    env_vals = env or {}
    env_choice = _normalize_backend(env_vals.get("LLAMA_GPU_BACKEND", "auto"))
    if env_choice in EXPLICIT_BACKENDS:
        return env_choice

    return auto_detect_backend()


def validate_backend_available(backend: str) -> str | None:
    if backend == "nvidia" and not nvidia_docker_ok():
        return (
            "NVIDIA GPU backend selected but Docker GPU passthrough is unavailable. "
            "Install NVIDIA Container Toolkit or choose CPU/Vulkan."
        )
    if backend == "vulkan" and not vulkan_docker_ok():
        return (
            "Vulkan backend selected but /dev/dri is unavailable or Docker is not running. "
            "Ensure Mesa/RADV drivers are installed and your user can access render nodes."
        )
    return None


def gpu_backend_label(backend: str) -> str:
    labels = {
        "cpu": "CPU",
        "nvidia": "NVIDIA CUDA",
        "vulkan": "Vulkan",
        "auto": "Auto",
    }
    return labels.get(backend, backend)


def probe_gpu_backends() -> dict[str, Any]:
    nvidia_ok = nvidia_docker_ok()
    vulkan_ok = vulkan_docker_ok()
    recommended = auto_detect_backend()
    backends = [
        {
            "id": "auto",
            "label": "Auto (recommended)",
            "available": True,
            "hint": f"Detects: {gpu_backend_label(recommended)}",
        },
        {
            "id": "nvidia",
            "label": "NVIDIA CUDA",
            "available": nvidia_ok,
            "hint": "Docker GPU passthrough OK"
            if nvidia_ok
            else "Install NVIDIA Container Toolkit",
        },
        {
            "id": "vulkan",
            "label": "Vulkan (AMD / Intel)",
            "available": vulkan_ok,
            "hint": "/dev/dri render node OK"
            if vulkan_ok
            else "Missing /dev/dri/renderD* or Docker",
        },
        {
            "id": "cpu",
            "label": "CPU only",
            "available": True,
            "hint": "No GPU acceleration",
        },
    ]
    return {"backends": backends, "recommended": recommended}


def gpu_backend_from_env(*, env: dict[str, str] | None = None) -> str:
    env_vals = env if env is not None else read_env_file()
    choice = _normalize_backend(env_vals.get("LLAMA_GPU_BACKEND", "auto"))
    if choice == "auto":
        return auto_detect_backend()
    return choice
