"""Generate docker-compose overlay for multi-agent llama-server instances."""

from __future__ import annotations

import os
import re
import subprocess
from typing import Any

from core.gpu import normalize_build_mode
from core.paths import ROOT

AGENTS_DIR = os.path.join(ROOT, ".local-llm-agents")
COMPOSE_AGENTS_GENERATED = os.path.join(ROOT, "docker-compose.agents.generated.yml")
COMPOSE_FILE = os.path.join(ROOT, "docker-compose.yml")

_SERVICE_PREFIX = "local-llm-agent-"


def sanitize_agent_id(agent_id: str) -> str:
    raw = str(agent_id or "").strip().lower()
    cleaned = re.sub(r"[^a-z0-9_-]+", "-", raw).strip("-")
    return cleaned or "agent-1"


def service_name(agent_id: str) -> str:
    return f"{_SERVICE_PREFIX}{sanitize_agent_id(agent_id)}"


def agent_env_path(agent_id: str) -> str:
    return os.path.join(AGENTS_DIR, f"{sanitize_agent_id(agent_id)}.env")


def _yaml_quote(value: str) -> str:
    if not value:
        return '""'
    if any(ch in value for ch in ':"{}\n#'):
        escaped = value.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    return value


def _yaml_list(items: list[str], indent: int = 4) -> str:
    pad = " " * indent
    return "\n".join(f"{pad}- {item}" for item in items)


def _backend_image_config(gpu_backend: str) -> dict[str, Any]:
    if gpu_backend == "nvidia":
        return {
            "dockerfile": "docker/llama/Dockerfile.cuda",
            "image": "local-llm-starter:cuda",
            "gpus": "all",
        }
    if gpu_backend == "vulkan":
        return {
            "dockerfile": "docker/llama/Dockerfile.vulkan",
            "image": "local-llm-starter:vulkan",
            "devices": ["/dev/dri:/dev/dri"],
            "security_opt": ["seccomp=unconfined"],
        }
    return {
        "dockerfile": "docker/llama/Dockerfile",
        "image": "local-llm-starter:cpu",
    }


def write_agent_env(agent_id: str, env_values: dict[str, str]) -> str:
    os.makedirs(AGENTS_DIR, exist_ok=True)
    path = agent_env_path(agent_id)
    lines = [f"{key}={value}\n" for key, value in env_values.items()]
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(lines)
    return path


def write_agents_compose(agents: list[dict[str, Any]]) -> list[str]:
    """Write generated compose file. Returns docker service names."""
    blocks: list[str] = ["services:"]
    service_names: list[str] = []

    for agent in agents:
        agent_id = str(agent["id"])
        svc = service_name(agent_id)
        service_names.append(svc)
        port = str(agent["llama_port"])
        backend = _backend_image_config(str(agent["gpu_backend"]))
        rel_env = os.path.relpath(agent_env_path(agent_id), ROOT)

        lines = [
            f"  {svc}:",
            "    build:",
            "      context: .",
            f"      dockerfile: {backend['dockerfile']}",
            f"    image: {backend['image']}",
            "    ports:",
            f'      - "{port}:8080"',
            "    volumes:",
            '      - "${MODELS_DIR:-${HOME}/models}:/models:ro"',
            "    env_file:",
            "      - path: .env",
            "        required: false",
            f"      - {_yaml_quote(rel_env)}",
            "    environment:",
            '      LLAMA_PORT: "8080"',
            '      LLAMA_MODELS_ROOT: /models',
            "    restart: unless-stopped",
            "    healthcheck:",
            '      test: ["CMD", "/healthcheck.sh"]',
            '      interval: "10s"',
            '      timeout: "5s"',
            "      retries: 30",
            '      start_period: "120s"',
        ]
        if "gpus" in backend:
            lines.append(f"    gpus: {backend['gpus']}")
        if "devices" in backend:
            lines.append("    devices:")
            lines.extend(f"      - {device}" for device in backend["devices"])
        if "security_opt" in backend:
            lines.append("    security_opt:")
            lines.extend(f"      - {opt}" for opt in backend["security_opt"])
        blocks.append("\n".join(lines))

    with open(COMPOSE_AGENTS_GENERATED, "w", encoding="utf-8") as f:
        f.write("\n".join(blocks) + "\n")
    return service_names


def compose_agents_cmd() -> list[str]:
    cmd = ["docker", "compose", "-f", COMPOSE_FILE]
    if os.path.isfile(COMPOSE_AGENTS_GENERATED):
        cmd.extend(["-f", COMPOSE_AGENTS_GENERATED])
    return cmd


def compose_agents_up_plan(agents: list[dict[str, Any]]) -> list[list[str]]:
    """Return docker compose argv lists to build and start agent services."""
    base = compose_agents_cmd()
    service_names = [service_name(str(agent["id"])) for agent in agents]
    cmds: list[list[str]] = []

    no_cache = [
        service_name(str(agent["id"]))
        for agent in agents
        if normalize_build_mode(str(agent.get("build_mode", "rebuild"))) == "no-cache"
    ]
    rebuild = [
        service_name(str(agent["id"]))
        for agent in agents
        if normalize_build_mode(str(agent.get("build_mode", "rebuild"))) == "rebuild"
    ]

    if no_cache:
        cmds.append(base + ["build", "--no-cache", "--pull"] + no_cache)
    if rebuild:
        cmds.append(base + ["build"] + rebuild)
    cmds.append(base + ["up", "-d", "--force-recreate"] + service_names)
    return cmds


def stop_services(service_names: list[str], *, cwd: str | None = None) -> None:
    if not service_names:
        return
    root = cwd or ROOT
    base = compose_agents_cmd()
    subprocess.run(
        base + ["stop", "-t", "0"] + service_names,
        cwd=root,
        capture_output=True,
        timeout=120,
    )
    subprocess.run(
        base + ["rm", "-f"] + service_names,
        cwd=root,
        capture_output=True,
        timeout=120,
    )


def stop_legacy_local_llm(*, cwd: str | None = None) -> None:
    root = cwd or ROOT
    subprocess.run(
        ["docker", "compose", "-f", COMPOSE_FILE, "stop", "-t", "0", "local-llm"],
        cwd=root,
        capture_output=True,
        timeout=120,
    )
    subprocess.run(
        ["docker", "compose", "-f", COMPOSE_FILE, "rm", "-f", "local-llm"],
        cwd=root,
        capture_output=True,
        timeout=120,
    )


def list_agent_ids() -> list[str]:
    if not os.path.isdir(AGENTS_DIR):
        return []
    ids: list[str] = []
    for name in sorted(os.listdir(AGENTS_DIR)):
        if name.endswith(".env"):
            ids.append(name[:-4])
    return ids


def stop_all_agents(*, cwd: str | None = None) -> None:
    """Stop multi-agent services and the legacy single-service container."""
    root = cwd or ROOT
    agent_ids = list_agent_ids()
    if agent_ids:
        stop_services([service_name(agent_id) for agent_id in agent_ids], cwd=root)
    stop_legacy_local_llm(cwd=root)
