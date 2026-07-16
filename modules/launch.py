"""Validate configuration and start one or more llama-server containers via Docker."""

from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import threading
import urllib.error
import urllib.request
from typing import Any

from core.compose_agents import (
    compose_agents_up_plan,
    service_name,
    stop_legacy_local_llm,
    stop_services,
    write_agent_env,
    write_agents_compose,
)
from core.config import (
    all_flow_agent_config_keys,
    all_server_option_keys,
    normalize_flow_agent_config,
    normalize_port,
    normalize_server_option,
    validate_flow_agent_config,
    validate_port,
    validate_server_option,
)
from core.env import ENV_EXAMPLE, ENV_FILE, read_env_file, write_env_keys
from core.gpu import (
    build_mode_label,
    gpu_backend_label,
    normalize_build_mode,
    resolve_gpu_backend,
    validate_backend_available,
)
from core.models.catalog import (
    gguf_basename_for_env,
    sync_model_index,
    validate_gguf_basename,
    validate_optional_gguf_basename,
)
from core.paths import ROOT, UI_STATE_FILE

STATE_FILE = UI_STATE_FILE

PHASE_IDLE = "idle"
PHASE_STARTING = "starting"
PHASE_RUNNING = "running"
PHASE_ERROR = "error"

_lock = threading.Lock()


def _default_agent_draft() -> dict[str, str]:
    return {
        "main_model": "",
        "main_mmproj": "",
        "gpu_backend": "auto",
        "build_mode": "rebuild",
        "LLAMA_PORT": "8080",
        "LLAMA_CTX_SIZE": "",
        "LLAMA_BATCH_SIZE": "",
        "LLAMA_NGL": "",
        "LLAMA_SPEC_TYPE": "0",
        "LLAMA_MODEL_DRAFT": "",
        "LLAMA_SPEC_DRAFT_N_MAX": "",
        "LLAMA_NP": "",
        "LLAMA_MAX_TOKENS": "6000",
    }


def _default_agent(*, agent_id: str = "agent-1", label: str = "Agent 1") -> dict[str, Any]:
    return {
        "id": agent_id,
        "label": label,
        "draft": _default_agent_draft(),
        "gpu_backend": "",
        "llama_port": "8080",
        "phase": PHASE_IDLE,
        "llama_healthy": False,
        "error": "",
    }


def _default_state() -> dict[str, Any]:
    agent = _default_agent()
    return {
        "phase": PHASE_IDLE,
        "agents": [agent],
        "draft": agent["draft"],
        "error": "",
        "gpu_backend": "",
        "llama_port": "8080",
        "running_agent_ids": [],
    }


def _load_state() -> dict[str, Any]:
    if not os.path.isfile(STATE_FILE):
        return _default_state()
    try:
        with open(STATE_FILE, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            base = _default_state()
            base.update(data)
            return _migrate_state(base)
    except (OSError, json.JSONDecodeError):
        pass
    return _default_state()


def _migrate_state(state: dict[str, Any]) -> dict[str, Any]:
    agents = state.get("agents")
    if isinstance(agents, list) and agents:
        normalized: list[dict[str, Any]] = []
        for idx, raw in enumerate(agents):
            if not isinstance(raw, dict):
                continue
            agent = _default_agent(
                agent_id=str(raw.get("id") or f"agent-{idx + 1}"),
                label=str(raw.get("label") or f"Agent {idx + 1}"),
            )
            draft = raw.get("draft")
            if isinstance(draft, dict):
                agent["draft"].update(draft)
            agent.update(
                {
                    "gpu_backend": str(raw.get("gpu_backend") or ""),
                    "llama_port": str(
                        raw.get("llama_port")
                        or agent["draft"].get("LLAMA_PORT")
                        or "8080"
                    ),
                    "phase": str(raw.get("phase") or PHASE_IDLE),
                    "llama_healthy": bool(raw.get("llama_healthy")),
                    "error": str(raw.get("error") or ""),
                }
            )
            normalized.append(agent)
        if normalized:
            state["agents"] = normalized
    else:
        legacy_draft = state.get("draft")
        draft = copy.deepcopy(_default_agent_draft())
        if isinstance(legacy_draft, dict):
            draft.update(legacy_draft)
        agent = _default_agent()
        agent["draft"] = draft
        agent["llama_port"] = str(
            state.get("llama_port") or draft.get("LLAMA_PORT") or "8080"
        )
        agent["gpu_backend"] = str(state.get("gpu_backend") or draft.get("gpu_backend") or "")
        agent["phase"] = str(state.get("phase") or PHASE_IDLE)
        state["agents"] = [agent]

    state["draft"] = state["agents"][0]["draft"]
    state["llama_port"] = state["agents"][0]["llama_port"]
    state["gpu_backend"] = state["agents"][0].get("gpu_backend") or ""
    if not isinstance(state.get("running_agent_ids"), list):
        state["running_agent_ids"] = []
    return state


def _save_state(state: dict[str, Any]) -> None:
    tmp = STATE_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp, STATE_FILE)


def _normalize_agents_from_payload(data: dict[str, Any]) -> list[dict[str, Any]]:
    raw_agents = data.get("agents")
    if isinstance(raw_agents, list) and raw_agents:
        agents: list[dict[str, Any]] = []
        for idx, raw in enumerate(raw_agents):
            if not isinstance(raw, dict):
                continue
            agent_id = str(raw.get("id") or f"agent-{idx + 1}").strip() or f"agent-{idx + 1}"
            label = str(raw.get("label") or f"Agent {idx + 1}").strip() or f"Agent {idx + 1}"
            draft = _default_agent_draft()
            raw_draft = raw.get("draft")
            if isinstance(raw_draft, dict):
                draft.update({k: str(v) for k, v in raw_draft.items()})
            else:
                draft.update(
                    {
                        k: str(v)
                        for k, v in raw.items()
                        if k in draft or k.startswith("LLAMA_") or k in ("main_model", "main_mmproj", "gpu_backend", "build_mode")
                    }
                )
            agents.append({"id": agent_id, "label": label, "draft": draft})
        if agents:
            return agents

    draft = _default_agent_draft()
    draft.update(
        {
            k: str(v)
            for k, v in data.items()
            if k in draft or k.startswith("LLAMA_") or k in ("main_model", "main_mmproj", "gpu_backend", "build_mode")
        }
    )
    return [{"id": "agent-1", "label": "Agent 1", "draft": draft}]


def _validate_agent_draft(
    data: dict[str, Any],
    *,
    label: str = "Agent",
) -> tuple[dict[str, str] | None, str]:
    main_model = str(data.get("main_model", "")).strip()
    main_mmproj = str(data.get("main_mmproj", "")).strip()
    llama_port = normalize_port(str(data.get("LLAMA_PORT", "")))
    port_err = validate_port(llama_port)
    if port_err:
        return None, f"{label} host port: {port_err}"

    gpu_backend = str(data.get("gpu_backend", "auto")).strip().lower()
    if gpu_backend not in ("auto", "cpu", "nvidia", "vulkan"):
        return None, f"{label}: GPU backend must be auto, cpu, nvidia, or vulkan."

    err = validate_gguf_basename(main_model)
    if err:
        return None, f"{label} model: {err}"

    err = validate_optional_gguf_basename(main_mmproj)
    if err:
        return None, f"{label} mmproj: {err}"

    main_base = gguf_basename_for_env(main_model)
    main_mmproj_base = gguf_basename_for_env(main_mmproj) if main_mmproj else ""

    config: dict[str, str] = {
        "main_model": main_base,
        "main_mmproj": main_mmproj_base,
        "gpu_backend": gpu_backend,
        "build_mode": normalize_build_mode(str(data.get("build_mode", "rebuild"))),
        "LLAMA_PORT": llama_port,
    }

    for key in all_server_option_keys():
        raw = str(data.get(key, "")).strip()
        err = validate_server_option(key, raw)
        if err:
            field_label = key.replace("_", " ").title()
            return None, f"{label} {field_label}: {err}"
        config[key] = normalize_server_option(key, raw)

    for key in all_flow_agent_config_keys():
        raw = str(data.get(key, "")).strip()
        err = validate_flow_agent_config(key, raw)
        if err:
            field_label = key.replace("_", " ").title()
            return None, f"{label} {field_label}: {err}"
        config[key] = normalize_flow_agent_config(key, raw)

    draft_raw = str(data.get("LLAMA_MODEL_DRAFT", "")).strip()
    err = validate_optional_gguf_basename(draft_raw)
    if err:
        return None, f"{label} draft model: {err}"
    config["LLAMA_MODEL_DRAFT"] = gguf_basename_for_env(draft_raw) if draft_raw else ""

    return config, ""


def _validate_agents_payload(agents: list[dict[str, Any]]) -> tuple[list[dict[str, str]] | None, str]:
    if not agents:
        return None, "Add at least one agent."

    validated: list[dict[str, str]] = []
    seen_ports: dict[str, str] = {}

    for agent in agents:
        label = str(agent.get("label") or agent.get("id") or "Agent")
        draft = agent.get("draft")
        if not isinstance(draft, dict):
            return None, f"{label}: missing configuration."
        config, err = _validate_agent_draft(draft, label=label)
        if config is None:
            return None, err or f"{label}: invalid configuration."

        port = config["LLAMA_PORT"]
        if port in seen_ports:
            return None, f"Duplicate host port {port} ({seen_ports[port]} and {label})."
        seen_ports[port] = label

        config["agent_id"] = str(agent.get("id") or label)
        config["agent_label"] = label
        validated.append(config)

    return validated, ""


def save_draft(data: dict[str, Any]) -> tuple[bool, str]:
    agents = _normalize_agents_from_payload(data)
    with _lock:
        state = _load_state()
        if state.get("phase") == PHASE_STARTING:
            return False, "Startup already in progress."
        existing = {str(a.get("id")): a for a in state.get("agents") or [] if isinstance(a, dict)}
        next_agents: list[dict[str, Any]] = []
        for agent in agents:
            prev = existing.get(agent["id"], {})
            next_agents.append(
                {
                    "id": agent["id"],
                    "label": agent["label"],
                    "draft": agent["draft"],
                    "gpu_backend": str(prev.get("gpu_backend") or ""),
                    "llama_port": str(agent["draft"].get("LLAMA_PORT") or prev.get("llama_port") or "8080"),
                    "phase": str(prev.get("phase") or PHASE_IDLE),
                    "llama_healthy": bool(prev.get("llama_healthy")),
                    "error": str(prev.get("error") or ""),
                }
            )
        state["agents"] = next_agents
        state["draft"] = next_agents[0]["draft"]
        state["llama_port"] = next_agents[0]["llama_port"]
        state["error"] = ""
        _save_state(state)
    return True, ""


def _probe_llama_health(port: str) -> bool:
    url = f"http://127.0.0.1:{port}/v1/models"
    try:
        with urllib.request.urlopen(url, timeout=3) as resp:
            return resp.status == 200
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def _aggregate_phase(agents: list[dict[str, Any]]) -> str:
    phases = [str(a.get("phase") or PHASE_IDLE) for a in agents]
    if any(p == PHASE_ERROR for p in phases):
        return PHASE_ERROR
    if any(p == PHASE_STARTING for p in phases):
        return PHASE_STARTING
    if phases and all(p == PHASE_RUNNING for p in phases):
        return PHASE_RUNNING
    if any(p == PHASE_RUNNING for p in phases):
        return PHASE_RUNNING
    return PHASE_IDLE


def _legacy_status_fields(agents: list[dict[str, Any]]) -> dict[str, Any]:
    primary = agents[0] if agents else {}
    healthy = next((a for a in agents if a.get("llama_healthy")), primary)
    return {
        "draft": primary.get("draft") or {},
        "llama_port": str(healthy.get("llama_port") or primary.get("llama_port") or "8080"),
        "llama_healthy": bool(healthy.get("llama_healthy")),
        "gpu_backend": str(primary.get("gpu_backend") or ""),
    }


def get_status() -> dict[str, Any]:
    with _lock:
        state = _load_state()
        agents = copy.deepcopy(state.get("agents") or [])

    aggregate = _aggregate_phase(agents)
    for agent in agents:
        port = str(agent.get("llama_port") or agent.get("draft", {}).get("LLAMA_PORT") or "8080")
        agent["llama_port"] = port
        if agent.get("phase") == PHASE_RUNNING:
            agent["llama_healthy"] = _probe_llama_health(port)
        else:
            agent["llama_healthy"] = False

    legacy = _legacy_status_fields(agents)
    healthy_count = sum(1 for a in agents if a.get("llama_healthy"))
    payload: dict[str, Any] = {
        "phase": aggregate,
        "agents": agents,
        "error": state.get("error") or "",
        **legacy,
        "healthy_count": healthy_count,
        "agent_count": len(agents),
    }
    return payload


def resolve_agent_port(status: dict[str, Any], agent_id: str | None = None) -> tuple[str | None, str]:
    agents = status.get("agents") or []
    if not agents:
        port = str(status.get("llama_port") or "8080").strip() or "8080"
        if status.get("phase") == PHASE_RUNNING and status.get("llama_healthy"):
            return port, ""
        return None, "llama-server is not ready"

    if agent_id:
        for agent in agents:
            if str(agent.get("id")) == str(agent_id):
                if agent.get("phase") != PHASE_RUNNING:
                    return None, f"Agent {agent.get('label') or agent_id} is not running"
                port = str(agent.get("llama_port") or "8080").strip() or "8080"
                if not agent.get("llama_healthy") and not _probe_llama_health(port):
                    return None, f"Agent {agent.get('label') or agent_id} is not healthy yet"
                return port, ""
        return None, f"Unknown agent id: {agent_id}"

    for agent in agents:
        if agent.get("phase") == PHASE_RUNNING and agent.get("llama_healthy"):
            return str(agent.get("llama_port") or "8080").strip() or "8080", ""
    for agent in agents:
        if agent.get("phase") == PHASE_RUNNING:
            port = str(agent.get("llama_port") or "8080").strip() or "8080"
            if _probe_llama_health(port):
                return port, ""
    return None, "llama-server is not ready"


def _ensure_env_file() -> None:
    if not os.path.isfile(ENV_FILE) and os.path.isfile(ENV_EXAMPLE):
        shutil.copy(ENV_EXAMPLE, ENV_FILE)


def _apply_ngl_defaults(env_values: dict[str, str], gpu_backend: str) -> None:
    if env_values.get("LLAMA_NGL", "").strip():
        return
    env_values["LLAMA_NGL"] = "999" if gpu_backend in ("nvidia", "vulkan") else "0"


def _docker_ok() -> str | None:
    try:
        subprocess.run(
            ["docker", "info"],
            capture_output=True,
            check=True,
            timeout=30,
        )
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
        return "Docker daemon is not running. Start Docker and retry."
    return None


def _agent_env_values(config: dict[str, str]) -> dict[str, str]:
    main_mmproj = config.get("main_mmproj", "")
    env_values = {
        "LLAMA_MODEL": config["main_model"],
        "LLAMA_PORT": config["LLAMA_PORT"],
        "LLAMA_MMPROJ": main_mmproj,
        "LLAMA_VISION": "1" if main_mmproj else "0",
        "LLAMA_MODEL_DRAFT": config.get("LLAMA_MODEL_DRAFT", ""),
    }
    for key in all_server_option_keys():
        env_values[key] = config.get(key, "")
    for key in all_flow_agent_config_keys():
        env_values[key] = config.get(key, "")
    return env_values


def launch(data: dict[str, Any]) -> tuple[bool, str]:
    with _lock:
        state = _load_state()
        if state.get("phase") == PHASE_STARTING:
            return False, "Startup already in progress."

    agents_payload = _normalize_agents_from_payload(data)
    configs, err = _validate_agents_payload(agents_payload)
    if configs is None:
        return False, err or "Invalid configuration."

    docker_err = _docker_ok()
    if docker_err:
        return False, docker_err

    host_env = read_env_file()
    launch_agents: list[dict[str, Any]] = []
    state_agents: list[dict[str, Any]] = []

    for payload_agent, config in zip(agents_payload, configs, strict=True):
        try:
            gpu_backend = resolve_gpu_backend(
                env=host_env,
                wizard=config.get("gpu_backend"),
            )
        except ValueError as exc:
            return False, str(exc)

        backend_err = validate_backend_available(gpu_backend)
        if backend_err:
            label = config.get("agent_label") or config.get("agent_id") or "Agent"
            return False, f"{label}: {backend_err}"

        env_values = _agent_env_values(config)
        _apply_ngl_defaults(env_values, gpu_backend)
        agent_id = str(config.get("agent_id") or payload_agent.get("id") or "agent-1")
        write_agent_env(agent_id, env_values)

        launch_agents.append(
            {
                "id": agent_id,
                "label": config.get("agent_label") or payload_agent.get("label") or agent_id,
                "gpu_backend": gpu_backend,
                "llama_port": config["LLAMA_PORT"],
                "build_mode": config.get("build_mode", "rebuild"),
                "draft": payload_agent.get("draft") or {},
            }
        )
        state_agents.append(
            {
                "id": agent_id,
                "label": config.get("agent_label") or payload_agent.get("label") or agent_id,
                "draft": payload_agent.get("draft") or {},
                "gpu_backend": gpu_backend,
                "llama_port": config["LLAMA_PORT"],
                "phase": PHASE_STARTING,
                "llama_healthy": False,
                "error": "",
            }
        )

    _ensure_env_file()
    first = configs[0]
    write_env_keys(
        {
            "LLAMA_MODEL": first["main_model"],
            "LLAMA_PORT": first["LLAMA_PORT"],
            "LLAMA_GPU_BACKEND": first["gpu_backend"],
        }
    )

    models_root = host_env.get("MODELS_DIR", "").strip()
    if models_root:
        sync_model_index(os.path.expanduser(models_root))

    previous_ids = [str(x) for x in (_load_state().get("running_agent_ids") or [])]
    current_ids = [agent["id"] for agent in launch_agents]
    removed_ids = [aid for aid in previous_ids if aid not in current_ids]
    if removed_ids:
        stop_services([service_name(aid) for aid in removed_ids])
    stop_legacy_local_llm()

    write_agents_compose(launch_agents)

    with _lock:
        state = _load_state()
        state["phase"] = PHASE_STARTING
        state["agents"] = state_agents
        state["draft"] = state_agents[0]["draft"]
        state["llama_port"] = state_agents[0]["llama_port"]
        state["gpu_backend"] = state_agents[0]["gpu_backend"]
        state["error"] = ""
        state["running_agent_ids"] = current_ids
        _save_state(state)

    try:
        for cmd in compose_agents_up_plan(launch_agents):
            subprocess.run(cmd, cwd=ROOT, check=True, timeout=1800)
    except subprocess.CalledProcessError:
        with _lock:
            state = _load_state()
            state["phase"] = PHASE_ERROR
            state["error"] = "docker compose failed — check logs with: docker compose -f docker-compose.agents.generated.yml logs"
            for agent in state.get("agents") or []:
                agent["phase"] = PHASE_ERROR
                agent["error"] = state["error"]
            _save_state(state)
        return False, state["error"]
    except subprocess.TimeoutExpired:
        with _lock:
            state = _load_state()
            state["phase"] = PHASE_ERROR
            state["error"] = "docker compose timed out while building or starting."
            for agent in state.get("agents") or []:
                agent["phase"] = PHASE_ERROR
                agent["error"] = state["error"]
            _save_state(state)
        return False, "docker compose timed out while building or starting."

    with _lock:
        state = _load_state()
        state["phase"] = PHASE_RUNNING
        state["error"] = ""
        for agent in state.get("agents") or []:
            agent["phase"] = PHASE_RUNNING
            agent["error"] = ""
        _save_state(state)

    if len(launch_agents) == 1:
        agent = launch_agents[0]
        message = (
            f"llama-server started on port {agent['llama_port']} "
            f"({gpu_backend_label(agent['gpu_backend'])}, "
            f"{build_mode_label(str(agent.get('build_mode', 'rebuild')))})."
        )
    else:
        ports = ", ".join(a["llama_port"] for a in launch_agents)
        message = f"Started {len(launch_agents)} agents on ports {ports}."
    return True, message


def launch_agents_from_file(path: str) -> tuple[bool, str]:
    if not os.path.isfile(path):
        return False, f"Agents file not found: {path}"
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        return False, f"Invalid agents file: {exc}"
    if not isinstance(data, dict):
        return False, "Agents file must contain a JSON object."
    return launch(data)
