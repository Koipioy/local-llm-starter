"""Validation and defaults for local-llm-starter configuration."""

from __future__ import annotations

from core.env import read_env_file

FLOW_SERVER_OPTION_FIELDS = (
    ("LLAMA_CTX_SIZE", "Context size"),
    ("LLAMA_BATCH_SIZE", "Batch size"),
    ("LLAMA_NGL", "GPU layers"),
    ("LLAMA_SPEC_TYPE", "Draft MTP"),
    ("LLAMA_SPEC_DRAFT_N_MAX", "Spec draft n-max"),
    ("LLAMA_NP", "Parallel slots"),
)

FLOW_AGENT_CONFIG_FIELDS = (
    ("LLAMA_MAX_TOKENS", "Max output tokens"),
)

FLOW_AGENT_CONFIG_DEFAULTS: dict[str, str] = {
    "LLAMA_MAX_TOKENS": "6000",
}

MAX_LLAMA_MAX_TOKENS = 131072


def _normalize_spec_type(value: str) -> str:
    lower = value.lower().strip()
    if lower in ("0", "false", "no", "off", "n", "none", ""):
        return "0"
    if lower in ("1", "true", "yes", "on", "y", "draft-mtp", "mtp"):
        return "1"
    return value


def normalize_spec_type(value: str) -> str:
    return _normalize_spec_type(value)


def _is_spec_type_key(key: str) -> bool:
    return key.endswith("_SPEC_TYPE")


def _is_positive_int_key(key: str) -> bool:
    return key.endswith("_BATCH_SIZE")


def _is_non_negative_int(value: str) -> bool:
    if not value.isdigit():
        return False
    return int(value) >= 0


def validate_port(value: str) -> str | None:
    raw = str(value or "").strip()
    if not raw:
        return None
    if not raw.isdigit():
        return "Port must be a number."
    port = int(raw)
    if port < 1 or port > 65535:
        return "Port must be between 1 and 65535."
    return None


def normalize_port(value: str, *, default: str = "8080") -> str:
    raw = str(value or "").strip()
    return raw if raw else default


def validate_flow_agent_config(key: str, value: str) -> str | None:
    raw = str(value or "").strip()
    if not raw:
        return None
    if not _is_non_negative_int(raw):
        return "Must be a non-negative integer or empty."
    n = int(raw)
    if n < 1:
        return "Must be at least 1."
    if n > MAX_LLAMA_MAX_TOKENS:
        return f"Must be at most {MAX_LLAMA_MAX_TOKENS}."
    return None


def normalize_flow_agent_config(key: str, value: str) -> str:
    raw = str(value or "").strip()
    if not raw:
        return FLOW_AGENT_CONFIG_DEFAULTS.get(key, "6000")
    return raw


def validate_server_option(key: str, value: str) -> str | None:
    raw = str(value or "").strip()
    if not raw:
        return None
    if _is_spec_type_key(key):
        normalized = normalize_spec_type(raw)
        if normalized not in ("0", "1"):
            return "Draft MTP must be 0 (off) or 1 (on)."
        return None
    if not _is_non_negative_int(raw):
        return "Must be a non-negative integer or empty."
    if _is_positive_int_key(key) and int(raw) < 1:
        return "Must be at least 1 or empty."
    return None


def normalize_server_option(key: str, value: str) -> str:
    raw = str(value or "").strip()
    if not raw:
        return ""
    if _is_spec_type_key(key):
        return normalize_spec_type(raw)
    return raw


def server_option_defaults(*, env: dict[str, str] | None = None) -> dict[str, object]:
    env = env or read_env_file()
    language_values = {key: env.get(key, "").strip() for key, _ in FLOW_SERVER_OPTION_FIELDS}
    flow_agent_values = {
        key: env.get(key, "").strip() or FLOW_AGENT_CONFIG_DEFAULTS.get(key, "")
        for key, _ in FLOW_AGENT_CONFIG_FIELDS
    }
    return {
        "llama_port": env.get("LLAMA_PORT", "8080").strip() or "8080",
        "main_model": env.get("LLAMA_MODEL", "").strip(),
        "main_mmproj": env.get("LLAMA_MMPROJ", "").strip(),
        "gpu_backend": env.get("LLAMA_GPU_BACKEND", "auto").strip() or "auto",
        "draft_model": env.get("LLAMA_MODEL_DRAFT", "").strip(),
        "language": {
            "fields": [{"key": k, "label": label} for k, label in FLOW_SERVER_OPTION_FIELDS],
            "values": language_values,
        },
        "flow_agent": {
            "fields": [{"key": k, "label": label} for k, label in FLOW_AGENT_CONFIG_FIELDS],
            "values": flow_agent_values,
            "defaults": dict(FLOW_AGENT_CONFIG_DEFAULTS),
        },
    }


def all_server_option_keys() -> tuple[str, ...]:
    return tuple(k for k, _ in FLOW_SERVER_OPTION_FIELDS)


def all_flow_agent_config_keys() -> tuple[str, ...]:
    return tuple(k for k, _ in FLOW_AGENT_CONFIG_FIELDS)
