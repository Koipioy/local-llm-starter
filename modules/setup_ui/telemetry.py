"""Aggregate llama-server telemetry for the runtime inspector UI."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from modules.launch import PHASE_RUNNING, get_status

_FETCH_TIMEOUT = 3.0
_METRIC_LINE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+(-?\d+(?:\.\d+)?(?:e[+-]?\d+)?)$")


def _llama_base(port: str) -> str:
    return f"http://127.0.0.1:{port}"


def _fetch_text(url: str) -> tuple[str | None, str | None]:
    try:
        with urllib.request.urlopen(url, timeout=_FETCH_TIMEOUT) as resp:
            return resp.read().decode("utf-8", errors="replace"), None
    except urllib.error.HTTPError as exc:
        return None, f"{url}: HTTP {exc.code}"
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return None, f"{url}: {exc}"


def _fetch_json(url: str) -> tuple[Any | None, str | None]:
    text, err = _fetch_text(url)
    if err:
        return None, err
    try:
        return json.loads(text or "null"), None
    except json.JSONDecodeError:
        return None, f"{url}: invalid JSON"


def parse_prometheus_metrics(text: str) -> dict[str, float]:
    """Parse Prometheus exposition text; keep last value per metric name."""
    metrics: dict[str, float] = {}
    for line in (text or "").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = _METRIC_LINE.match(line)
        if not match:
            continue
        name, raw = match.group(1), match.group(2)
        try:
            metrics[name] = float(raw)
        except ValueError:
            continue
    return metrics


def _metric(metrics: dict[str, float], *names: str) -> float | None:
    for name in names:
        if name in metrics:
            return metrics[name]
    return None


def _map_slot(raw: dict[str, Any]) -> dict[str, Any]:
    next_token = raw.get("next_token") if isinstance(raw.get("next_token"), dict) else {}
    params = raw.get("params") if isinstance(raw.get("params"), dict) else {}
    slot_timings = raw.get("timings") if isinstance(raw.get("timings"), dict) else {}
    return {
        "id": raw.get("id"),
        "id_task": raw.get("id_task"),
        "is_processing": raw.get("is_processing"),
        "n_ctx": raw.get("n_ctx"),
        "n_decoded": next_token.get("n_decoded"),
        "n_remain": next_token.get("n_remain"),
        "stop_type": raw.get("stop_type"),
        "truncated": raw.get("truncated"),
        "timings": slot_timings,
        "params": {
            "max_tokens": params.get("max_tokens"),
            "temperature": params.get("temperature"),
            "lora": params.get("lora"),
        },
    }


def _format_params(n: float | int | None) -> str | None:
    if n is None:
        return None
    if n >= 1_000_000_000:
        return f"{n / 1_000_000_000:.1f}B"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    return str(int(n))


def _format_bytes(n: float | int | None) -> str | None:
    if n is None:
        return None
    size = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            if unit == "B":
                return f"{int(size)} {unit}"
            return f"{size:.1f} {unit}"
        size /= 1024
    return str(n)


def aggregate_telemetry(
    port: str,
    draft: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fetch and normalize llama-server telemetry from the host-mapped port."""
    draft = draft or {}
    base = _llama_base(port)
    errors: list[str] = []

    endpoints = {
        "props": f"{base}/props",
        "slots": f"{base}/slots",
        "models": f"{base}/v1/models",
        "metrics": f"{base}/metrics",
    }
    results: dict[str, Any] = {}

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {
            pool.submit(_fetch_json, url): key
            for key, url in endpoints.items()
            if key != "metrics"
        }
        futures[pool.submit(_fetch_text, endpoints["metrics"])] = "metrics_text"
        for future in as_completed(futures):
            key = futures[future]
            try:
                results[key] = future.result()
            except Exception as exc:  # noqa: BLE001
                results[key] = (None, str(exc))

    props, props_err = results.get("props", (None, "props fetch failed"))
    slots_raw, slots_err = results.get("slots", (None, "slots fetch failed"))
    models_resp, models_err = results.get("models", (None, "models fetch failed"))
    metrics_text, metrics_err = results.get("metrics_text", (None, "metrics fetch failed"))

    metrics_available = bool(metrics_text and not metrics_err)
    if metrics_err and "501" not in metrics_err:
        errors.append(metrics_err)
    for err in (props_err, slots_err, models_err):
        if err:
            errors.append(err)

    props = props if isinstance(props, dict) else {}
    models_data = models_resp.get("data", []) if isinstance(models_resp, dict) else []
    model_entry = models_data[0] if models_data and isinstance(models_data[0], dict) else {}
    meta = model_entry.get("meta") if isinstance(model_entry.get("meta"), dict) else {}

    draft_ctx = str(draft.get("LLAMA_CTX_SIZE", "")).strip()
    n_ctx = None
    default_settings = props.get("default_generation_settings")
    if isinstance(default_settings, dict) and default_settings.get("n_ctx") is not None:
        n_ctx = default_settings.get("n_ctx")
    elif draft_ctx.isdigit():
        n_ctx = int(draft_ctx)

    prom: dict[str, float] = {}
    if metrics_available:
        prom = parse_prometheus_metrics(metrics_text or "")

    total_slots = props.get("total_slots")
    if total_slots is None and prom:
        total_slots = _metric(prom, "llamacpp:total_slots")

    slots_list: list[dict[str, Any]] = []
    if isinstance(slots_raw, list):
        slots_list = [_map_slot(s) for s in slots_raw if isinstance(s, dict)]

    processing_from_slots = sum(1 for s in slots_list if s.get("is_processing"))

    requests_processing = _metric(prom, "llamacpp:requests_processing")
    if requests_processing is None and processing_from_slots:
        requests_processing = float(processing_from_slots)

    requests_deferred = _metric(prom, "llamacpp:requests_deferred")
    n_busy = _metric(prom, "llamacpp:n_busy_slots_per_decode")
    n_decode_total = _metric(prom, "llamacpp:n_decode_total")
    n_tokens_max = _metric(prom, "llamacpp:n_tokens_max")
    kv_cache_usage_ratio = _metric(prom, "llamacpp:kv_cache_usage_ratio")
    kv_cache_tokens = _metric(prom, "llamacpp:kv_cache_tokens")

    model = {
        "model_path": props.get("model_path"),
        "id": model_entry.get("id"),
        "n_ctx": n_ctx,
        "n_ctx_train": meta.get("n_ctx_train"),
        "n_params": meta.get("n_params"),
        "n_params_label": _format_params(meta.get("n_params")),
        "size": meta.get("size"),
        "size_label": _format_bytes(meta.get("size")),
        "total_slots": total_slots,
    }

    server = {
        "total_slots": total_slots,
        "is_sleeping": props.get("is_sleeping"),
        "requests_processing": requests_processing,
        "requests_deferred": requests_deferred,
        "n_busy_slots_per_decode": n_busy,
        "n_decode_total": n_decode_total,
        "n_tokens_max": n_tokens_max,
        "kv_cache_usage_ratio": kv_cache_usage_ratio,
        "kv_cache_tokens": kv_cache_tokens,
    }

    throughput = {
        "prompt_tokens_total": _metric(prom, "llamacpp:prompt_tokens_total"),
        "tokens_predicted_total": _metric(prom, "llamacpp:tokens_predicted_total"),
        "prompt_tokens_seconds": _metric(prom, "llamacpp:prompt_tokens_seconds"),
        "predicted_tokens_seconds": _metric(prom, "llamacpp:predicted_tokens_seconds"),
    }

    ts = float(total_slots) if total_slots else 0.0
    rp = float(requests_processing) if requests_processing is not None else 0.0
    rd = float(requests_deferred) if requests_deferred is not None else 0.0
    busy = float(n_busy) if n_busy is not None else None

    if busy is None and processing_from_slots and ts > 0:
        busy = float(processing_from_slots)

    derived: dict[str, Any] = {
        "slot_utilization": (rp / ts) if ts > 0 and requests_processing is not None else None,
        "queue_pressure": (rd / max(1.0, ts)) if requests_deferred is not None else None,
        "batching_efficiency": (busy / ts) if ts > 0 and busy is not None else None,
        "context_tokens_used": None,
        "cache_reuse_ratio": None,
        "prompt_ms_per_token": None,
        "generation_ms_per_token": None,
        "total_request_tokens": None,
    }

    return {
        "ok": True,
        "metrics_available": metrics_available,
        "model": model,
        "server": server,
        "throughput": throughput,
        "derived": derived,
        "slots": slots_list,
        "errors": errors,
    }


def _telemetry_for_agent(agent: dict[str, Any]) -> dict[str, Any]:
    port = str(agent.get("llama_port") or agent.get("draft", {}).get("LLAMA_PORT") or "8080")
    draft = agent.get("draft") if isinstance(agent.get("draft"), dict) else {}
    payload = aggregate_telemetry(port, draft)
    payload["agent_id"] = agent.get("id")
    payload["agent_label"] = agent.get("label")
    payload["llama_port"] = port
    payload["draft"] = draft
    payload["llama_healthy"] = bool(agent.get("llama_healthy"))
    return payload


def get_runtime_telemetry(agent_id: str | None = None) -> tuple[int, dict[str, Any]]:
    """Return HTTP status code and telemetry payload from current UI state."""
    status = get_status()
    agents = status.get("agents") or []

    if agent_id:
        for agent in agents:
            if str(agent.get("id")) == str(agent_id):
                if agent.get("phase") != PHASE_RUNNING:
                    return 503, {"ok": False, "error": f"Agent {agent.get('label') or agent_id} is not running"}
                if not agent.get("llama_healthy"):
                    return 503, {"ok": False, "error": f"Agent {agent.get('label') or agent_id} is not healthy yet"}
                payload = _telemetry_for_agent(agent)
                return 200, payload
        return 404, {"ok": False, "error": f"Unknown agent id: {agent_id}"}

    running = [a for a in agents if a.get("phase") == PHASE_RUNNING]
    if not running:
        return 503, {"ok": False, "error": "llama-server is not running"}

    healthy = [a for a in running if a.get("llama_healthy")]
    if not healthy:
        return 503, {"ok": False, "error": "llama-server is not healthy yet"}

    agent_payloads = [_telemetry_for_agent(agent) for agent in healthy]
    primary = agent_payloads[0]
    combined = {
        **primary,
        "agents": agent_payloads,
        "agent_count": len(agent_payloads),
    }
    return 200, combined
