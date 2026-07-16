"""Setup UI server configuration."""

from __future__ import annotations

import os

from core.paths import ROOT, UI_STATE_FILE

STATE_FILE = UI_STATE_FILE


def ui_host() -> str:
    return os.environ.get("LOCAL_LLM_UI_HOST", "127.0.0.1").strip() or "127.0.0.1"


def ui_port() -> int:
    raw = os.environ.get("LOCAL_LLM_UI_PORT", "8765").strip()
    try:
        return int(raw)
    except ValueError:
        return 8765
