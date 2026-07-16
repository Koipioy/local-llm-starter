"""Repository root and standard file locations."""

from __future__ import annotations

import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV_FILE = os.path.join(ROOT, ".env")
ENV_EXAMPLE = os.path.join(ROOT, ".env.example")
UI_STATE_FILE = os.path.join(ROOT, ".local-llm-starter-ui-state.json")
