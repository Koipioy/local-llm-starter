"""In-container module bootstrap.

Register modules here when adding new services that run inside the
local-llm-starter Docker image. The container entrypoint delegates to `run_container()`.
"""

from __future__ import annotations

# Modules that run inside the local-llm-starter container (in start order).
# The last module may exec into its main process (e.g. llama-server).
CONTAINER_MODULES: tuple[str, ...] = (
    "llama_server",
)


def run_container() -> None:
    """Start enabled in-container modules."""
    # Today: llama_server exec's into llama-server as PID 1.
    # Future: start background modules here, then exec the primary service.
    from modules.llama_server.runtime import main

    main()
