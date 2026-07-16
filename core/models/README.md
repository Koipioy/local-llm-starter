# core.models — GGUF catalog & index

Discovers `.gguf` files under `MODELS_DIR`, maintains a symlink index, and validates paths for launch and `.env`.

## What it takes in

| Input | Description |
|-------|-------------|
| `MODELS_DIR` | From `.env` or `core.env.models_dir()` (default `~/models`) |
| Relative or absolute `.gguf` paths | Model/mmproj/draft selections |
| Writable `MODELS_DIR` | Optional; required to rebuild `.local-llm-index/` |

## What it does

### `index.py`

- Walks `MODELS_DIR` recursively (skips `.local-llm-index/` and dot dirs)
- Rebuilds `MODELS_DIR/.local-llm-index/` as symlinks mirroring the tree
- Exposes `iter_gguf_under(root)` and `sync_model_index(root)`

### `catalog.py`

- Lists models vs mmproj files (name heuristics: `mmproj`, `vision`, `clip`)
- Resolves a user pick to an absolute path under `MODELS_DIR`
- Validates basenames for launch (exists, no `..` traversal, `.gguf` suffix)
- Normalizes picks to relative paths for `.env` (`gguf_basename_for_env`)

## Consumers

| Consumer | Usage |
|----------|--------|
| `modules/launch.py` | Validate multi-agent payload; `sync_model_index` before compose up |
| `start.py` | Same index sync for single-LLM mode |
| `modules/llama_server/runtime.py` | Uses `.local-llm-index` via `resolve_model_path` (in-container) |
