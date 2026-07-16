# modules/llama_server — llama-server runtime

In-container module that turns `LLAMA_*` environment variables into a `llama-server` process. Replaces PID 1 via `exec` when started with `--exec`.

## What it takes in

### Environment variables

| Variable | Required | Default | Purpose |
|----------|----------|---------|---------|
| `LLAMA_MODEL` | Yes | — | Main `.gguf` (relative to `LLAMA_MODELS_ROOT` or absolute) |
| `LLAMA_MODELS_ROOT` | No | `/models` | Models mount inside container |
| `LLAMA_PORT` | No | `8080` | Listen port **inside** container |
| `LLAMA_CTX_SIZE` | No | model default | `--ctx-size` |
| `LLAMA_BATCH_SIZE` | No | `2048` | `--batch-size` |
| `LLAMA_NGL` | No | — | `-ngl` (compose/GPU overlays often set `999`) |
| `LLAMA_NP` | No | — | `-np` parallel slots |
| `LLAMA_SPEC_TYPE` | No | `1` in legacy; playground sets `0`/`1` | MTP on → `--spec-type draft-mtp` |
| `LLAMA_SPEC_DRAFT_N_MAX` | No | — | `--spec-draft-n-max` |
| `LLAMA_MODEL_DRAFT` | No | — | `--model-draft` |
| `LLAMA_VISION` | No | `0` | When `1`, attach `--mmproj` |
| `LLAMA_MMPROJ` | No | — | Explicit mmproj path (over auto-detect) |
| `LLAMA_SLOT_SAVE_PATH` | No | — | `--slot-save-path` |
| `LLAMA_SLOT_PROMPT_SIMILARITY` | No | — | `-sps` |

`--metrics` is always passed so the runtime inspector can poll `GET /metrics`. `--jinja` is always passed so thinking models expose separate `reasoning_content` in chat completions.

Set by Docker Compose from host `.env`. Host `LLAMA_PORT` maps to container port `8080` via compose; inside the container `LLAMA_PORT` should remain `8080`.

### CLI (`python3 -m modules.llama_server`)

| Flag | Description |
|------|-------------|
| `--models-root` | Override `LLAMA_MODELS_ROOT` |
| `--exec` | `execvp` into `llama-server` (container entrypoint uses this) |
| `--vision-default` | Treat unset `LLAMA_VISION` as enabled |
| `--port-env`, `--model-env`, `--vision-env` | Alternate env key names (advanced) |

Without `--exec`, prints the argv string to stdout (debug).

### Filesystem

- `/models` (or `--models-root`) read-only volume with `.gguf` files
- Optional `MODELS_DIR/.local-llm-index/` symlinks (synced on host before launch)

## What it does

| Step | Function |
|------|----------|
| Resolve model path | `resolve_model_path()` — absolute, relative, index, basename |
| Draft model | `_draft_model_argv()` → `--model-draft` if file exists |
| Server flags | `server_extra_args()` — ctx, ngl, MTP, np, slot save |
| Vision | `find_mmproj()` from env or heuristic next to model file |
| Build argv | `build_server_argv()` |
| Run | `main()` → `os.execvp("llama-server", ...)` when `--exec` |

Entrypoint: `docker/llama/entrypoint.sh` → `python3 -m modules.llama_server --exec --models-root /models`.

## What it returns

### With `--exec`

Does not return to Python — process becomes `llama-server` listening on `0.0.0.0:LLAMA_PORT`.

**External API** (OpenAI-compatible HTTP):

- `GET /v1/models`
- `POST /v1/chat/completions`
- etc. (whatever llama.cpp server exposes)

Healthcheck: `curl -sf http://127.0.0.1:8080/v1/models`.

### Without `--exec`

Stdout: space-separated `llama-server` arguments, e.g.

```
-m /models/foo.gguf --host 0.0.0.0 --port 8080 -ngl 999 --ctx-size 8192
```

### Errors

- Missing `LLAMA_MODEL` → stderr + exit `1`
- Model file not found → stderr + exit `1`
- Vision on but no mmproj → warning on stderr; server may still start without vision

## Files

| File | Role |
|------|------|
| `runtime.py` | Path resolution, argv builder, `main()` |
| `__main__.py` | `python3 -m modules.llama_server` entry |

## Dependencies

- `llama-server` binary on `PATH` (installed in `docker/llama` image)
- No imports from `core/` at runtime (self-contained for container); path logic duplicates index layout conventions

## Registering alongside future modules

When adding another in-container service, start it from `modules/container.py` **before** `llama_server` exec's, or run llama-server as a supervised child instead of PID 1.
