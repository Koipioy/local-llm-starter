# local-llm-starter

Run a local **llama-server** in Docker with CPU, NVIDIA CUDA, or Vulkan GPU backends. Supports a single model from `.env` or multiple models via a JSON agents file.

## Prerequisites

- Docker (with Compose v2)
- Python 3.10+
- GGUF models in a directory on your host (default `~/models`)

For GPU offload:

- **NVIDIA**: [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)
- **Vulkan (AMD/Intel)**: `/dev/dri/renderD*` accessible to your user

## Quick start

```bash
cp .env.example .env
./start.py
```

The setup UI opens in your browser (default `http://127.0.0.1:8765/`). Select a model, configure options, then click **Run in Docker**.

### CLI without UI

Start from an existing `.env` (requires `LLAMA_MODEL`):

```bash
./start.py --use-env
```

## Multi-agent start

Copy and edit the example agents file, then:

```bash
./start.py --agents agents.example.json
```

Each agent gets its own container and host port. Per-agent env files are written to `.local-llm-agents/`.

## GPU backend flags

```bash
./start.py --nvidia          # force CUDA image
./start.py --vulkan          # force Vulkan image
./start.py --cpu             # force CPU image
./start.py --build-mode no-cache
```

Leave **GPU layers** (`LLAMA_NGL`) blank in `.env` to auto-set `999` on GPU backends or `0` on CPU.

## Stop containers

```bash
./start.py --stop
```

## Configuration reference

| Env var | Default | llama-server flag |
|---------|---------|-------------------|
| `LLAMA_MODEL` | (required) | `-m` |
| `LLAMA_PORT` | `8080` | `--port` (host maps to container `:8080`) |
| `LLAMA_CTX_SIZE` | (empty) | `--ctx-size` |
| `LLAMA_BATCH_SIZE` | (empty) | `--batch-size` |
| `LLAMA_NGL` | `0` | `-ngl` |
| `LLAMA_NP` | `1` | `-np` |
| `LLAMA_SPEC_TYPE` | `0` | `--spec-type draft-mtp` when `1` |
| `LLAMA_SPEC_DRAFT_N_MAX` | `1` | `--spec-draft-n-max` |
| `LLAMA_MODEL_DRAFT` | (empty) | `--model-draft` |
| `LLAMA_MMPROJ` | (empty) | `--mmproj` |
| `LLAMA_VISION` | `0` | enables mmproj attachment |
| `LLAMA_GPU_BACKEND` | `auto` | selects Docker image (cpu / nvidia / vulkan) |

## Project layout

```
core/              # env, config, GPU detection, model catalog, compose helpers
modules/
  llama_server/    # in-container llama-server argv builder + exec
  launch.py        # multi-agent validation and Docker launch
  setup_ui/        # web UI for model selection and configuration
  container.py     # in-container module bootstrap
docker/llama/      # Dockerfiles (cpu, cuda, vulkan) + entrypoint
docker-compose.yml
start.py
```

## Troubleshooting

View container logs:

```bash
docker compose logs -f local-llm
```

For multi-agent:

```bash
docker compose -f docker-compose.yml -f docker-compose.agents.generated.yml logs -f
```

Stop via compose:

```bash
docker compose down
```

If model load fails, verify `MODELS_DIR` in `.env` points to the directory containing your `.gguf` files and that `LLAMA_MODEL` is a valid relative path under it.
