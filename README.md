# Ascend Inference Server

The vision gateway serves a model catalog and routes JPEG or PNG images to configured vision workers. It forwards each worker's response body, status, and content type. See the [requirements](docs/requirements.md) and [service design](docs/inference-service-design.md) for the complete deployment plan.

## Development

Use Python 3.12 and uv.

```sh
uv sync --locked
uv run ruff format --check
uv run ruff check
uv run ty check
uv run pytest
uv build --wheel
```

GitHub Actions checks formatting and types and runs the CPU tests. It builds and smoke-tests a Linux ARM64 gateway image. Successful runs on `main` publish it to `ghcr.io/dkuav/ascend_infer_server` with the `main` and `sha-<commit>` tags. The tests use loopback or simulated worker responses. Qualify the Ascend runtimes separately on the internal 910B2 host.

## Run the gateway

Create three YAML files in the same directory. This example configures the model `helmet-det` on `worker-1`.

```yaml
# service.yaml
workers:
  worker-1: http://127.0.0.1:8001
models: models.yaml
initial_plan: placement.yaml
startup_plan: initial
auto_schedule: false
```

```yaml
# models.yaml
helmet-det:
  version: "1"
  task: detection
```

```yaml
# placement.yaml
helmet-det:
  version: "1"
  worker: worker-1
  residency: resident
```

Run `uv run inference-server --config /path/to/service.yaml`. The gateway exposes `/healthz`, `/v1/models`, and `POST /v1/vision/{model_id}/infer`. Send the image bytes with `Content-Type: image/jpeg` or `Content-Type: image/png`.

The worker contract uses `GET /internal/state` for readiness and `POST /internal/models/{model_id}/versions/{version}/infer` for inference. Readiness is a JSON object with a `models` list. Each entry includes `model_id`, `version`, and `availability` (`ready`, `cold`, or `unavailable`). The first implementation uses the configured initial placement. Ascend model execution and automatic placement are later implementation steps in the design.
