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

GitHub Actions runs CPU tests and validates Compose. The Docker integration suite sends binary inference requests through Nginx, the gateway, and a Worker with a test model. It verifies unbuffered SSE from a test VLM upstream, route recovery after a Worker outage, and automatic restarts after an adapter crash or stall. The suite also verifies that repeated failures suspend only the affected release. Run it locally with `uv run pytest -q tests/integration/stack.py` after building one wheel under `dist/`, with Docker running. Pull requests and pushes to `main` skip CI when they only change `README.md` or files under `docs/`. Pull requests also build and check the Linux ARM64 gateway and Worker images. Pushes to `main` run the test job only.

To publish images from `main`, run the CI workflow manually with `main` selected. A successful run publishes `ghcr.io/dkuav/ascend_infer_server` and `ghcr.io/dkuav/ascend_infer_server-worker` with a tag such as `0.0.1.dev11-gddf31936fed5`. The tag combines the Hatch VCS version of the wheel shared by both images and the first 12 characters of the selected commit SHA. Both images record the exact wheel version and full commit SHA in their OCI version and revision labels.

Push a Docker-compatible Git version tag beginning with `v`, such as `v0.1.0` or `v0.1.0-rc.1`, to publish both images with the same tag. Version tags trigger CI even for a documentation-only commit. Qualify the Ascend runtimes separately on the internal 910B2 host.

Both images must pass their checks before either image is pushed to GHCR. Use a tag after the whole workflow succeeds.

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

The worker contract uses `GET /internal/state` for readiness and `POST /internal/models/{model_id}/versions/{version}/infer` for inference. Readiness is a JSON object with a `models` list. Each entry includes `model_id`, `version`, and `availability` (`ready`, `cold`, or `unavailable`). This minimal configuration uses an externally managed worker. Add `worker_inventory` and measured model profiles to let the gateway manage residency and placement.

## Deploy on the Ascend host

The [Compose files](deploy/compose.yaml) allocate card 0 to vLLM, cards 1–4 and 7 to OM, and cards 5–6 to TorchNPU. Install a compatible host driver and Ascend Docker Runtime. Set `VLLM_IMAGE` to the verified A2 image and place its weights under `MODELS_DIR/vlm`. Supply `CONFIG_DIR`, `MODELS_DIR`, and `ADAPTERS_DIR` as host directories. The versioned manifests under `deploy/config` are an empty starting point. Replace the example NPU memory budgets with measured values. Nginx listens on loopback port 8080 by default and applies the mounted IP allowlist. Set `INFERENCE_BIND` and `INFERENCE_ACCESS_FILE` to match the site's internal interface and caller networks.

For each vision release, declare the public version, `artifact_release`, and measured `profile` in `models.yaml`. Each compatible worker manifest lists the same ID, version, and `artifact_release`, along with the artifact path, warmup `sample`, `adapter`, and memory budget. Use an immutable artifact or bundle identifier, such as `sha256:<digest>`, and publish a fresh identifier whenever the deployment files for that model change. A profile names the runtime and includes `resident_bytes`, `load_bytes`, `workspace_bytes`, and `service_seconds`. Absolute model paths refer to the container mount under `/models`. The `residency` field in a worker manifest controls standalone startup. A managed deployment applies the gateway placement instead.

Use inline image data for VLM requests by default. For deployments that fetch remote images, set `VLLM_MEDIA_DOMAINS` to the trusted hostnames separated by spaces. vLLM disables media redirects and vision workers use an isolated Compose network. [vLLM media URL controls](https://docs.vllm.ai/en/stable/usage/security/#4-restrict-domains-access-for-media-urls)

An OM adapter factory is a trusted Python `module:factory` under the adapters mount. It takes the `.om` path and returns an object implementing `prepare(image)` and `finish(image, outputs)`. Provide input bytes in graph index order and return a `Prediction` with the native result bytes and media type. The bundled executor handles static OM tensor buffers; model-specific resize, normalization, and output decoding belong to the codec. A TorchNPU factory takes the checkpoint path and the logical `npu` device string and returns an object implementing `predict(image)` and `close()`. Package its network definition and Python dependencies with the adapter or a compatible derivative of the worker image.

Follow the [model onboarding guide](docs/model-onboarding.md) to export and compile OM artifacts and measure each release. Generate the initial allocation with `inference-plan --config /path/to/service.yaml --output /path/to/candidate.yaml`. Review and approve it as `placement.yaml`. Set `startup_plan: best` to restore a compatible verified revision, and `auto_schedule: true` to allow the service to apply measured changes. The placement store and worker fault counters use persistent Compose volumes.

Compose uses `WORKER_IMAGE` as the shared Worker image release identifier. Pin it by digest for exact reproducibility. For workers deployed outside this Compose setup, set `image_release` in each worker's gateway inventory entry and in its worker manifest. Best-plan scoring and restoration require matching artifact and image identifiers for every planned instance. A deployment with missing or mismatched identifiers can start from its initial placement and qualify a new best plan once the identifiers match.

Authenticate Docker to GHCR with access to the image packages. Set `API_IMAGE` and `WORKER_IMAGE` to full image references with the same approved release tag or manual build tag. Pull the images before starting or updating the stack.

```sh
export API_IMAGE=ghcr.io/dkuav/ascend_infer_server:v0.1.0
export WORKER_IMAGE=ghcr.io/dkuav/ascend_infer_server-worker:v0.1.0
docker compose -f deploy/compose.yaml config --quiet
docker compose -f deploy/compose.yaml pull
docker compose -f deploy/compose.yaml up -d
```

Verify model outputs against the reference images, measure cold and resident timings under mixed load, and check watchdog recovery on the target server. The [service design](docs/inference-service-design.md#implementation-and-verification-sequence) lists the acceptance cases.

## Application logs

Follow the gateway and card 5 together with `docker compose -f deploy/compose.yaml logs -f api torch-5`. Each vision inference response handled by the gateway includes an `X-Request-ID` on success and on handled errors. Search for `request_id=<value>` in both services to find the routed model version, worker, HTTP status, and elapsed time. Callers may supply an ID of 1–64 ASCII letters, digits, dots, underscores, or hyphens. The gateway generates an ID for missing or invalid values.

Compose writes application logs to stderr at `INFO` and to each service's persistent `/state/logs` directory at `DEBUG`. The files are `gateway.log` for the API, and `worker.log` and `supervisor.log` for each worker service. Loguru rotates each file at 10 MiB and keeps five ZIP archives. For example, use `docker compose -f deploy/compose.yaml exec torch-5 tail -n 100 /state/logs/worker.log` to inspect card 5. Set `INFERENCE_CONSOLE_LOG_LEVEL` and `INFERENCE_FILE_LOG_LEVEL` independently to change verbosity. For standalone processes, set `INFERENCE_LOG_DIR` to enable file output.

The console uses Minifly's colored `minimal` layout by default. Set `INFERENCE_CONSOLE_LOG_FORMAT=compact` for the pipe-delimited layout. The same event appears as follows in the two console layouts and in the plain UTF-8 file.

```text
12:34:56 [WARN] [worker] Model unavailable (device.py:42)
12:34:56 | WARNING  | [worker] device.py:42 - Model unavailable
2026-11-28 12:34:56.789 | WARNING  | inference-server:worker | inference_server.worker.device:predict:42 - Model unavailable
```
