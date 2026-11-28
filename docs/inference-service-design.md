# Ascend Inference Service Design

The first deployment serves about 12 vision models and one VLM to internal applications on an eight-card Ascend 910B2 server. Vision workers have fixed device and runtime assignments. The vision scheduler can change which model versions run on those workers and which stay resident. Operators choose the startup plan and whether to enable automatic scheduling. See [Requirements for the Ascend Inference Service](requirements.md) for the release scope and acceptance targets.

## Service topology

```text
Internal clients → Nginx
  ├─ POST /v1/chat/completions      → vLLM Ascend → dedicated NPU
  ├─ GET  /v1/models               → Vision API and model catalog
  └─ POST /v1/vision/{model_id}/infer → Vision API → vision worker → assigned NPU

Vision scheduler → worker load and unload operations
                 → versioned routing and placement state
```

Use Docker Compose for Nginx, the vision service, the vision workers, and vLLM. Run the vision HTTP API, catalog, and scheduler in one CPU service with one routing-state owner. Start with one worker container and one worker process per active vision card. Each worker uses one runtime image and can host multiple models. The API reads its current routing table in memory. It can serve requests while the scheduler is observing load or preparing a change. Keep backend ports on the deployment network. Mount model artifacts read-only and place the scheduler database on persistent local storage. Validate the worker images together against the host driver and firmware. [Compose startup and health checks](https://docs.docker.com/compose/how-tos/startup-order/) · [vLLM Ascend installation](https://docs.vllm.ai/projects/ascend/en/main/getting_started/installation.html)

| Logical cards | Proposed starting allocation |
| --- | --- |
| 0 | One dedicated vLLM Ascend instance. Validate the selected Qwen model with image input, streaming, and representative concurrency. |
| 1–4 | One OM worker per card, assuming most launch models qualify for OM. |
| 5–6 | One TorchNPU worker per card. Group models by dependencies, memory, and maintenance scope. |
| 7 | Flexible capacity for qualification, migration headroom, or the first group that hits a capacity limit. |

The card indices illustrate the initial layout. Bind them to the actual device inventory in deployment configuration. Assign the flexible card a compatible worker image before making it available to the scheduler. Use measured memory and mixed-load performance to set the OM and TorchNPU split.

## Python tooling and packaging

Use the Luciole `minifly` project as the reference for Python tooling. Target Python 3.12 to match the Luciole Ascend worker base. Manage project and development dependencies with `uv` and commit `uv.lock`. Add only the dependencies the inference service needs and preserve the validated device runtime versions in the worker images.

- **Formatting and linting.** Configure Ruff with `target-version = "py312"` and double quotes. Keep its default checks for unused imports and f-strings without placeholders. [Ruff configuration](https://docs.astral.sh/ruff/configuration/)
- **Type checking.** Include `ty` in the development dependency group and run it against the annotated Python source.
- **Packaging.** Build the `src/inference_server` package with Hatchling. Use `hatch-vcs` for Git-derived versions and generate `src/inference_server/_version.py` at build time. Build the release wheel from a checkout with Git metadata and use it in the API and worker images. [Hatch VCS](https://github.com/ofek/hatch-vcs) · [uv build guide](https://docs.astral.sh/uv/guides/package/)

```sh
uv run ruff format --check
uv run ruff check
uv run ty check
uv build --wheel
```

## Model artifacts and runtime interfaces

Algorithm teams deliver `.pt` weights, the network definition, and runnable reference inference code. Capture representative inputs and outputs before conversion. Record the model ID and version, task, artifact and runtime image, tensor input and output specifications, processing settings, and reference samples in the release metadata.

- **OM path.** Export the network to ONNX and compile it offline for the target Ascend device with ATC. Use the algorithm code for export and as an output reference. The online OM worker runs platform-owned code. A shared AscendCL executor loads the model, manages device buffers, executes the graph, and releases resources. Platform-owned processors implement image preparation and output decoding for compatible model families. Validate resize and padding, channel order, normalization, thresholds, and coordinate or mask restoration. Promote to OM after comparing final business results with the reference and measuring end-to-end latency on the 910B2. [Ascend small-model migration guide](https://www.hiascend.com/developer/techArticles/20260227-1?envFlag=1)
- **TorchNPU path.** Wrap the supplied inference code in a thin adapter and qualify it on the target 910B2. Make the network and dependencies available in the worker image. Use this path for models whose OM conversion, result validation, or performance misses release criteria. [TorchNPU compatibility matrix](https://github.com/Ascend/pytorch/blob/master/COMPATIBILITY.en.md)
- **Worker interface.** Give the vision worker one `predict(image)` contract for a loaded model. A small Python protocol is sufficient. Reuse an adapter for artifacts with the same processing and tensor contract. Add an adapter when a model family needs different processing. A weight change creates a versioned artifact and configuration entry, with export and compilation repeated for OM.

One active release defines each model's runtime. The scheduler can move or replicate that release on workers with compatible runtime and dependencies. A runtime change goes through the model release process. vLLM serves its own HTTP API and streaming response on its dedicated card. [vLLM Chat API](https://docs.vllm.ai/en/stable/serving/online_serving/openai_compatible_server/)

During a model release, suspend placement changes for the affected model and worker. Stage the new version and its placement baseline, take the affected deployment unit out of service, then load, warm, and check the new version before restoring traffic. A shared worker restart can take several models offline. Restore the previous configuration and artifacts if validation fails. A saved placement from an earlier release cannot select a different model version during startup.

## Vision request handling and model residency

The vision endpoint accepts one image and one model ID per request. Video callers submit selected frames as ordinary image requests. The API resolves the model ID to the active version and worker from a single routing revision. It tracks admitted requests against that revision and forwards the worker response in its native format. The catalog lists public model ID, task, version, and availability for vision and the VLM. A callable on-demand vision model can be labeled `cold` to signal that its first request may include a load.

Each worker owns the queue and concurrency limit for its card. Start with one active inference per worker as a measurement baseline. Increase concurrency only after testing memory and tail latency. Bound queue admission and carry any applicable request deadline to the worker. A queued request that expires can be discarded. An executing request retains its reference to the loaded model until device work completes. Report routing or readiness failures through the service error contract. Keep model results in their native response format.

| Residency policy | Worker behavior |
| --- | --- |
| `resident` | Load and warm the model before admitting traffic. Keep it loaded while the placement is active. |
| `on_demand` | Load and warm on the first eligible request. Share one load attempt among concurrent requests for that version. Keep it loaded while there is room, then evict an idle on-demand model when capacity is needed. |

The worker owns the actual load, execution, and eviction state. Budget from measured loaded memory, load peaks, and inference workspace at supported image sizes and concurrency. Reserve capacity for operations already admitted. Serialize changes to residency on a card and evict only models with no queued or executing work for that version. Start with the least recently used eligible model. For OM, unload the model and release the buffers the executor owns. For TorchNPU, qualify repeated unload and reload on the actual worker stack before enabling eviction. `empty_cache()` releases unused allocator cache, so validate that the application releases its live model and tensor references. [AscendCL model unload guide](https://www.hiascend.com/developer/techArticles/20231020-1?envFlag=1) · [TorchNPU memory management](https://github.com/Ascend/pytorch/blob/master/torch_npu/npu/memory.py)

Keep the launch models resident where they fit with execution headroom. Use on-demand placement where capacity requires it, and treat the initial assignments as provisional. Measure cold-start latency separately from resident inference. Check the effect of cold loads on colocated models during mixed-load tests. If a load would exceed the worker's memory budget or an applicable request deadline, return a temporary capacity or deadline error.

## Model fault isolation and worker recovery

| Failure | Recovery |
| --- | --- |
| Individual request fails | Return the request error and record the cause. Treat a client deadline, invalid image, or capacity rejection as a request outcome. Detect a worker stall using a separate device execution progress check. |
| One model fails to load or repeatedly fails during inference | Mark that model version unready on the affected worker. Continue serving healthy colocated models. Route new requests to a ready replica of the same version when available. After device work for the failed instance completes, attempt a bounded unload, reload, and warmup. Restore its route after validation. |
| Worker process crashes, device execution stalls persistently, or the NPU context fails irrecoverably | Remove the worker's routes and restart only its container. Restore each model's route as its readiness is confirmed, starting with the configured resident models. |

The vision API uses worker and model readiness to decide where to admit traffic. Docker's restart policy handles container exit. Use a watchdog that can terminate a persistently stalled worker process even if the worker's HTTP handlers or device thread are blocked. Set the watchdog timeout from observed device execution progress and supported workloads. [Docker health checks](https://docs.docker.com/reference/dockerfile/#healthcheck) · [Docker restart policies](https://docs.docker.com/engine/containers/start-containers-automatically/)

Limit recovery attempts. When repeated worker crashes can be traced to the same model version, suspend loading that version across worker restarts and exclude it from new placements until an operator resolves the fault. Record the model version, worker, device, and last operation so a repeated failure can be investigated.

## Generating the initial placement

Generate a candidate `initial_plan` during model onboarding, once the launch models and the worker inventory are available. An operator reviews the candidate and saves it as the startup baseline after validation. This workflow is available with automatic scheduling disabled.

1. **Profile each model version on the target 910B2.** Use its intended runtime image and representative inputs. Record runtime and dependency constraints, the incremental device memory peak from load through warmup, resident memory, inference workspace at the intended concurrency, and measured service time and throughput. Profile a replacement artifact before reusing its placement budget.
2. **Fit memory first, then balance estimated load.** Place models with the fewest compatible workers or the largest memory footprints first. For each candidate card, check the resident set plus inference workspace and headroom. Also check that the models can load and warm up in sequence alongside the models already resident. Among feasible cards, prefer the one with the lowest estimated execution load. Use estimated request rate multiplied by measured service time. When launch traffic is unknown, use the same representative request rate for each model and record that assumption.
3. **Validate and save the baseline.** Keep models resident where they fit. Under memory pressure, evaluate on-demand placement and measure cold-start latency and its impact on colocated models. Report models that have no feasible placement for review. Replay a mixed workload across the candidate layout, check per-card memory and client-observed latency, then save the approved model versions, worker assignments, and residency policies to `initial_plan`.

The approved plan supplies a measured startup baseline. After startup, the scheduling loop can refine it using actual request rates and observed contention when `auto_schedule` is enabled.

## Startup and scheduling controls

Keep worker topology and the initial plan in deployment configuration. The startup interface uses three settings.

```yaml
initial_plan: deploy/placement.yaml
startup_plan: initial
auto_schedule: false
```

| Setting | Meaning |
| --- | --- |
| `initial_plan` | Operator-approved baseline. For each model, record the deployed version, primary worker, any configured replicas, and residency policy. The worker inventory maps worker IDs to cards and runtimes. |
| `startup_plan` | `initial` selects the operator baseline. `best` selects the highest-ranked compatible saved plan, with fallback to the initial plan. |
| `auto_schedule` | `true` allows the scheduler to apply placement changes after startup. `false` fixes placement to the chosen plan. Workers follow the residency policies in that plan, including on-demand loads where configured. |

The example defaults to the operator plan with automatic changes disabled for first deployment. The service can collect metrics and calculate proposed moves in either setting.

## Automatic placement policy

Use one periodic scheduling loop for all eligible vision workers. Collect offered request rate by model, including rejections, plus execution time, queue delay, client-facing latency, cold starts, errors, and timeouts. Measure worker memory headroom and available execution capacity. A first estimate of a model's demand is its request rate multiplied by its measured worker service time. Use the observed queue and latency data to decide when the estimate warrants action.

1. Detect a sustained overload or memory pressure across observation windows. A short load spike can be handled within the worker's admission budget.
2. Find a compatible worker with enough observed and reserved memory for the candidate model, including warmup and migration overlap. Check that the target has room in its execution budget. Honor any explicit residency and deadline constraints before considering performance gains. Use the shared latency target to guide placement decisions for other models.
3. Prefer one small change that improves the expected bottleneck. Make a model resident when repeated cold starts cause delays and the assigned worker has room. Consider on-demand placement for an idle model under memory pressure using measured cold-start cost and any explicit deadline. Move a busy model away from a congested worker or add a warmed replica when a single worker cannot sustain the model's traffic. Route between ready replicas of the same version, starting with round robin.
4. Apply at most one change per evaluation round. Require a minimum expected improvement and wait through a cooldown before reconsidering the affected model. Confirm the effect with measured traffic before promoting the new plan to best.

If the available capacity cannot improve the layout within its constraints, retain the active plan and report the limiting resource. Expose the candidate, estimated gain, and constraint checks in the scheduling log. Set window lengths and thresholds from replay and mixed-load tests. The aim is for placement to stabilize under sustained demand and adjust when workload patterns change. [Stabilization windows and tolerance](https://kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/#stabilization-window)

## Applying and saving a placement change

1. The scheduler asks the target worker to reserve memory, load the same model version, and warm it with a representative sample. The source continues serving traffic during preparation. Require the target to report readiness before committing the move.
2. Save the full new placement snapshot and advance the active revision in one local SQLite transaction. The snapshot includes placements, versions, residency policies, the reason for the change, and the compatible deployment revision. The single routing-state owner publishes the committed revision for new admissions. A failed load or transaction leaves admissions on the previous route. [SQLite transactions](https://www.sqlite.org/transactional.html)
3. Let requests admitted under the prior route finish. The API tracks these requests through forwarding, and the source worker tracks queued and executing operations through device completion. Once the old route has drained, unload that model on the source if the new placement has no use for it. Use idempotent load and unload operations keyed by model version and placement revision so interrupted changes can be reconciled.

Keep planned placement in snapshots. Per-request cache loads and evictions are runtime observations. If temporary capacity for both copies is unavailable, defer the automatic move. An operator can change placement during a maintenance window.

On service restart, choose the plan dictated by `startup_plan`, validate it, and reconcile with models currently reported by the workers. Reuse compatible loaded models and warm the required resident models before opening their routes. Workers finish queued and executing operations before any unload. This also lets the service recover when it stops between persisting a revision and publishing its routes.

## Selecting the best saved plan

Store each effective revision as soon as it is committed. Track the latest effective revision and the best verified revision separately. Keep the initial plan eligible for evaluation as the comparison baseline.

Evaluate a stable observation window after a change. Compare plans for the same deployed model versions and compatible worker topology under similar offered request rates, model mix, and input sizes. Use an agreed load replay when live traffic cannot provide a comparable window. Require sufficient samples for the models that drive the decision. A candidate must meet the device headroom requirement and the agreed latency and error targets. Compare the share of offered requests that fail or exceed the applicable latency target, then the worst per-model P95 relative to its target and the cold-start rate. Use the shared service target for models without a confirmed individual target. Keep the previous best when a new plan has insufficient evidence or only a marginal improvement.

Fingerprint the catalog and worker inventory, including model versions, `artifact_release`, Worker `image_release`, and memory budgets. Workers report their release identifiers alongside readiness. Score a plan only when every planned instance reports matching identifiers throughout the observed window and satisfies readiness at evaluation. When starting with `best`, look up the highest-ranked verified plan under the current fingerprint and refresh readiness and identifiers after warming resident models. Use the initial plan if an identifier is missing or mismatched, a saved plan is ineligible, or warmup fails. A deployment can collect new verified scores once its reported releases match the declarations. Apply automatic changes after startup only when the flag is enabled.

## Implementation and verification sequence

| Step | Verification |
| --- | --- |
| 1. Establish the baseline deployment | Start Nginx, one OM worker, one TorchNPU worker, and the dedicated vLLM. Exercise detection, rotated detection, segmentation, and actual VLM image input. Verify native results and capture per-model memory and latency. |
| 2. Qualify worker residency | Fit multiple models on a card, force memory pressure, and measure warm and cold latency. Verify that concurrent cold requests share one load, an in-use model stays loaded, and repeated cycles reclaim enough memory. Begin with OM and qualify TorchNPU separately. |
| 3. Generate and validate the initial placement | Use the launch model profiles to generate a candidate. Check compatibility, sequential warmup, and memory headroom under mixed load. Verify that infeasible models are reported. Save the approved plan and start from it with automatic scheduling disabled. |
| 4. Qualify migration and persistence | Move a model manually through warmup, route commit, and drain. Test target warmup failure, persistence failure, and restart before and after cutover. Verify the active route, saved snapshot, and startup behavior for `initial`, `best`, and an incompatible saved plan. |
| 5. Observe scheduling recommendations | Replay sustained shifts and short spikes in vision load while the VLM is active. Confirm that recommended moves protect P95 and headroom and converge to a stable placement for steady traffic. |
| 6. Enable automatic placement | Repeat the replay with automatic changes enabled. Verify that each effective plan is saved, sample windows qualify the best plan, and restarting from `best` reproduces the selected placement with scheduling enabled or disabled. |

Inject a model load or inference failure with two models on the same worker and verify that the healthy model remains available. Test a worker crash and a device execution stall, then verify route withdrawal, single-container recovery, and per-model readiness. Repeat a crash attributed to the same model version and verify that recovery skips that version.

Start calibration with the launch model inventory, representative image sizes, and video send rates. Use measured request latency and traffic patterns to refine residency after deployment. Add any model-specific deadlines as the business defines them. The VLM verification uses the actual checkpoint and host software stack. Confirm whether its one-second target applies to first visible content or the complete response.
