# Requirements for the Ascend Inference Service

The service will give internal applications access to a changing catalog of inference models on one eight-card Ascend 910B2 server. The catalog is expected to grow to 10–20 models. The first release covers about 12 small vision models and one vision-language model (VLM). The service is meant for low-latency online inference and permits scheduled downtime for model updates.

## Workloads and API behavior

- The initial vision workloads are object detection, rotated object detection, and segmentation. The VLM is part of the first release.
- Each request selects one model by its published ID. The service accepts images. For video workloads, callers are expected to select frames and submit them as individual image requests.
- Each inference endpoint returns the model backend's response in its native format. Business applications interpret the result. For a backend delivered as a model file or script, its worker handles the input preparation, output processing, and serialization needed to serve the model. Publish a request and response example for each model.
- Provide one catalog at `/v1/models` with the public model ID, task, active version, and availability. The catalog includes the VLM even though its inference endpoint routes directly to vLLM.

## Deployment and routing

Nginx is the internal entry point. It forwards vision inference to the vision service, forwards `/v1/chat/completions` directly to the standalone vLLM Ascend instance, and routes catalog requests to the model catalog. Expose the required API routes through Nginx and keep backend ports on the deployment network. Apply the internal access policy at the entry point. Disable Nginx response buffering on the chat route so streamed chunks reach clients as they arrive. [Nginx proxy documentation](https://nginx.org/en/docs/http/ngx_http_proxy_module.html#proxy_buffering)

| Execution path | Deployment unit | Model release inputs |
| --- | --- | --- |
| PyTorch with TorchNPU | Vision worker with a validated PyTorch, TorchNPU, and CANN combination | Weights, model code, and input and output processing. [TorchNPU compatibility matrix](https://github.com/Ascend/pytorch/blob/master/COMPATIBILITY.en.md) |
| OM with AscendCL | Vision worker that loads and executes the compiled model | ATC-compiled OM and any companion files, accepted input shapes, and input and output processing. Compile artifacts before deployment. [AscendCL inference guide](https://www.hiascend.com/developer/techArticles/20220527-4) |
| vLLM Ascend | Standalone HTTP service on one dedicated 910B2 card in the initial configuration | Weights, engine image, and serving settings for context length, image input, and concurrency. [vLLM Ascend installation guide](https://docs.vllm.ai/projects/ascend/en/main/getting_started/installation.html) |

Algorithm teams deliver PyTorch weights, network definitions, and reference inference code. Prefer an offline ATC-compiled OM when it passes output and performance acceptance on the target 910B2. The platform owns the OM serving code, including its input and output processing. Use a validated TorchNPU build for models that cannot meet the OM acceptance criteria. Validate the runtime images together against the host driver and firmware.

## Model placement and startup

- Provide an operator-defined initial placement for the vision catalog. It identifies the model version, worker, and residency policy for each model. Each worker is assigned to a device and a compatible runtime. The VLM has a dedicated card and a direct Nginx route.
- Let operators enable automatic placement independently of the startup plan. When enabled, the scheduler may change vision model placement and residency based on observed request volume, execution cost, queue delay, and device memory. The selected plan governs placement when automatic scheduling is disabled.
- Support resident and on-demand vision models. An on-demand model may be loaded when requested and evicted when idle to stay within its worker's memory budget. Use model and workload measurements to choose and revisit residency. Apply model-specific deadlines as placement constraints when the business confirms them.
- Save a complete placement snapshot after each successfully applied adjustment. Evaluate recorded plans over a steady observation window under comparable workloads. Keep the most recent effective plan and a verified best plan available as distinct records.
- Let operators choose to start from the initial plan or the best compatible saved plan. Validate the selected plan against the current model releases and worker inventory, then warm resident models before admitting traffic to them. Fall back to the initial plan if a saved best plan is unavailable or incompatible.

See [Inference Service Design](inference-service-design.md) for worker lifecycle, scheduling policy, and restart behavior.

## Model release and recovery

Support adding models, replacing weights, and adding models for new tasks. An operator stages the artifact and configuration, takes the affected deployment unit out of service, starts the new version, warms it up, and checks a representative request before restoring traffic. Publish the unavailable state during maintenance. A restart can affect every model hosted by the same worker, so account for that scope when grouping models.

Keep the model ID stable across compatible weight or runtime changes. Check representative outputs when changing execution paths and communicate client-visible format changes before release. Preserve the previous artifact and configuration so the operator can restore them if verification fails.

## Performance and acceptance

The business target is a response within one second. For vision inference, the proposed acceptance measure is client-observed P95 below one second under an agreed workload, from initial request transmission to receipt of the complete response. Measure cold and resident requests separately once representative models and traffic are available. Capture any per-request deadlines or queuing limits when the business confirms them. For VLM, measure time to first visible content and time to the complete response. Confirm which measure the business uses for its one-second target.

1. Verify each launch model with a representative request through Nginx. Verify rotated detection and segmentation with their native responses, and verify the VLM with actual image input and streaming.
2. Verify that the selected VLM can serve the agreed workload on one 910B2. The candidate is `Qwen/Qwen3.5-4B`. Its dedicated deployment guide covers Atlas 300I DUO and Atlas 200I Pro, so validate the target 910B2 software stack with the actual checkpoint. [Qwen model card](https://huggingface.co/Qwen/Qwen3.5-4B) · [vLLM Ascend Qwen3.5 Dense guide](https://docs.vllm.ai/projects/ascend/en/v0.30.0/tutorials/models/Qwen3.5-Dense.html)
3. Measure independent and mixed vision and VLM loads. Record end-to-end latency, sustainable request rate, timeouts, errors, and peak memory by card. Exercise the expected set of resident vision models during the mixed-load test.
4. Rehearse adding a model, replacing weights, and restoring the previous release through the normal deployment process. Verify catalog status and inference after each change.
5. Exercise on-demand load and eviction under memory pressure, then verify a cross-card move through warmup, route cutover, and drain. Confirm that a failed target load preserves the serving route.
6. Verify that successful adjustments survive a service restart. Start from both the initial and best saved plans, test with automatic scheduling enabled and disabled, and verify fallback when the saved plan is incompatible.

## Inputs needed before capacity sign-off

Peak traffic is currently unknown. The launch inventory and workload estimates will define the initial load test and the capacity the service can commit to.

| Input | What to establish |
| --- | --- |
| Launch inventory | List each model's task, available artifact or serving script, expected input, and selected execution path. |
| Vision traffic | Estimate concurrent video streams, submitted frames per second per stream, image sizes, and any still-image traffic. |
| VLM traffic | Supply representative images, prompts, and expected output lengths. Estimate concurrent usage. |
| Residency calibration | Measure cold and resident latency on representative models. Refine placement as real usage emerges, and record any model-specific deadlines the business confirms. |
| Maintenance window | Confirm whether a shared vision worker can be taken offline as a group and how long it can be unavailable. |
