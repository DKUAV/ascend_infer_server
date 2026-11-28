# Model onboarding and device qualification

Keep the algorithm team's original inference script, versioned weights, and representative inputs and outputs. Use isolated environments for PyTorch export, offline CANN compilation, and service execution. The supplied tools support a static single-input NCHW OM path. The Worker codec contract handles tensor and response formats that vary by model.

## Export and compile

Expose an importable factory that takes the checkpoint path and constructs the reference PyTorch network. Run the export command in the algorithm environment. Run compilation in a compatible CANN environment with `atc` available.

```sh
inference-model export-onnx --factory helmet.network:load_model --checkpoint model.pt \
  --output model.onnx --input-name images --shape 1 3 640 640
inference-model compile-om --onnx model.onnx --output model.om \
  --input-name images --shape 1 3 640 640 --soc Ascend910B2
```

Stage the exported artifact, adapter, and warmup sample on a dedicated Worker. Validate user-visible outputs against the reference before promoting the OM. Use the TorchNPU path when conversion, accuracy, or performance fails its release criteria. Run the Worker with a measured memory budget before admitting production traffic.

## Measure the worker and generate a candidate

Start a standalone worker on an exclusive card outside the gateway's worker inventory. Bind its HTTP port to loopback and keep its configured models disabled until profiling. Put the intended release in its manifest. Start with capacity estimates appropriate for the isolated measurement, then replace them with qualified values before production. Use a host telemetry command for the assigned card that prints a single integer giving free device memory in bytes. This can wrap the site's Ascend monitoring tool.

```sh
inference-model profile --worker http://127.0.0.1:8001 --model helmet --version 1 \
  --sample warmup.jpg --output helmet-profile.yaml --repetitions 20 \
  --memory-command ./read-device-free-bytes 7
```

The command samples available memory during load, warmup, and inference, and derives service time from the Worker counters. Check sampled peaks against device profiling when qualifying the model and allow headroom for allocations between samples. Exercise representative images and actual input sizes. A sample profile supports planning and the target Worker performs the final memory admission.

Copy the qualified values into the gateway model `profile` and the runtime manifest before generating a placement. Set the same `artifact_release` in both model entries. Use the digest of the deployed model artifact or an immutable identifier for the bundle containing the artifact, adapter, and companion files. Run `inference-plan --config service.yaml --output candidate.yaml`. Validate the proposed layout under mixed vision and VLM load, then approve it as `placement.yaml`.
