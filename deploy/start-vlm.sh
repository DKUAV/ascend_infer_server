#!/usr/bin/env bash
set -euo pipefail

read -r -a media_domains <<< "${VLLM_MEDIA_DOMAINS:-invalid.invalid}"
if [[ -z "${media_domains[0]:-}" ]]; then
    media_domains=(invalid.invalid)
fi
exec vllm serve /models/vlm --served-model-name qwen-vl --host 0.0.0.0 \
    --port 8000 --tensor-parallel-size 1 --max-model-len 8192 \
    --allowed-media-domains "${media_domains[@]}"
