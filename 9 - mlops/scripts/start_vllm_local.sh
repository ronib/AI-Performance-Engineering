#!/usr/bin/env bash
#
# Local development stand-in for start_vllm.sh.
# Runs vLLM on CPU (via the prebuilt x86_64 CPU image, emulated on Apple Silicon)
# with a small model, so the agent / Grafana / Langfuse pieces can be built
# and tested end-to-end without an H100.
#
# NOTE: This is NOT representative of Phase 1 performance numbers.
# The real Qwen3-30B-A3B-Instruct-2507 config must be run via start_vllm.sh
# on the H100 (Nebius) for any reported latency/throughput/eval results.

set -euo pipefail

MODEL="Qwen/Qwen3-0.6B"

exec docker run --rm \
    --platform linux/amd64 \
    -p 8000:8000 \
    --shm-size=4g \
    vllm/vllm-openai-cpu:latest-x86_64 \
    --model "$MODEL" \
    --host 0.0.0.0 \
    --port 8000