#!/usr/bin/env bash
# Run the L6 assignment end-to-end on a GPU box (H100 or L40S).
#
#   bash run_gpu.sh            # full: install, pre-flight, smoke test, official run
#   bash run_gpu.sh preflight  # stop after the self-checks (no model download)
#
# Use a FRESH virtualenv — vLLM pins its own torch build.
set -euo pipefail
cd "$(dirname "$0")"

MODEL="Qwen/Qwen2.5-7B-Instruct"
STAGE="${1:-all}"

# ---------------------------------------------------------------- 1. environment
if [ ! -d .venv ]; then
  python3 -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

nvidia-smi
python - <<'PY'
import torch
cap = torch.cuda.get_device_capability(0)
print(f"cuda={torch.cuda.is_available()}  gpu={torch.cuda.get_device_name(0)}  capability={cap}")
print("quantized config ->", "fp8" if cap[0] >= 9 else "int8_per_channel_weight_only")
PY

# ------------------------------------------------------------------ 2. pre-flight
# Both self-checks, ~20s, no model download. Fails loudly on a bad implementation.
python preflight.py
[ "$STAGE" = "preflight" ] && { echo "stopping after pre-flight"; exit 0; }

# ------------------------------------------------------------------ 3. smoke test
# Proves the model id + quantization method actually load before the 15-min run.
# Also warms the HF cache, so the official run doesn't spend download time inside
# a notebook cell. First time through this downloads ~15 GB, so no hard timeout.
QUANT=$(python -c "import torch; print('fp8' if torch.cuda.get_device_capability(0)[0] >= 9 else 'int8_per_channel_weight_only')")
echo "smoke-testing: vllm serve $MODEL --quantization $QUANT"
vllm serve "$MODEL" --quantization "$QUANT" --max-model-len 4096 &
SMOKE_PID=$!

healthy() { python -c "
import sys, urllib.request
try:
    sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health', timeout=5).status == 200 else 1)
except Exception:
    sys.exit(1)
"; }

UP=0
for _ in $(seq 1 400); do              # up to ~20 min, covering a cold model download
  if healthy; then echo "  server is up — smoke test passed"; UP=1; break; fi
  if ! kill -0 "$SMOKE_PID" 2>/dev/null; then echo "  ERROR: vllm died during the smoke test"; exit 1; fi
  sleep 3
done
[ "$UP" = "1" ] || { echo "  ERROR: vllm never became healthy"; kill -9 "$SMOKE_PID" 2>/dev/null || true; exit 1; }

# Free the GPU completely before the official run — a straggler here is what makes
# the second (quantized) model load OOM.
kill -INT "$SMOKE_PID" 2>/dev/null || true
wait "$SMOKE_PID" 2>/dev/null || true
pkill -f "vllm serve" 2>/dev/null || true
for _ in $(seq 1 40); do
  USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  [ "$USED" -lt 2000 ] && break
  sleep 3
done
echo "  GPU memory in use before the official run: ${USED} MiB"

# --------------------------------------------------------------- 4. official run
# ~10-15 min: two model loads + four guidellm benchmarks. Writes outputs in place.
jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=3600 \
  hw_l6_quant_serving.ipynb

# ------------------------------------------------------- 5. HTML benchmark reports
# The benchmark itself only writes JSON on purpose: guidellm's `html` output kind
# downloads a remote UI template at write time, and a failure there aborts the whole
# run (verified). Re-exporting from the saved JSON afterwards is lossless, and a
# failure here costs nothing.
#
# NOTE: --output-path is always treated as a DIRECTORY (guidellm writes
# "<output-path>/benchmarks.<fmt>" unconditionally, despite what --help says), so
# export into a temp dir and rename.
for f in results/q2/bench_*.json; do
  [ -e "$f" ] || continue
  tmpdir=$(mktemp -d)
  if guidellm benchmark from-file "$f" --output-path "$tmpdir" --output-formats html \
     && [ -f "$tmpdir/benchmarks.html" ]; then
    mv "$tmpdir/benchmarks.html" "${f%.json}.html"
    echo "  wrote ${f%.json}.html"
  else
    echo "  (html re-export failed for $f — the .json report is intact)"
  fi
  rm -rf "$tmpdir"
done

echo
echo "done. artifacts:"
ls -la results/q1 results/q2
