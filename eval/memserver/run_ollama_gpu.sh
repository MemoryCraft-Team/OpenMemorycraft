#!/usr/bin/env bash
# Start the Ollama embedder that supermemory (and memos) talk to, FORCED ONTO GPU.
#
# Why this exists: this host's /etc/ld.so.conf.d/*cuda*.conf inject the CUDA
# TOOLKIT target dirs into the global library path, and those dirs contain a 66 KB
# *stub* libcuda.so.1 (a link-only placeholder). The ld cache therefore resolves
# libcuda.so.1 to the stub BEFORE the real 96 MB driver at
# /usr/lib/x86_64-linux-gnu/libcuda.so.1, so Ollama's CUDA runner logs
# "ggml_cuda_init: failed to initialize CUDA: CUDA driver is a stub library" and
# silently falls back to CPU (embeds ~1-2 min each under load).
#
# Fix (non-invasive; does not touch the shared root-owned ld.so.conf.d): prepend
# the real driver dir to LD_LIBRARY_PATH so the runner loads the real libcuda.
#
#   bash run_ollama_gpu.sh            # bind 0.0.0.0:11500, auto-pick freest GPU
#   OLLAMA_GPU=3 bash run_ollama_gpu.sh   # pin to GPU index 3
#
# Stop:  pkill -f 'ollama serve'   (only your own; this is a shared box)
set -euo pipefail

PORT="${OLLAMA_PORT:-11500}"
MODEL="${EMBED_MODEL:-nomic-embed-text}"
REAL_DRIVER_DIR="/usr/lib/x86_64-linux-gnu"   # holds the real libcuda.so.580.* (96 MB)

# sanity: the real driver must actually be here
ls "$REAL_DRIVER_DIR"/libcuda.so.* >/dev/null 2>&1 || {
  echo "!! real libcuda not found in $REAL_DRIVER_DIR — is the NVIDIA driver installed?"; exit 1; }

echo "==> stopping any existing :$PORT ollama"
# match an ollama serve bound to our port (don't blanket-kill on a shared box)
pkill -f "OLLAMA_HOST=0.0.0.0:$PORT" 2>/dev/null || true
for pid in $(pgrep -f "ollama serve" 2>/dev/null); do
  tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null | grep -q "OLLAMA_HOST=.*:$PORT" && kill "$pid" 2>/dev/null || true
done
sleep 2

mkdir -p "$(dirname "$0")/../logs"
LOG="$(cd "$(dirname "$0")/.." && pwd)/logs/ollama-gpu-$PORT.log"

echo "==> starting ollama serve on 0.0.0.0:$PORT  (LD_LIBRARY_PATH prepends real driver)"
# Prepend the real driver dir so libcuda.so.1 resolves to the 96 MB driver, not the
# toolkit stub. OLLAMA_NUM_PARALLEL>1 lets concurrent embeds overlap on the GPU.
ENV_GPU=""
[ -n "${OLLAMA_GPU:-}" ] && ENV_GPU="CUDA_VISIBLE_DEVICES=$OLLAMA_GPU"
nohup env \
  LD_LIBRARY_PATH="$REAL_DRIVER_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  OLLAMA_HOST="0.0.0.0:$PORT" \
  OLLAMA_KEEP_ALIVE="${OLLAMA_KEEP_ALIVE:-5h}" \
  OLLAMA_NUM_PARALLEL="${OLLAMA_NUM_PARALLEL:-8}" \
  $ENV_GPU \
  /usr/local/bin/ollama serve > "$LOG" 2>&1 &
echo "   pid $!  log $LOG"

echo "==> waiting for :$PORT to answer"
for i in $(seq 1 60); do curl -fs "http://127.0.0.1:$PORT/api/tags" >/dev/null 2>&1 && break; sleep 1; done

echo "==> warming $MODEL (loads it into VRAM)"
curl -s -o /dev/null --max-time 120 "http://127.0.0.1:$PORT/v1/embeddings" \
  -H 'content-type: application/json' -d "{\"model\":\"$MODEL\",\"input\":\"warmup\"}"

echo
echo "==> VERIFY GPU:"
echo "--- ollama serve log (want: NO 'stub library'; want a CUDA buffer / offloaded line) ---"
grep -iE "stub library|CUDA_Host|CUDA0 buffer|offload|ggml_cuda_init|CPU_Mapped" "$LOG" | tail -4 || true
echo "--- ollama process on GPU? (want an 'ollama' row with ~800 MiB) ---"
nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv,noheader | grep -i ollama \
  || echo "   (no ollama GPU process — STILL ON CPU, fix did not take)"
echo "--- timed embed (want < ~0.1 s; CPU was 1-2 min under load) ---"
{ /usr/bin/time -f "   embed latency: %es" curl -s -o /dev/null --max-time 60 \
  "http://127.0.0.1:$PORT/v1/embeddings" -H 'content-type: application/json' \
  -d "{\"model\":\"$MODEL\",\"input\":\"the quick brown fox jumps over the lazy dog\"}"; } 2>&1
echo
echo "If the embed is sub-100ms and an ollama row showed on the GPU, you're on GPU."
echo "Now (re)run supermemory:  bash run_supermemory_full.sh 16"
