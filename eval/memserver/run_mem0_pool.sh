#!/usr/bin/env bash
# Launch a POOL of N independent mem0 servers for instance-parallel mem0.
# Each server gets its own port (BASE_PORT..BASE_PORT+N-1) and its own Chroma
# store (chroma_store_p<port>), so there is NO shared mutable state — instances
# routed to different servers ingest/extract concurrently and safely.
#
#   export DEEPSEEK_API_KEY=sk-...
#   bash run_mem0_pool.sh 8            # 8 servers on 8420..8427
#
# Then run the harness with all the URLs (and --workers = N):
#   PORTS=$(seq 8420 8427); URLS=$(printf 'http://127.0.0.1:%s,' $PORTS); URLS=${URLS%,}
#   python harness.py --conditions mem0 --sample sample.jsonl --all-qa \
#     --workers 8 --no-judge --out results --mem-pool-urls "$URLS"
#
# Stop the pool:  pkill -f "uvicorn mem0_server"
set -euo pipefail
cd "$(dirname "$0")"

# mem0 extraction LLM: defaults to OpenRouter. Key from MEM0_LLM_KEY, else
# OPENROUTER_API_KEY, else DEEPSEEK_API_KEY. Base URL / model default to OpenRouter.
: "${MEM0_LLM_KEY:=${OPENROUTER_API_KEY:-${DEEPSEEK_API_KEY:-}}}"
[ -n "$MEM0_LLM_KEY" ] || { echo "Set MEM0_LLM_KEY (or OPENROUTER_API_KEY) — the mem0 extraction LLM key." >&2; exit 1; }
: "${MEM0_LLM_BASE_URL:=https://openrouter.ai/api/v1}"
: "${MEM0_LLM_MODEL:=deepseek/deepseek-v4-flash}"
export MEM0_LLM_KEY MEM0_LLM_BASE_URL MEM0_LLM_MODEL
N="${1:-8}"
BASE_PORT="${MEM0_BASE_PORT:-8420}"
LOGS="../logs"; mkdir -p "$LOGS"

# Pin each server's CPU-embedder to a few threads so N processes don't
# oversubscribe the cores (embedding isn't the bottleneck; the DeepSeek
# extraction call is). Default: spread cores across the pool, min 1.
CORES="$(nproc 2>/dev/null || echo 8)"
THREADS="${MEM0_THREADS:-$(( CORES / N > 0 ? CORES / N : 1 ))}"
export OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS" \
       OPENBLAS_NUM_THREADS="$THREADS" TOKENIZERS_PARALLELISM=false
echo "Per-server CPU threads: $THREADS (cores=$CORES, pool=$N)"

echo "Starting $N mem0 servers on ports $BASE_PORT..$((BASE_PORT + N - 1))"
for k in $(seq 0 $((N - 1))); do
  port=$((BASE_PORT + k))
  MEM0_PORT="$port" \
  MEM0_CHROMA_PATH="$(pwd)/chroma_store_p${port}" \
    nohup uvicorn mem0_server:app --host 127.0.0.1 --port "$port" \
      > "$LOGS/mem0-p${port}.log" 2>&1 &
  echo "  server $k -> :$port  (store chroma_store_p${port}, log $LOGS/mem0-p${port}.log)"
done

echo "Waiting for all $N servers to report healthy…"
for k in $(seq 0 $((N - 1))); do
  port=$((BASE_PORT + k)); i=0
  until curl -fs "http://127.0.0.1:$port/health" >/dev/null 2>&1; do
    i=$((i + 1))
    if [ "$i" -gt 60 ]; then echo "  !! :$port not healthy (see $LOGS/mem0-p${port}.log)"; break; fi
    sleep 2
  done
  echo "  :$port ok"
done

URLS=""; for k in $(seq 0 $((N - 1))); do URLS="${URLS}http://127.0.0.1:$((BASE_PORT + k)),"; done
URLS="${URLS%,}"
echo
echo "Pool ready. Run mem0 with:"
echo "  python harness.py --conditions mem0 --sample sample.jsonl --all-qa --workers $N \\"
echo "    --no-judge --out results --save-transcripts --mem-pool-urls \"$URLS\""
echo
echo "Stop the pool:  pkill -f \"uvicorn mem0_server\""
