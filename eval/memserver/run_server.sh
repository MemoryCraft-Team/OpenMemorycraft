#!/usr/bin/env bash
# Set up (first run) and launch the local Mem0 server on 127.0.0.1:8420.
#
#   export DEEPSEEK_API_KEY=sk-...
#   bash run_server.sh
#
# First run creates a venv and installs deps (sentence-transformers/torch are a
# few hundred MB — one-time). Leave this running in its own terminal while you
# run the mem0 condition in the harness.
set -euo pipefail
cd "$(dirname "$0")"

if [ -z "${DEEPSEEK_API_KEY:-}" ]; then
  echo "ERROR: export DEEPSEEK_API_KEY first (Mem0's fact-extraction LLM)." >&2
  exit 1
fi

if [ ! -d .venv ]; then
  echo "Creating venv + installing deps (one-time, downloads the embedder model lazily)…"
  python3 -m venv .venv
  .venv/bin/pip install -q --upgrade pip
  .venv/bin/pip install -r requirements.txt
fi

PORT="${MEM0_PORT:-8420}"
echo "Starting Mem0 server on http://127.0.0.1:${PORT}  (LLM=DeepSeek, embedder=local)"
echo "Health: curl http://127.0.0.1:${PORT}/health"
exec .venv/bin/uvicorn mem0_server:app --host 127.0.0.1 --port "${PORT}" --reload
