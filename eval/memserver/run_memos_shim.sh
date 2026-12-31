#!/usr/bin/env bash
# Launch the MemOS contract shim (reuses the mem0 venv: fastapi + uvicorn).
# It translates the OpenClaw memos plugin's cloud calls -> local MemOS server.
#
#   bash run_memos_shim.sh           # serves on 127.0.0.1:8421
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -d .venv ]; then
  echo "Run run_server.sh once first (creates .venv with fastapi+uvicorn)." >&2
  exit 1
fi

export MEMOS_SERVER_URL="${MEMOS_SERVER_URL:-http://127.0.0.1:8001}"
PORT="${MEMOS_SHIM_PORT:-8421}"
echo "MemOS shim on http://127.0.0.1:${PORT}  ->  MemOS server ${MEMOS_SERVER_URL}"
exec .venv/bin/uvicorn memos_shim:app --host 127.0.0.1 --port "${PORT}" --reload
