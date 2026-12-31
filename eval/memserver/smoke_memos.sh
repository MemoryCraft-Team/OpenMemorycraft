#!/usr/bin/env bash
# End-to-end check of the MemOS shim (and the MemOS server behind it), without
# OpenClaw. Run after the MemOS server (:8001) and shim (:8421) are both up.
set -euo pipefail
SHIM="${MEMOS_SHIM_URL:-http://127.0.0.1:8421}"

echo "=== /health ==="; curl -s -w "\n[%{http_code}]\n" "$SHIM/health"
echo "=== reset (fresh cube) ==="; curl -s -w "\n[%{http_code}]\n" -X POST "$SHIM/reset"
echo "=== add (plugin contract /add/message) ==="
curl -s -w "\n[%{http_code}]\n" -X POST "$SHIM/add/message" -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"My dog is named Rex and I live in Boston."}],"user_id":"openclaw"}'
echo "(MemOS extracts memories async; waiting a few seconds…)"; for i in 1 2 3 4 5; do printf .; sleep 2; done; echo
echo "=== search (plugin contract /search/memory) ==="
curl -s -w "\n[%{http_code}]\n" -X POST "$SHIM/search/memory" -H 'content-type: application/json' \
  -d '{"query":"what is the dog name","user_id":"openclaw"}'
echo
echo "Expect the search reply to contain data.memory_detail_list with a Rex memory."