#!/usr/bin/env bash
# Install + configure the `memory-mem0` OpenClaw plugin to talk to the local
# Mem0 server (memserver/run_server.sh). Run this once; the harness then toggles
# the plugin on/off per condition.
#
#   bash setup_mem0_plugin.sh
set -euo pipefail

PLUGIN_SRC="$(cd "$(dirname "$0")/../mem_sys/openclaw-memory-mem0" && pwd)"
BASE_URL="${MEM0_BASE_URL:-http://127.0.0.1:8420}"
USER_ID="${MEM0_USER_ID:-openclaw}"

echo "1) Installing plugin deps (@sinclair/typebox)…"
( cd "$PLUGIN_SRC" && npm install --silent )

echo "2) Linking plugin into OpenClaw…"
openclaw plugins install "$PLUGIN_SRC" --link || \
  echo "  (already linked? continuing)"

echo "3) Enabling + configuring (id: memory-mem0)…"
openclaw plugins enable memory-mem0

CONFIG_JSON=$(cat <<JSON
{
  "enabled": true,
  "config": {
    "baseUrl": "${BASE_URL}",
    "userId": "${USER_ID}",
    "autoCapture": true,
    "autoRecall": true,
    "recallLimit": 5,
    "recallThreshold": 0.4
  }
}
JSON
)
openclaw config set plugins.entries.memory-mem0 "$CONFIG_JSON" --merge --strict-json
openclaw config set plugins.slots.memory memory-mem0

echo
echo "Done. Verify:  openclaw plugins list | grep memory-mem0"
echo "The harness condition 'mem0' will enable/disable this plugin per run."
echo
echo "NEXT: in another terminal, start the server:"
echo "  export DEEPSEEK_API_KEY=...  &&  bash memserver/run_server.sh"
echo "then:  curl ${BASE_URL}/health"
