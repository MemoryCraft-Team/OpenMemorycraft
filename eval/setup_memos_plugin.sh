#!/usr/bin/env bash
# Install + configure the MemOS OpenClaw plugin to talk to the LOCAL shim
# (memserver/run_memos_shim.sh), not MemOS cloud.
#
#   bash setup_memos_plugin.sh
set -euo pipefail

PLUGIN_SRC="$(cd "$(dirname "$0")/../mem_sys/MemOS-Cloud-OpenClaw-Plugin" && pwd)"
SHIM_URL="${MEMOS_SHIM_URL:-http://127.0.0.1:8421}"

echo "1) Installing plugin deps…"
( cd "$PLUGIN_SRC" && npm install --silent ) || true

echo "2) Linking plugin into OpenClaw…"
openclaw plugins install "$PLUGIN_SRC" --link || echo "  (already linked? continuing)"

echo "3) Enabling + configuring (id: memos-cloud-openclaw-plugin) -> shim ${SHIM_URL}…"
openclaw plugins enable memos-cloud-openclaw-plugin

CONFIG_JSON=$(cat <<JSON
{
  "enabled": true,
  "config": {
    "baseUrl": "${SHIM_URL}",
    "apiKey": "local-dev-token",
    "userId": "openclaw",
    "recallEnabled": true,
    "addEnabled": true,
    "captureStrategy": "full_session"
  }
}
JSON
)
openclaw config set plugins.entries.memos-cloud-openclaw-plugin "$CONFIG_JSON" --merge --strict-json
openclaw config set plugins.slots.memory memos-cloud-openclaw-plugin --strict-json || true

echo
echo "Done. Run the condition with the shim as the memory base URL:"
echo "  python3 harness.py --conditions memos --max-qa 1 --mem-base-url ${SHIM_URL}"
