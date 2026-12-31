#!/usr/bin/env bash
# Bring up the LOCAL self-hosted supermemory server (Postgres+pgvector + Hono API
# on :8787, embeddings via local Ollama) and install/configure its OpenClaw plugin.
#
# Prereqs: Docker running, Ollama running with nomic-embed-text pulled
# (the MemOS setup already does this: `ollama pull nomic-embed-text`).
#
#   bash setup_supermemory.sh
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
SRC="$HERE/memserver/supermemory-selfhosted"
OV="$HERE/memserver/overlays/supermemory"

echo "0) Clone upstream if missing, then apply local patches (Ollama embeddings, 768 dims)…"
[ -d "$SRC" ] || git clone --depth 1 https://github.com/s11ngh/supermemory-selfhosted.git "$SRC"
cp "$OV/src/embeddings.ts" "$SRC/src/embeddings.ts"
cp "$OV/src/migrate.ts"    "$SRC/src/migrate.ts"
cp "$OV/docker-compose.local.yml" "$SRC/docker-compose.local.yml"
cd "$SRC"

if curl -fs http://127.0.0.1:8787/health >/dev/null 2>&1 && [ "${SM_REBUILD:-0}" != 1 ]; then
  # Already serving: leave the running server alone (a rebuild mid-campaign recreates
  # the API container). SM_REBUILD=1 forces it.
  echo "1) Server already healthy on :8787; not rebuilding (SM_REBUILD=1 to force)."
else
  echo "1) Build + start server (Postgres + API). First build takes a few minutes…"
  docker compose -f docker-compose.local.yml up -d --build
fi

echo "2) Waiting for health on http://127.0.0.1:8787 …"
for i in $(seq 1 60); do
  if curl -fs http://127.0.0.1:8787/health >/dev/null 2>&1; then echo "  healthy"; break; fi
  sleep 3
done
curl -s http://127.0.0.1:8787/health; echo

echo "3) Install + configure the repo's OpenClaw plugin (memory-supermemory)…"
# The PATCHED plugin in mem_sys/ (the /v3 search and tag fixes behind every Supermemory
# result), not the upstream server repo's plugin/ folder.
PLUGIN="$HERE/../mem_sys/openclaw-supermemory"
if openclaw config get plugins.load.paths 2>/dev/null | grep -q "mem_sys/openclaw-supermemory"; then
  echo "  already linked: $PLUGIN"
else
  openclaw plugins install "$PLUGIN" --link
fi
P=plugins.entries.memory-supermemory.config
# No apiUrl: the plugin's schema has no such key (OpenClaw 2026.7 rejects the config).
# The server address comes from SUPERMEMORY_BASE_URL, which harness.py sets from --sm-base-url.
openclaw config set $P.apiKey local-dev-token
openclaw config set $P.autoRecall true --strict-json
openclaw config set $P.autoCapture false --strict-json    # we ingest directly
openclaw plugins enable memory-supermemory

echo
echo "Smoke test the store/search directly:"
echo "  curl -s -XPOST http://127.0.0.1:8787/v3/documents -H 'authorization: Bearer local-dev-token' -H 'content-type: application/json' -d '{\"content\":\"My dog is named Rex.\"}'"
echo "  curl -s -XPOST http://127.0.0.1:8787/v3/search    -H 'authorization: Bearer local-dev-token' -H 'content-type: application/json' -d '{\"q\":\"dog name\"}'"
echo
echo "Then run the condition:"
echo "  python3 harness.py --conditions supermemory --max-qa 1 --sample sample.jsonl --sm-base-url http://127.0.0.1:8787"
