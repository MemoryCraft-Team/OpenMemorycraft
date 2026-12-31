#!/usr/bin/env bash
# Run hindsight-embed as a PERSISTENT standalone daemon (not tied to a one-shot
# `openclaw agent --local` process, which would kill it on exit). Reuses the
# plugin's own HindsightServer SDK class so the launch matches exactly.
#
# The daemon is a Python tool fetched via `uvx hindsight-embed@latest`; first
# run downloads it. LLM = deepseek-chat via OpenRouter (matches mem0/MemOS).
#
#   export OPENROUTER_API_KEY=sk-or-...
#   bash run_hindsight_daemon.sh            # serves on 127.0.0.1:9077
#
# Then point the plugin at it (external mode):  bash ../setup_hindsight_external.sh
set -euo pipefail

PORT="${HS_PORT:-9077}"
# Where the hindsight-openclaw plugin (and its bundled @vectorize-io/hindsight-all
# SDK) is installed, for module resolution. Newer openclaw installs plugins under
# npm/projects/<pkg>-<hash>/; fall back to the legacy extensions/ path.
PLUGIN_DIR="$(ls -d "$HOME"/.openclaw/npm/projects/vectorize-io-hindsight-openclaw-* 2>/dev/null | head -1)"
[ -n "$PLUGIN_DIR" ] || PLUGIN_DIR="$HOME/.openclaw/extensions/hindsight-openclaw"

# Every provider call in the study goes through OpenRouter, so that is the default here
# too. (This script previously hard-coded api.deepseek.com from an earlier phase of the
# project; the model is the same either way, and note the id differs by gateway --
# `deepseek-chat` direct vs `deepseek/deepseek-chat` via OpenRouter.)
#
# The base URL is overridable so the ingestion-cost probe can put memserver/token_proxy.py
# in front of the provider and meter the extraction calls. Point the
# proxy's --upstream at the same gateway named here.
#
# The gateway affects price, not tokens: C_ingest is reported in tokens and T_eff weights
# them by a price ratio, so routing does not change N*. The model does -- the extraction
# LLM is deepseek-chat throughout, deliberately distinct from the agent backbone.
HS_LLM_BASE_URL="${HS_LLM_BASE_URL:-https://openrouter.ai/api/v1}"
HS_LLM_MODEL="${HS_LLM_MODEL:-deepseek/deepseek-chat}"
HS_LLM_API_KEY="${HS_LLM_API_KEY:-${OPENROUTER_API_KEY:-${DEEPSEEK_API_KEY:-}}}"
HS_LLM_MAX_CONCURRENT="${HS_LLM_MAX_CONCURRENT:-32}"
: "${HS_LLM_API_KEY:?export OPENROUTER_API_KEY (or HS_LLM_API_KEY) first}"

cd "$PLUGIN_DIR"
echo "Starting persistent hindsight-embed on http://127.0.0.1:${PORT}"
echo "  LLM: ${HS_LLM_MODEL} @ ${HS_LLM_BASE_URL}  (max_concurrent=${HS_LLM_MAX_CONCURRENT})"
HS_PORT="$PORT" HS_LLM_API_KEY="$HS_LLM_API_KEY" \
HS_LLM_BASE_URL="$HS_LLM_BASE_URL" HS_LLM_MODEL="$HS_LLM_MODEL" \
HS_LLM_MAX_CONCURRENT="$HS_LLM_MAX_CONCURRENT" node --input-type=module -e '
import { HindsightServer, consoleLogger } from "@vectorize-io/hindsight-all";
const s = new HindsightServer({
  profile: "mc",
  port: Number(process.env.HS_PORT || 9077),
  env: {
    HINDSIGHT_API_LLM_PROVIDER: "openai",
    HINDSIGHT_API_LLM_API_KEY: process.env.HS_LLM_API_KEY,
    HINDSIGHT_API_LLM_MODEL: process.env.HS_LLM_MODEL,
    HINDSIGHT_API_LLM_BASE_URL: process.env.HS_LLM_BASE_URL,
    HINDSIGHT_API_LLM_MAX_CONCURRENT: process.env.HS_LLM_MAX_CONCURRENT,
    // Enables POST /v1/default/banks/<bank>/health/llm -- a no-content probe of the
    // LLM route. It is the cleanest way to run the INGEST_PROBE.md gate: a gate that
    // ingests real documents cannot tell "the LLM endpoint is unreachable" from "this
    // corpus fails to insert" (AMA-Bench embeds NUL bytes and 500s for its own reasons).
    HINDSIGHT_API_ENABLE_BANK_LLM_HEALTH: "true",
    HINDSIGHT_EMBED_DAEMON_IDLE_TIMEOUT: "0",
  },
  logger: consoleLogger,
});
await s.start();
console.log("hindsight-embed ready at", s.getBaseUrl());
process.on("SIGINT", () => process.exit(0));
process.on("SIGTERM", () => process.exit(0));
setInterval(() => {}, 1 << 30);   // keep alive
'
