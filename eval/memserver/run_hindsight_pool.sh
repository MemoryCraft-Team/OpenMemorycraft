#!/usr/bin/env bash
# Launch a POOL of N persistent hindsight-embed daemons for instance-parallel
# hindsight. Each daemon gets its own profile (=> isolated storage) and port
# (BASE_PORT..BASE_PORT+N-1), so instances routed to different daemons
# ingest/recall concurrently and safely.
#
#   export DEEPSEEK_API_KEY=sk-...
#   bash run_hindsight_pool.sh 8           # daemons on 9077..9084
#
# Then run the harness (no plugin needed — direct recall):
#   URLS=$(printf 'http://127.0.0.1:%s,' $(seq 9077 9084)); URLS=${URLS%,}
#   python harness.py --conditions hindsight --sample sample.jsonl --all-qa \
#     --workers 8 --qa-workers 2 --no-judge --out results --hs-pool-urls "$URLS"
#
# Stop the pool:  pkill -f "HindsightServer"  (or pkill -f hindsight-embed)
set -euo pipefail
cd "$(dirname "$0")"

# hindsight extraction LLM: defaults to OpenRouter. Key from HS_LLM_KEY, else
# OPENROUTER_API_KEY, else DEEPSEEK_API_KEY. Base URL / model default to OpenRouter.
: "${HS_LLM_KEY:=${OPENROUTER_API_KEY:-${DEEPSEEK_API_KEY:-}}}"
[ -n "$HS_LLM_KEY" ] || { echo "Set HS_LLM_KEY (or OPENROUTER_API_KEY) — the hindsight extraction LLM key." >&2; exit 1; }
: "${HS_LLM_BASE_URL:=https://openrouter.ai/api/v1}"
: "${HS_LLM_MODEL:=deepseek/deepseek-chat}"
# Per-call LLM timeout inside hindsight-api (its default is 120 s). Fact extraction on dense
# MemoryAgentBench chunks returns ~6.5k output tokens at ~35 tok/s, i.e. 175-200 s (proxy log,
# 2026-11-19): at 120 s the call is cancelled, retried, cancelled again, and the chunk never
# finishes (HTTP 500 to the harness). The timed-out calls are still billed upstream.
: "${HS_LLM_TIMEOUT:=600}"
# Concurrency and retries for the same calls. hindsight-api defaults to 32 concurrent LLM calls
# and 3 retries with a 60 s backoff cap. deepseek/deepseek-chat on OpenRouter is capacity-bound
# (DeepInfra + StreamLake both answered 429 "rate-limited upstream" 5,141 times on the evening of
# 2026-11-19): 3 quick retries exhaust inside a burst, the retain fails, and the harness loses the
# whole document after its other chunks were already paid for. Fewer in flight + longer patience;
# extraction prompts and outputs are unchanged. 429s are not billed, so retrying is free.
: "${HS_LLM_MAX_CONCURRENT:=8}" "${HS_LLM_MAX_RETRIES:=10}" "${HS_LLM_MAX_BACKOFF:=180}"
export HS_LLM_KEY HS_LLM_BASE_URL HS_LLM_MODEL HS_LLM_TIMEOUT
export HS_LLM_MAX_CONCURRENT HS_LLM_MAX_RETRIES HS_LLM_MAX_BACKOFF
N="${1:-8}"
# default base 9100 (avoid 9090 = Cockpit on this host); N daemons use 9100..9100+N-1
BASE_PORT="${HS_BASE_PORT:-9100}"
# Each hindsight-embed daemon loads a local torch embedder on CPU; pin threads so
# N of them don't oversubscribe the cores (extraction is the bottleneck, not embed).
CORES="$(nproc 2>/dev/null || echo 8)"
THREADS="${HS_THREADS:-$(( CORES / N > 0 ? CORES / N : 1 ))}"
export OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS" \
       OPENBLAS_NUM_THREADS="$THREADS" TOKENIZERS_PARALLELISM=false
echo "Per-daemon CPU threads: $THREADS (cores=$CORES, pool=$N)"
# External Postgres+pgvector (run_pgvector.sh). Required on this host: the
# embedded pgvector needs glibc 2.38 but the host is 2.35. All daemons share one
# DB; per-instance bankId isolates instances; sequential startup avoids a
# migration race. Set HS_DB_URL="" to fall back to the (broken-here) embedded PG.
HS_DB_URL="${HS_DB_URL:-postgresql://hindsight:hindsight@127.0.0.1:5455/hindsight}"
# Must be REAL env vars on the daemon process (the server reads them via os.getenv;
# the SDK's env:{} option does NOT reach DB selection). Export them so node — and
# its hindsight-embed children — inherit them. (Exporting before the loop because
# bash won't treat an expanded $VAR as an assignment-prefix.)
if [ -n "$HS_DB_URL" ]; then
  # THE one that matters: the hindsight-embed DAEMON's DB var (default "pg0://..."
  # = the glibc-broken embedded Postgres). Setting it to a real postgresql:// URL
  # makes the daemon use the external pgvector container instead.
  export HINDSIGHT_EMBED_API_DATABASE_URL="$HS_DB_URL"
  # also set the inner-server vars (belt and suspenders)
  export HINDSIGHT_API_DATABASE_BACKEND=postgresql
  export HINDSIGHT_API_DATABASE_URL="$HS_DB_URL"
fi
# absolute, because we cd into the plugin dir below (relative ../logs would break)
LOGS="$(cd .. && pwd)/logs"; mkdir -p "$LOGS"
echo "External DB: ${HS_DB_URL:-<none, using embedded>}"

# Plugin dir holds the bundled @vectorize-io/hindsight-all SDK (module resolution).
PLUGIN_DIR="$(ls -d "$HOME"/.openclaw/npm/projects/vectorize-io-hindsight-openclaw-* 2>/dev/null | head -1)"
[ -n "$PLUGIN_DIR" ] || PLUGIN_DIR="$HOME/.openclaw/extensions/hindsight-openclaw"
cd "$PLUGIN_DIR"

echo "Starting $N hindsight daemons SEQUENTIALLY on ports $BASE_PORT..$((BASE_PORT + N - 1))"
echo "(profile creation writes a shared ~/.hindsight/profiles/metadata.json and is"
echo " NOT concurrency-safe, so each daemon must come up before the next starts)"
for k in $(seq 0 $((N - 1))); do
  port=$((BASE_PORT + k))
  HS_PORT="$port" HS_PROFILE="mc${k}" \
    nohup node --input-type=module -e '
import { HindsightServer, consoleLogger } from "@vectorize-io/hindsight-all";
const s = new HindsightServer({
  profile: process.env.HS_PROFILE || "mc",
  port: Number(process.env.HS_PORT || 9077),
  env: {
    HINDSIGHT_API_LLM_PROVIDER: "openai",
    HINDSIGHT_API_LLM_API_KEY: process.env.HS_LLM_KEY,
    HINDSIGHT_API_LLM_MODEL: process.env.HS_LLM_MODEL,
    HINDSIGHT_API_LLM_BASE_URL: process.env.HS_LLM_BASE_URL,
    HINDSIGHT_API_LLM_TIMEOUT: process.env.HS_LLM_TIMEOUT || "600",
    HINDSIGHT_API_LLM_MAX_CONCURRENT: process.env.HS_LLM_MAX_CONCURRENT || "8",
    HINDSIGHT_API_LLM_MAX_RETRIES: process.env.HS_LLM_MAX_RETRIES || "10",
    HINDSIGHT_API_LLM_MAX_BACKOFF: process.env.HS_LLM_MAX_BACKOFF || "180",
    // external Postgres+pgvector (sidesteps the embedded glibc-2.38 pgvector)
    ...(process.env.HS_DB_URL ? {
      HINDSIGHT_API_DATABASE_BACKEND: "postgresql",
      HINDSIGHT_API_DATABASE_URL: process.env.HS_DB_URL,
    } : {}),
    HINDSIGHT_EMBED_DAEMON_IDLE_TIMEOUT: "0",
  },
  logger: consoleLogger,
});
await s.start();
console.log("hindsight ready at", s.getBaseUrl());
process.on("SIGINT", () => process.exit(0));
process.on("SIGTERM", () => process.exit(0));
setInterval(() => {}, 1 << 30);
' > "$LOGS/hindsight-p${port}.log" 2>&1 &
  echo "  daemon $k -> :$port (profile mc${k}, log $LOGS/hindsight-p${port}.log)"
  # wait for THIS daemon to be healthy before starting the next (serialize profile create)
  # health-wait timeout in seconds (override: HS_HEALTH_TIMEOUT=120 bash ...)
  HS_HEALTH_TIMEOUT="${HS_HEALTH_TIMEOUT:-300}"
  i=0
  until curl -fs "http://127.0.0.1:$port/health" >/dev/null 2>&1; do
    i=$((i + 1))
    if [ "$((i * 2))" -ge "$HS_HEALTH_TIMEOUT" ]; then
      echo "  !! :$port NOT healthy after ${HS_HEALTH_TIMEOUT}s — see $LOGS/hindsight-p${port}.log"; break
    fi
    sleep 2
  done
  curl -fs "http://127.0.0.1:$port/health" >/dev/null 2>&1 && echo "  :$port healthy"
done

URLS=""; for k in $(seq 0 $((N - 1))); do URLS="${URLS}http://127.0.0.1:$((BASE_PORT + k)),"; done
URLS="${URLS%,}"
echo
echo "Pool ready. Run hindsight with:"
echo "  python harness.py --conditions hindsight --sample sample.jsonl --all-qa --workers $N \\"
echo "    --qa-workers 2 --no-judge --out results --save-transcripts --hs-pool-urls \"$URLS\""
echo
echo "Stop the pool:  pkill -f HindsightServer"
