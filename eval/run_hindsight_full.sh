#!/usr/bin/env bash
# Turnkey full hindsight run: clean slate -> pgvector container -> daemon pool ->
# full-sample harness (instance-parallel direct recall). Backgrounds the run so it
# survives the terminal; tail logs/hindsight-run.log.
#
# Prereqs in this shell: conda env `mc` active, openclaw on PATH, DEEPSEEK_API_KEY
# exported (e.g. `set -a && . ./.env && set +a`), Docker usable, your :11500-style
# needs are N/A here (hindsight embeds locally; only mem0/supermemory need Ollama).
#
#   bash run_hindsight_full.sh           # default 16 daemons
#   bash run_hindsight_full.sh 12        # fewer daemons (lighter)
#
# Stop everything afterwards:
#   pkill -f HindsightServer; pkill -9 -f hindsight-embed; docker rm -f mc-pgvector
cd "$(dirname "$0")"                       # eval/
source ~/anaconda3/etc/profile.d/conda.sh 2>/dev/null && conda activate mc 2>/dev/null || true
export PATH="$HOME/.npm-global/bin:$PATH"
[ -f .env ] && { set -a; . ./.env; set +a; }

N="${1:-16}"
BASE_PORT=9100
: "${DEEPSEEK_API_KEY:?set DEEPSEEK_API_KEY (fill eval/.env)}"
command -v openclaw >/dev/null || { echo "openclaw not on PATH"; exit 1; }

echo "==> 1/4 clean slate (old daemons + stale embedded profiles)"
pkill -f HindsightServer 2>/dev/null || true
pkill -9 -f hindsight-embed 2>/dev/null || true
rm -rf "$HOME/.hindsight/profiles"
sleep 2

echo "==> 2/4 pgvector container (external DB; idempotent)"
bash memserver/run_pgvector.sh || { echo "pgvector failed"; exit 1; }

echo "==> 3/4 daemon pool ($N daemons on $BASE_PORT..$((BASE_PORT+N-1)), sequential startup)"
HS_HEALTH_TIMEOUT="${HS_HEALTH_TIMEOUT:-240}" bash memserver/run_hindsight_pool.sh "$N"
# sanity: at least the first daemon must be healthy
if ! curl -fs "http://127.0.0.1:$BASE_PORT/health" >/dev/null 2>&1; then
  echo "!! daemon on :$BASE_PORT not healthy — check logs/hindsight-p${BASE_PORT}.log; aborting"
  exit 1
fi

URLS=""; for k in $(seq 0 $((N-1))); do URLS="${URLS}http://127.0.0.1:$((BASE_PORT+k)),"; done
URLS="${URLS%,}"

echo "==> 4/4 full hindsight run (background) -> logs/hindsight-run.log"
mkdir -p logs results
nohup python harness.py --conditions hindsight --sample sample.jsonl --all-qa \
  --workers "$N" --qa-workers 2 --no-judge --out results --save-transcripts --resume \
  --hs-pool-urls "$URLS" > logs/hindsight-run.log 2>&1 &
echo "   run PID $!  ->  tail -f logs/hindsight-run.log"
echo
echo "Done launching. Watch progress:   tail -f logs/hindsight-run.log"
echo "Stop later:  pkill -f HindsightServer; pkill -9 -f hindsight-embed; docker rm -f mc-pgvector"
