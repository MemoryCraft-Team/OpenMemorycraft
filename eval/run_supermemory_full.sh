#!/usr/bin/env bash
# Full run: supermemory (self-hosted Docker server; plugin auto-recall, instances
# SEQUENTIAL, QA-within-instance parallel via --workers).
#   bash run_supermemory_full.sh [workers=8]
#
# PREREQ (one-time): bash setup_supermemory.sh  (Docker server on :8787 + plugin).
#
# EMBEDDER MUST BE ON GPU. supermemory's only heavy cost is embedding every chunk +
# every query via the Ollama at :11500. On this host Ollama silently runs nomic on
# CPU (toolkit stub libcuda shadows the real driver) -> ~1-2 min/embed -> ~12-16 h
# full run + search timeouts. Start the embedder with the GPU fix FIRST:
#     bash memserver/run_ollama_gpu.sh        # forces real driver -> GPU
# On GPU embeds drop to ~tens of ms and the full run is ~minutes, not hours.
cd "$(dirname "$0")"
source ~/anaconda3/etc/profile.d/conda.sh 2>/dev/null && conda activate mc 2>/dev/null || true
export PATH="$HOME/.npm-global/bin:$PATH"
[ -f .env ] && { set -a; . ./.env; set +a; }
: "${DEEPSEEK_API_KEY:?set DEEPSEEK_API_KEY (fill eval/.env)}"
command -v openclaw >/dev/null || { echo "openclaw not on PATH"; exit 1; }

SM_URL="${SM_BASE_URL:-http://127.0.0.1:8787}"
SM_KEY="${SUPERMEMORY_API_KEY:-local-dev-token}"
curl -fs "$SM_URL/health" >/dev/null || { echo "supermemory server not up at $SM_URL (run setup_supermemory.sh)"; exit 1; }
# fail fast if ingest is still broken
code=$(curl -s -o /dev/null -w '%{http_code}' -X POST "$SM_URL/v3/documents" \
  -H "authorization: Bearer $SM_KEY" -H 'content-type: application/json' \
  -d '{"content":"healthcheck doc","containerTag":"mc"}')
[ "$code" = "200" ] || { echo "!! ingest test returned HTTP $code (not 200) — fix the embedding-dim mismatch first"; exit 1; }

W="${1:-16}"
mkdir -p logs results
# instance-parallel (isolate=tag): per-instance containerTag, direct recall, plain
# agent. Instances + QA run concurrently against the one server.
nohup python harness.py --conditions supermemory --sample sample.jsonl --all-qa \
  --workers "$W" --qa-workers 2 --no-judge --save-transcripts --resume --out results \
  --sm-base-url "$SM_URL" --sm-api-key "$SM_KEY" > logs/supermemory-run.log 2>&1 &
echo "supermemory run PID $!  ->  tail -f logs/supermemory-run.log"
echo "NOTE: instance-parallel now. Ingest throughput is bounded by the single Ollama"
echo "embedder (:11500); watch logs/supermemory-run.log ingest times to gauge full ETA."
