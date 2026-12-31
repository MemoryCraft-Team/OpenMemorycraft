#!/usr/bin/env bash
# Full run: memos (instance-parallel, direct recall — isolate="cube").
# The harness talks DIRECTLY to the MemOS server (/product/add, /product/search)
# with a per-instance mem_cube_id; NO shim and NO plugin are used (those were the
# old sequential path). Instances run in parallel (--workers), QA within an
# instance too (--qa-workers).
#   bash run_memos_full.sh [workers=8] [qa-workers=2]
#
# PREREQ (one-time — see eval/README.md "Running the memos condition"):
#   1) bash memserver/setup_memos_server.sh     # Docker Neo4j+Qdrant + clone + install + .env
#   2) start the MemOS server (leave running) — survives only in its own shell:
#        cd memserver/MemOS && set -a && . ./.env && set +a && \
#          .venv/bin/uvicorn memos.api.server_api:app --app-dir src --host 127.0.0.1 --port 8001
#   Embedder = local Ollama host process on :11434 (no container; GPU recommended).
cd "$(dirname "$0")"
source ~/anaconda3/etc/profile.d/conda.sh 2>/dev/null && conda activate mc 2>/dev/null || true
export PATH="$HOME/.npm-global/bin:$PATH"
[ -f .env ] && { set -a; . ./.env; set +a; }
: "${DEEPSEEK_API_KEY:?set DEEPSEEK_API_KEY (fill eval/.env)}"
command -v openclaw >/dev/null || { echo "openclaw not on PATH"; exit 1; }

MEMOS="${MEMOS_BASE_URL:-http://127.0.0.1:8001}"
curl -fs "$MEMOS/docs" >/dev/null 2>&1 || \
  { echo "MemOS server $MEMOS not up — do the one-time PREREQ in this script first"; exit 1; }

W="${1:-8}"; QW="${2:-2}"
mkdir -p logs results
echo "==> memos full run (direct, isolate=cube): workers=$W qa-workers=$QW server=$MEMOS"
nohup python harness.py --conditions memos --sample sample.jsonl --all-qa \
  --workers "$W" --qa-workers "$QW" --no-judge --save-transcripts --resume --out results \
  --memos-base-url "$MEMOS" > logs/memos-run.log 2>&1 &
echo "memos run PID $!  ->  tail -f logs/memos-run.log"
echo "ingest = synchronous MemOS extraction (DeepSeek mode=fine); recall is direct (no shim/plugin)."
