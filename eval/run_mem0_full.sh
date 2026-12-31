#!/usr/bin/env bash
# Full run: mem0 (instance-parallel via a POOL of N mem0 servers + direct recall).
#   bash run_mem0_full.sh [pool=32]
# Each server = its own Chroma store; one instance at a time per server.
cd "$(dirname "$0")"
source ~/anaconda3/etc/profile.d/conda.sh 2>/dev/null && conda activate mc 2>/dev/null || true
export PATH="$HOME/.npm-global/bin:$PATH"
[ -f .env ] && { set -a; . ./.env; set +a; }
: "${DEEPSEEK_API_KEY:?set DEEPSEEK_API_KEY (fill eval/.env)}"
command -v openclaw >/dev/null || { echo "openclaw not on PATH"; exit 1; }

N="${1:-32}"; BASE=8420
echo "==> mem0 server pool ($N servers on $BASE..$((BASE+N-1)))"
pkill -f "uvicorn mem0_server" 2>/dev/null || true; sleep 1
bash memserver/run_mem0_pool.sh "$N" || { echo "pool launch failed"; exit 1; }
curl -fs "http://127.0.0.1:$BASE/health" >/dev/null || { echo "mem0 :$BASE not healthy"; exit 1; }

URLS=""; for k in $(seq 0 $((N-1))); do URLS="${URLS}http://127.0.0.1:$((BASE+k)),"; done
URLS="${URLS%,}"

mkdir -p logs results
nohup python harness.py --conditions mem0 --sample sample.jsonl --all-qa \
  --workers "$N" --qa-workers 1 --no-judge --save-transcripts --resume --out results \
  --mem-pool-urls "$URLS" > logs/mem0-run.log 2>&1 &
echo "mem0 run PID $!  ->  tail -f logs/mem0-run.log"
echo "ETA ~45-60 min (ingest-bound, $N-way). Stop pool after: pkill -f 'uvicorn mem0_server'"
