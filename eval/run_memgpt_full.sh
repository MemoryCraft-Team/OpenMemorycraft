#!/usr/bin/env bash
# Full run: memgpt (workspace-isolated, instance-parallel via N worker agents).
# File-based memory (no server); keyword-only recall.
#   bash run_memgpt_full.sh [workers=32]
cd "$(dirname "$0")"
source ~/anaconda3/etc/profile.d/conda.sh 2>/dev/null && conda activate mc 2>/dev/null || true
export PATH="$HOME/.npm-global/bin:$PATH"
[ -f .env ] && { set -a; . ./.env; set +a; }
: "${DEEPSEEK_API_KEY:?set DEEPSEEK_API_KEY (fill eval/.env)}"
command -v openclaw >/dev/null || { echo "openclaw not on PATH"; exit 1; }

# ensure the plugin is installed (id must be 'memory-engine')
openclaw plugins list 2>/dev/null | grep -q "memory-engine" || \
  openclaw plugins install @icex-labs/openclaw-memory-engine --dangerously-force-unsafe-install
# keep recall keyword-only: with OPENAI_API_KEY set the plugin makes (failing) OpenAI calls
unset OPENAI_API_KEY

W="${1:-32}"
mkdir -p logs results
# spins up mc-eval-w0..w{W-1} worker agents (one-time ~30-60s), instances parallel
nohup python harness.py --conditions memgpt --sample sample.jsonl --all-qa \
  --workers "$W" --no-judge --save-transcripts --resume --out results \
  > logs/memgpt-run.log 2>&1 &
echo "memgpt run PID $!  ->  tail -f logs/memgpt-run.log"
echo "ETA ~1 h (instance-parallel; floor = largest locomo instance)."
