#!/usr/bin/env bash
# Full run: both baselines (no backend, no plugin). All QA, fully parallel.
#   bash run_baselines_full.sh [workers=32]
# Writes results/baseline-fullcontext.jsonl + baseline-nohistory.jsonl (backgrounded).
cd "$(dirname "$0")"
source ~/anaconda3/etc/profile.d/conda.sh 2>/dev/null && conda activate mc 2>/dev/null || true
export PATH="$HOME/.npm-global/bin:$PATH"
[ -f .env ] && { set -a; . ./.env; set +a; }
: "${DEEPSEEK_API_KEY:?set DEEPSEEK_API_KEY (fill eval/.env)}"
command -v openclaw >/dev/null || { echo "openclaw not on PATH"; exit 1; }

W="${1:-32}"
mkdir -p logs results
# README "Clean agent": for a strictly memory-free baseline, disable the global
# context engine too (the harness only toggles the memory *plugins*). No-op if
# contextpilot isn't installed (as on this host). Re-enable later if you use it.
openclaw plugins disable contextpilot >/dev/null 2>&1 || true
# --char-budget 60000 keeps full-context prompts under openclaw's compaction limit;
# --resume keeps already-ok rows and only (re)runs missing/failed QA.
nohup python harness.py --conditions baseline-fullcontext,baseline-nohistory \
  --sample sample.jsonl --all-qa --workers "$W" --no-judge --save-transcripts \
  --char-budget 60000 --resume --out results > logs/baselines-run.log 2>&1 &
echo "baselines run PID $!  ->  tail -f logs/baselines-run.log"
echo "ETA ~45-60 min (2 conditions x 6653 QA, $W-way parallel)."
