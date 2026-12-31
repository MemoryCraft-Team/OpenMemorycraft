#!/usr/bin/env bash
# Finalize: score EVERY condition on disk (results/*.jsonl) and build the
# comparison table results/result_all.md. Re-runnable; runs no agents.
#   bash run_judge.sh [provider=deepseek] [workers=32]
cd "$(dirname "$0")"
source ~/anaconda3/etc/profile.d/conda.sh 2>/dev/null && conda activate mc 2>/dev/null || true
export PATH="$HOME/.npm-global/bin:$PATH"
[ -f .env ] && { set -a; . ./.env; set +a; }
JUDGE="${1:-deepseek}"; W="${2:-32}"
# deepseek judge reuses DEEPSEEK_API_KEY; anthropic/openai need their own keys
: "${DEEPSEEK_API_KEY:?set DEEPSEEK_API_KEY (fill eval/.env)}"

mkdir -p logs
echo "Judging all results/*.jsonl with $JUDGE ($W parallel) -> results/result_all.md"
nohup python harness.py --rejudge --judge-provider "$JUDGE" --workers "$W" \
  --summary-name result_all.md > logs/judge-run.log 2>&1 &
echo "judge run PID $!  ->  tail -f logs/judge-run.log"
echo "When done:  cat results/result_all.md"
