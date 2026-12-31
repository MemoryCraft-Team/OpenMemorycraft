#!/usr/bin/env bash
# Re-run ONLY the failed (and any missing) QA of a condition, in place.
# Uses the harness --resume: keeps the already-ok rows in results/<cond>.jsonl and
# re-runs the rest. For pool-backed conditions (mem0/hindsight) the backend must
# already be up — this script auto-detects the running pool's ports.
#
#   bash rerun_failures.sh baseline-fullcontext [char-budget=40000]
#   bash rerun_failures.sh baseline-nohistory | memgpt | mem0 | hindsight | supermemory | memos
#
# Run the matching run_<cond>_full.sh first if the backend isn't up.
cd "$(dirname "$0")"
source ~/anaconda3/etc/profile.d/conda.sh 2>/dev/null && conda activate mc 2>/dev/null || true
export PATH="$HOME/.npm-global/bin:$PATH"
[ -f .env ] && { set -a; . ./.env; set +a; }
: "${DEEPSEEK_API_KEY:?set DEEPSEEK_API_KEY (fill eval/.env)}"
command -v openclaw >/dev/null || { echo "openclaw not on PATH"; exit 1; }

COND="${1:?usage: rerun_failures.sh <condition> [char-budget]}"
FP="results/$COND.jsonl"
[ -f "$FP" ] || { echo "no $FP — run the condition first (run_<cond>_full.sh)"; exit 1; }

# report + count failures
python - "$FP" <<'PY'
import json, sys, collections
rows = [json.loads(l) for l in open(sys.argv[1])]
f = [r for r in rows if not r.get("ok", True)]
print(f"{sys.argv[1]}: {len(rows)} rows, {len(f)} failed",
      dict(collections.Counter(r['source'] for r in f)) if f else "(clean)")
if f: print("  example error:", (f[0].get('error') or '')[:160])
PY
NFAIL=$(python -c "import json; print(sum(1 for l in open('$FP') if not json.loads(l).get('ok',True)))")
[ "$NFAIL" -gt 0 ] || { echo "nothing to rerun."; exit 0; }

# auto-detect a running pool (consecutive healthy ports from a base)
detect_pool() {  # $1=base
  local base="$1" p urls=""
  for p in $(seq "$base" $((base + 63))); do
    curl -fs "http://127.0.0.1:$p/health" >/dev/null 2>&1 && urls="${urls}http://127.0.0.1:$p,"
  done
  echo "${urls%,}"
}

COMMON="--conditions $COND --sample sample.jsonl --all-qa --no-judge --save-transcripts --resume --out results"
case "$COND" in
  baseline-*)
    ARGS="--workers 32 --char-budget ${2:-40000}" ;;          # dense-MAB fails -> harder truncation
  memgpt)
    unset OPENAI_API_KEY; ARGS="--workers 32" ;;
  mem0)
    URLS=$(detect_pool 8420); [ -n "$URLS" ] || { echo "mem0 pool not up — run: bash run_mem0_full.sh"; exit 1; }
    N=$(awk -F, '{print NF}' <<<"$URLS"); ARGS="--workers $N --qa-workers 1 --mem-pool-urls $URLS" ;;
  hindsight)
    URLS=$(detect_pool 9100); [ -n "$URLS" ] || { echo "hindsight pool not up — run: bash run_hindsight_full.sh"; exit 1; }
    N=$(awk -F, '{print NF}' <<<"$URLS"); ARGS="--workers $N --qa-workers 2 --hs-pool-urls $URLS" ;;
  supermemory)
    SM="${SM_BASE_URL:-http://127.0.0.1:8787}"
    curl -fs "$SM/health" >/dev/null 2>&1 || { echo "supermemory server not up"; exit 1; }
    ARGS="--workers 8 --sm-base-url $SM --sm-api-key ${SUPERMEMORY_API_KEY:-local-dev-token}" ;;
  memos)
    curl -fs http://127.0.0.1:8421/health >/dev/null 2>&1 || { echo "memos shim not up — run: bash run_memos_full.sh"; exit 1; }
    ARGS="--workers 8 --mem-base-url http://127.0.0.1:8421" ;;
  *) echo "unknown condition '$COND'"; exit 1 ;;
esac

mkdir -p logs
echo "rerunning $NFAIL failed/missing for $COND  ($ARGS)"
nohup python harness.py $COMMON $ARGS > "logs/$COND-rerun.log" 2>&1 &
echo "rerun PID $!  ->  tail -f logs/$COND-rerun.log"
echo "when it finishes, re-check:  python -c \"import json;print(sum(1 for l in open('$FP') if not json.loads(l).get('ok',True)),'fails left')\""
