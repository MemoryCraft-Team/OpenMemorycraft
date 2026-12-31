#!/usr/bin/env bash
# Run the E0 set (single-turn, HARNESS-issued direct-recall) on ONE framework.
#
# Why this is cheap: E0 is framework-agnostic on the memory side — the harness does
# recall+inject over HTTP and only the final "answer this prompt" call goes through
# the framework (the run_agent seam). So the same conditions run unchanged on any
# framework; you just point `--framework` at it. This gives the cross-framework
# ZERO POINT the thesis needs (E0 Δ should be flat across frameworks; a big range
# here means a dirty integration, not a finding).
#
# Usage:
#   bash run_e0_all_frameworks.sh openclaw                 # runs now
#   HERMES_CMD='hermes run --model {model} --json' \
#     bash run_e0_all_frameworks.sh hermes
#   JIUWEN_CMD='jiuwen agent --model {model} --session {session}' \
#     bash run_e0_all_frameworks.sh jiuwen
#   bash run_e0_all_frameworks.sh openclaw mem0,hindsight  # subset (2nd arg)
#
# Results go to results/e0-<framework>/ (kept separate so frameworks don't collide);
# a per-framework result_all.md is written at the end. Cross-framework Δ is a later
# analysis step over these dirs.
#
# PREREQS (same as the per-backend run_*_full.sh): the memory backends' servers/pools
# must already be running — YOU start them (baselines need nothing). Point the harness
# at them via the env vars below (sane localhost defaults if unset). Run ONE framework
# at a time.
set -euo pipefail

FW="${1:-openclaw}"
CONDS="${2:-ALL}"                       # ALL = full sweep; else a comma list
AGENT_MODEL="${AGENT_MODEL:-deepseek/deepseek-chat}"
JUDGE="${JUDGE:-deepseek}"
W="${W:-16}"                            # baseline/mem0 workers; heavier backends throttle below
OUT="results/e0-$FW"

# backend endpoints (override via env to match your running servers/pools)
MEM_POOL_URLS="${MEM_POOL_URLS:-http://127.0.0.1:8420}"
HS_POOL_URLS="${HS_POOL_URLS:-http://127.0.0.1:9100}"
SM_BASE_URL="${SM_BASE_URL:-http://127.0.0.1:8787}"
MEMOS_BASE_URL="${MEMOS_BASE_URL:-http://127.0.0.1:8001}"

# environment: use the conda env you're already in; else activate ${CONDA_ENV:-mc}.
if [ -z "${CONDA_DEFAULT_ENV:-}" ]; then
  for c in ~/anaconda3 ~/miniconda3 ~/miniforge3 /opt/homebrew/Caskroom/miniconda/base; do
    [ -f "$c/etc/profile.d/conda.sh" ] && { . "$c/etc/profile.d/conda.sh"; break; }
  done
  conda activate "${CONDA_ENV:-mc}" 2>/dev/null || echo "[warn] no conda env activated; using $(command -v python || command -v python3)"
fi
export PATH="$HOME/.openclaw/bin:$HOME/.npm-global/bin:$PATH"   # prefer install.sh openclaw
[ -f ./.env ] && { set -a && . ./.env && set +a; }

mkdir -p "$OUT" logs
COMMON="--framework $FW --agent-model $AGENT_MODEL --all-qa --no-judge --resume \
        --save-transcripts --out $OUT \
        --mem-pool-urls $MEM_POOL_URLS --hs-pool-urls $HS_POOL_URLS \
        --sm-base-url $SM_BASE_URL --memos-base-url $MEMOS_BASE_URL"

echo "=== E0 on framework=$FW -> $OUT (model=$AGENT_MODEL) ==="
[ "$FW" != "openclaw" ] && echo "  (hermes/jiuwen answer via \$${FW^^}_CMD stdin template — see frameworks.py)"

run_cond () {   # $1 = condition, $2.. = extra args
  local cond="$1"; shift
  echo; echo "--- [$FW] $cond ---"
  python harness.py --conditions "$cond" $COMMON "$@" 2>&1 | tee "logs/e0-$FW-$cond.log"
}

if [ "$CONDS" = "ALL" ]; then
  # baselines (no server). char-budget 60k avoids openclaw's compaction wedge on dense MAB.
  run_cond baseline-fullcontext --char-budget 60000 --workers "$W"
  run_cond baseline-nohistory   --char-budget 60000 --workers "$W"
  # memory systems — direct-recall (plugin-free), each needs its server/pool up.
  run_cond mem0        --workers "$W" --qa-workers 4
  run_cond hindsight   --workers 8    --qa-workers 2
  run_cond supermemory --workers 8    --qa-workers 2
  run_cond memos       --workers 8    --qa-workers 2
  # memgpt-e0 uses OpenClaw worker-agent workspaces for isolation -> OpenClaw-only.
  if [ "$FW" = "openclaw" ]; then
    run_cond memgpt-e0 --workers "$W"
  else
    echo "[skip] memgpt-e0 is OpenClaw-only (workspace isolation uses openclaw worker agents);"
    echo "       its E0 direct-recall (memengine_search) is a plain file read, so it can be"
    echo "       ported to $FW later by decoupling the workspace branch from openclaw agents."
  fi
else
  for c in ${CONDS//,/ }; do
    run_cond "$c" --workers "$W" --qa-workers 2
  done
fi

echo; echo "=== judging $OUT ==="
python harness.py --rejudge --out "$OUT" --judge-provider "$JUDGE" \
       --workers 32 --summary-name result_all.md
echo "-> $OUT/result_all.md"
