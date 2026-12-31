#!/usr/bin/env bash
# Judge ALL result dirs with ONE FIXED judge, so results produced on different
# machines / with different answer models (deepseek now, GPT-5.5 for E9) are graded
# by the SAME grader — the paper needs a fixed judge separated from every answer model.
#
# rejudge is NO new agent calls: it re-scores each saved row from its stored
# question/gold/prediction/abstention (harness.py --rejudge -> rejudge_all), then
# rewrites the jsonl + summary.md in place. Idempotent — safe to re-run.
#
#   ANTHROPIC_API_KEY=... ./rejudge.sh                 # auto: every results/* dir
#   ANTHROPIC_API_KEY=... ./rejudge.sh results/e0-hermes-* results/e1-openclaw-*
#   JUDGE_MODEL=claude-sonnet-4-5 ./rejudge.sh ...     # stronger judge if you want
#   ONLY_MISSING=1 ./rejudge.sh DIR ...                # 2nd pass: only rows with no usable
#     verdict (judge error, reply not parsed, or the pre-6-Dec parser's made-up False on a
#     cut-off reply); keeps every other verdict, so use it only after a full pass with the
#     SAME judge and model
set -euo pipefail
cd "$(dirname "$0")"

# ---- the FIXED judge (override via env) -----------------------------------------
JUDGE_PROVIDER="${JUDGE_PROVIDER:-anthropic}"
JUDGE_MODEL="${JUDGE_MODEL:-claude-haiku-4-5}"   # != any answer model; cheap + reliable
WORKERS="${WORKERS:-32}"
EXTRA=()
[[ "${ONLY_MISSING:-0}" == 1 ]] && EXTRA+=(--only-missing)

# ---- key present for the chosen provider? ---------------------------------------
case "$JUDGE_PROVIDER" in
  anthropic)       K="${ANTHROPIC_API_KEY:-}";  N=ANTHROPIC_API_KEY ;;
  openai|chatgpt)  K="${OPENAI_API_KEY:-}";     N=OPENAI_API_KEY ;;
  openrouter)      K="${OPENROUTER_API_KEY:-}"; N=OPENROUTER_API_KEY ;;
  deepseek)        K="${DEEPSEEK_API_KEY:-}";   N=DEEPSEEK_API_KEY ;;
  *) echo "!! unknown JUDGE_PROVIDER=$JUDGE_PROVIDER"; exit 1 ;;
esac
[[ -n "$K" ]] || { echo "!! judge provider '$JUDGE_PROVIDER' needs \$$N set"; exit 1; }

# ---- which dirs: args, else every results/* holding condition jsonls -------------
DIRS=("$@")
if [[ ${#DIRS[@]} -eq 0 ]]; then
  DIRS=()
  for d in results/*/; do
    ls "$d"*.jsonl >/dev/null 2>&1 && DIRS+=("${d%/}")
  done
fi
[[ ${#DIRS[@]} -gt 0 ]] || { echo "no result dirs (pass as args or populate results/*)"; exit 1; }

echo "== FIXED judge: $JUDGE_PROVIDER / $JUDGE_MODEL   workers=$WORKERS${EXTRA[*]:+   ${EXTRA[*]}} =="
printf 'dir: %s\n' "${DIRS[@]}"
if [[ ${#EXTRA[@]} -gt 0 ]]; then
  echo "(only rows with no verdict yet are judged; every other verdict is kept)"
else
  echo "(this makes one judge LLM call per saved QA row across all dirs — cost scales with total rows)"
fi
echo

for d in "${DIRS[@]}"; do
  echo "== rejudge $d =="
  python harness.py --rejudge --out "$d" \
    --judge-provider "$JUDGE_PROVIDER" --judge-model "$JUDGE_MODEL" --workers "$WORKERS" \
    ${EXTRA[@]+"${EXTRA[@]}"}
done

echo
echo "== done. every dir's summary.md now reports judge accuracy under the SAME fixed judge. =="
echo "   (token-F1 was already model-free; judge_correct is now consistent cross-machine/model.)"
