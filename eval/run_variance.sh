#!/usr/bin/env bash
# Repeat a few conditions to establish the noise floor.
#
# Several claims of the paper are differences of a few points. With one run per condition
# there is nothing to compare those against: how would one know that 0.7 is noise and 3.2 is
# not? This runs the same conditions REPS times on a fixed subset so the spread of the
# condition mean can be reported alongside them.
#
# Everything varies that varies in a real run -- ingestion, retrieval, generation, judging
# -- so the spread is the end-to-end noise, not just decoding temperature.
#
#   REPS=3 ./run_variance.sh
#   REPS=3 PER_SOURCE=6 CONDITIONS="supermemory supermemory-e1" ./run_variance.sh
#   PREFIX=results/rev1-var REPS=3 CELLS="openclaw:mem0 openclaw:mem0-e1" ./run_variance.sh
#
# PREFIX keeps a new campaign from overwriting an old one: repeats land in
# ${PREFIX}-r1/, ${PREFIX}-r2/, ... (default results/var, i.e. the original results/var-r*).
set -euo pipefail
cd "$(dirname "$0")"

REPS="${REPS:-3}"
PER_SOURCE="${PER_SOURCE:-4}"          # instances per benchmark in the fixed subset
SAMPLE="${SAMPLE:-sample_var.jsonl}"
PREFIX="${PREFIX:-results/var}"
MEM_BASE_URL="${MEM_BASE_URL:-http://127.0.0.1:8420}"
MEMOS_BASE_URL="${MEMOS_BASE_URL:-http://127.0.0.1:8001}"
SM_BASE_URL="${SM_BASE_URL:-http://127.0.0.1:8787}"
SM_API_KEY="${SM_API_KEY:-local-dev-token}"
# Conditions to repeat, as "<framework>:<condition>". Defaults to the four cells the
# framework-invariance and regime claims rest on.
CELLS="${CELLS:-openclaw:supermemory openclaw:supermemory-e1 hermes:supermemory hermes:supermemory-e1}"

# ---- fixed subset, stratified by benchmark ---------------------------------------
if [[ ! -f "$SAMPLE" ]]; then
  PER_SOURCE="$PER_SOURCE" SAMPLE="$SAMPLE" python - <<'PY'
import json, os, collections
k, out = int(os.environ["PER_SOURCE"]), os.environ["SAMPLE"]
per = collections.defaultdict(list)
for line in open("sample_e1.jsonl"):
    per[json.loads(line)["source"]].append(line)
sel = [l for s in sorted(per) for l in per[s][:k]]
open(out, "w").writelines(sel)
qa = sum(len(json.loads(l)["qa"]) for l in sel)
print(f"{out}: {len(sel)} instances / {qa} QA "
      f"({ {s: min(k, len(v)) for s, v in per.items()} })")
PY
fi

for r in $(seq 1 "$REPS"); do
  for cell in $CELLS; do
    fw="${cell%%:*}"; cond="${cell##*:}"
    out="${PREFIX}-r${r}/${fw}"
    echo "== repeat $r/$REPS  ${fw}/${cond} =="
    # The two runtimes name the same model differently: OpenClaw resolves a
    # provider-prefixed id, Hermes takes the bare id plus --provider. Passing one form to
    # the other yields "Unknown model" on every call, which surfaces as a run of
    # AGENT-FAILs rather than as a configuration error.
    if [[ "$fw" == "hermes" ]]; then
      export HERMES_PROVIDER="${HERMES_PROVIDER:-openrouter}"
      export HERMES_MODEL="${HERMES_MODEL:-deepseek/deepseek-v4-flash}"
      model="${HERMES_MODEL}"
    else
      model="${OPENCLAW_MODEL:-openrouter/deepseek/deepseek-v4-flash}"
    fi
    # mem0-e1 has one namespace for all instances: concurrent instances overwrite each
    # other and the cell reads as a uniform "I don't know". Single-threaded, always.
    workers=32; [[ "$cond" == "mem0-e1" ]] && workers=1
    # No --resume: each repeat must re-run everything, or repeats 2..N would be copies.
    python harness.py --conditions "$cond" --framework "$fw" \
      --agent-model "$model" \
      --sample "$SAMPLE" --all-qa --no-judge --workers "$workers" --qa-workers "${QA_WORKERS:-8}" \
      --out "$out" --sm-base-url "$SM_BASE_URL" --sm-api-key "$SM_API_KEY" \
      --mem-base-url "$MEM_BASE_URL" --memos-base-url "$MEMOS_BASE_URL"
  done
done

echo
echo "== judge every repeat with the same fixed judge =="
set -a; [[ -f .env ]] && . ./.env; set +a
JUDGE_PROVIDER="${JUDGE_PROVIDER:-openrouter}" \
JUDGE_MODEL="${JUDGE_MODEL:-anthropic/claude-haiku-4.5}" \
  ./rejudge.sh "${PREFIX}"-r*/*/

echo
echo "== spread across repeats =="
python variance.py --runs "${PREFIX}-r*" --metric judge
python variance.py --runs "${PREFIX}-r*" --metric f1
