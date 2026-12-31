#!/usr/bin/env bash
# Check that each memory condition actually WORKS before spending a run on it.
#
# A reachability check is not enough. Three of the failure modes we met
# produce exactly zero signal: the server is up, the ingest returns
# 200, tool_call_success_rate is 100%, and recall comes back empty on every question. The
# run completes and the condition looks like a memory system that is bad at the task.
#
# So this does a real round trip -- ingest one instance, ask one question, check the answer
# is not floor-level -- through the harness, i.e. through exactly the path the experiment
# uses. Guessing each backend's REST shape would test a path nothing else takes.
#
#   ./preflight.sh                                  # every condition, openclaw
#   FRAMEWORK=hermes ./preflight.sh
#   CONDITIONS="supermemory-e1 mem0-e1" ./preflight.sh
#   MODEL_BARE=openai/gpt-5.6-luna ./preflight.sh    # before a new backbone
set -uo pipefail          # not -e: a failing condition must be reported, not abort the sweep
cd "$(dirname "$0")"

FRAMEWORK="${FRAMEWORK:-openclaw}"
MODEL_BARE="${MODEL_BARE:-deepseek/deepseek-v4-flash}"
# Hermes has native-tool integrations for only two systems -- harness.py refuses any
# other E1 condition under it -- so probing the full list there would report integration
# failures for cells that were never wired, which is noise, not a finding.
if [[ "${FRAMEWORK:-openclaw}" == "hermes" ]]; then
  CONDITIONS="${CONDITIONS:-baseline-nohistory baseline-fullcontext supermemory supermemory-e1 mem0 mem0-e1}"
else
  CONDITIONS="${CONDITIONS:-baseline-nohistory baseline-fullcontext supermemory supermemory-e1 mem0 mem0-e1 memos memos-e1}"
fi
OUT="results/preflight-${FRAMEWORK}"
SM_BASE_URL="${SM_BASE_URL:-http://127.0.0.1:8787}"
SM_API_KEY="${SM_API_KEY:-local-dev-token}"
MEM0_BASE_URL="${MEM0_BASE_URL:-http://127.0.0.1:8420}"
MEMOS_BASE_URL="${MEMOS_BASE_URL:-http://127.0.0.1:8001}"
HS_BASE_URL="${HS_BASE_URL:-http://127.0.0.1:9077}"

if [[ "$FRAMEWORK" == "hermes" ]]; then
  export HERMES_PROVIDER="${HERMES_PROVIDER:-openrouter}"
  export HERMES_MODEL="$MODEL_BARE"
  MODEL="$MODEL_BARE"
else
  MODEL="openrouter/${MODEL_BARE}"
fi

echo "=============================================================="
echo " preflight   host=$(hostname)   framework=$FRAMEWORK"
echo " model       $MODEL"
echo "=============================================================="

# ---- 1. versions ------------------------------------------------------------------
# Runtimes were installed per host and updated independently; two point releases were in
# use during the last campaign and the same defect surfaced with two different error
# messages. Record what this host is running before trusting a cross-host comparison.
echo
echo "-- versions"
openclaw --version 2>/dev/null | sed 's/^/   openclaw  /' || echo "   openclaw  (not found)"
hermes --version   2>/dev/null | sed 's/^/   hermes    /' || echo "   hermes    (not found)"
python -c "import sys; print('   python   ', sys.version.split()[0])"

# ---- 2. reachability --------------------------------------------------------------
echo
echo "-- backends reachable"
probe() {  # name url
  if curl -fs -m 5 "$2" >/dev/null 2>&1 || curl -fs -m 5 "${2%/}/health" >/dev/null 2>&1; then
    echo "   OK    $1  $2"
  else
    echo "   DOWN  $1  $2"
  fi
}
probe supermemory "$SM_BASE_URL"
probe mem0        "$MEM0_BASE_URL"
probe memos       "$MEMOS_BASE_URL"
probe hindsight   "$HS_BASE_URL"

# ---- 3. framework-native memory must be OFF ---------------------------------------
# Hermes ships its own memory layer, on by default. It captured the full-context
# condition's transcripts and answered the memory-FREE baseline from them -- +46 points on
# LoCoMo, on a condition with no memory system connected. It persists across separate
# one-shot invocations, so a previous run on this host is enough to contaminate the next.
if [[ "$FRAMEWORK" == "hermes" ]]; then
  echo
  echo "-- hermes native memory (must be false for E0)"
  hermes config get memory.memory_enabled 2>/dev/null | sed 's/^/   memory_enabled       /' \
    || echo "   (could not read config)"
  hermes config get memory.user_profile_enabled 2>/dev/null | sed 's/^/   user_profile_enabled /' || true
  if [[ -f "$HOME/.hermes/state.db" ]]; then
    sz=$(du -h "$HOME/.hermes/state.db" | cut -f1)
    echo "   state.db present ($sz) -- wipe it before an E0 run:"
    echo "     mv ~/.hermes/state.db ~/.hermes/state.db.bak"
  fi
fi

# ---- 4. the real test: one instance, one question, end to end ---------------------
# LoCoMo: narrative history with a high full-context ceiling (67) and a floor well below it
# (22), so a working condition separates clearly from a broken one. On a benchmark where
# floor and ceiling are close, a dead retrieval path is invisible -- which is the whole
# point of this check.
#
# The SMALLEST such instance, not the first. LoCoMo ingest runs 100-230s per instance and
# this sweep pays it once per condition; picking by size is the difference between a
# ten-minute preflight and a forty-minute one, and costs nothing in diagnostic power.
BENCH="${BENCH:-locomo}" python - <<'PY'
import json, os
bench = os.environ["BENCH"]
rows = []
for line in open("sample_e1.jsonl"):
    r = json.loads(line)
    if r["source"] != bench:
        continue
    size = sum(len(t.get("content") or "") for s in r["sessions"] for t in s["turns"])
    rows.append((size, line, r))
if not rows:
    raise SystemExit(f"no {bench} instances in sample_e1.jsonl")
rows.sort(key=lambda x: x[0])
size, line, r = rows[0]
open("sample_preflight.jsonl", "w").write(line)
print(f"\n-- probe instance: {r['uid']}  ({len(r['sessions'])} sessions, "
      f"{len(r['qa'])} QA, {size:,} chars — smallest of {len(rows)})")
PY

nconds=$(wc -w <<<"$CONDITIONS")
echo
echo "-- round trip (ingest -> recall -> answer), 3 QA per condition"
echo "   $nconds conditions, sequential. Each re-ingests the instance, so expect roughly"
echo "   1-3 min per condition and longer for mem0 and hindsight (they call an LLM at"
echo "   write time). Progress: tail -f /tmp/preflight-<condition>.log"
for cond in $CONDITIONS; do
  workers=8
  # mem0-e1 shares one namespace across instances; concurrent writes wipe each other and
  # the whole condition answers "I don't know" without erroring.
  [[ "$cond" == "mem0-e1" ]] && workers=1
  t0=$SECONDS
  python harness.py --conditions "$cond" --framework "$FRAMEWORK" \
    --agent-model "$MODEL" --sample sample_preflight.jsonl --max-qa 3 --no-judge \
    --workers "$workers" --qa-workers 3 --out "$OUT" \
    --sm-base-url "$SM_BASE_URL" --sm-api-key "$SM_API_KEY" \
    --mem-base-url "$MEM0_BASE_URL" --memos-base-url "$MEMOS_BASE_URL" \
    --hs-base-url "$HS_BASE_URL" >"/tmp/preflight-$cond.log" 2>&1
  printf '   %-22s %4ds\n' "$cond" "$((SECONDS - t0))"
done

# ---- 5. verdict -------------------------------------------------------------------
OUT="$OUT" CONDITIONS="$CONDITIONS" python - <<'PY'
import json, os, pathlib

d = pathlib.Path(os.environ["OUT"])
print()
print("| condition | ok | fail | mean f1 | nonzero f1 | retrieval | ingest s | verdict |")
print("|---|--:|--:|--:|--:|--:|--:|---|")

floor = None
for cond in os.environ["CONDITIONS"].split():
    fp = d / f"{cond}.jsonl"
    if not fp.exists():
        print(f"| {cond} | – | – | – | – | – | – | NO OUTPUT — see /tmp/preflight-{cond}.log |")
        continue
    rows = [json.loads(l) for l in open(fp) if l.strip()]
    ok = [r for r in rows if r.get("ok", True)]
    f1 = [r.get("f1", 0.0) for r in ok]
    mean = sum(f1) / len(f1) if f1 else 0.0
    nz = sum(1 for x in f1 if x > 0.05)
    tr = [(r.get("trace") or {}) for r in ok]
    ret = [t.get("retrieval_call_count") for t in tr if t.get("retrieval_call_count") is not None]
    ing = [r.get("ingest_s") for r in ok if r.get("ingest_s") is not None]
    ret_s = f"{sum(ret)/len(ret):.1f}" if ret else "–"
    ing_s = f"{sum(ing)/len(ing):.1f}" if ing else "–"

    if cond == "baseline-nohistory":
        floor = mean

    # A memory condition whose recall path is dead scores at the no-history floor while
    # reporting a clean run. That is the shape all three silent failure modes take.
    # Order matters: report the most specific cause first. "The agent never called the
    # tool" and "the tool returned nothing" have different fixes -- one is tool exposure,
    # the other is the search route or the container tag -- and a zero retrieval count
    # distinguishes them outright. Checking the score first would label both the same way
    # and send the reader to the wrong section of FAILURE_MODES.md.
    if not ok:
        v = "**BROKEN** every question failed"
    elif cond.startswith("baseline"):
        v = "baseline"
    elif cond.endswith("-e1") and ret and sum(ret) == 0:
        v = "**BROKEN** agent never called the tool — tool not exposed"
    elif nz == 0:
        v = "**BROKEN** tool was called but returned nothing"
    elif floor is not None and mean <= floor + 0.02:
        v = "**SUSPECT** at the no-history floor"
    else:
        v = "ok"
    print(f"| {cond} | {len(ok)} | {len(rows)-len(ok)} | {mean:.3f} | {nz}/{len(f1)} | "
          f"{ret_s} | {ing_s} | {v} |")

print()
print("A BROKEN or SUSPECT row is not a weak memory system -- it is an integration defect.")
print("Diagnose before running: the supplement's list of integration defects has the check for each shape.")
print("  agent never called the tool      -> tool not exposed for this condition on")
print("                                      THIS host. Compare the plugin registration")
print("                                      against a host where the condition works;")
print("                                      re-run without the log redirect to see stderr.")
print("  tool called, returned nothing    -> #1 wrong search route, #3 rewritten tag")
print("  ingest far faster than the input -> #4 NUL bytes dropped the session")
print("  the memory-FREE baseline scores  -> #2 framework-native memory is on")
PY
