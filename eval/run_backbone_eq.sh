#!/usr/bin/env bash
# Other backbones under OpenClaw: the twelve cells of the grid on the aligned 1,209 questions for each model in MODELS,
# under the same protocol as the DeepSeek V4 Flash cells.
#
#   OR_MODELS="openai/gpt-5.6-luna@openai,qwen/qwen3.8-27b@near-ai/fp8,google/gemma-4-26b-a4b-it@google-vertex/global" \
#     bash setup_openrouter.sh                 # once per host: register the models (pinned providers, reasoning on)
#   MODELS="openai/gpt-5.6-luna" CELLS="baseline-nohistory baseline-fullcontext hindsight hindsight-e1" \
#     REUSE="<rows files that name the stores>" bash run_backbone_eq.sh
#
# Protocol: tool lockdown, equal retrieval settings and the Mem0 session split are harness defaults; Supermemory, MemOS and
# Hindsight read the stores that the DeepSeek agent-issued runs built (REUSE); Mem0 and MemGPT-engine re-ingest; full
# context at 60,000 characters and 150 s; thinking level "high" (THINKING).
# CELLS names the cells to run on this host (there is no default). Every model's harness-issued cells run first, then
# every model's agent-issued cells: agents keep their memory write tools, so no harness-issued cell then reads a store
# that another backbone's agent has written to. PHASE=e0 or PHASE=e1 runs one half.
# Before a model's first cell of a phase a guard run (1 history, 2 questions) has to pass: answers come back, the sessions
# ran at THINKING with reasoning tokens, and for agent-issued cells the verdict of e1_smoke.sh (tool calls succeed, memory
# is retrieved, only memory tools are offered). A guard that fails only on rate limits is retried twice. Failed rows get
# up to RETRY_PASSES more passes after each cell. A model's agent-issued Hindsight work is bracketed by read-only bank
# snapshots (hs_bank_snapshot.py) in ${OUT_PREFIX}-bank-snapshots/, so each run's writes to the shared banks are on record.
# Gemma 4 thinks only with its "<|think|>" switch in the prompt; the harness starts every Gemma 4 question with it.
# Below this header the script is as it ran for the paper's cells.
set -euo pipefail
cd "$(dirname "$0")"

MODELS="${MODELS:-openai/gpt-5.6-luna qwen/qwen3.8-27b google/gemma-4-26b-a4b-it}"
CELLS="${CELLS:?set CELLS to the cells of this host, see the header}"
PHASE="${PHASE:-all}"
SAMPLE="${SAMPLE:-sample_e1_rev1.jsonl}"
OUT_PREFIX="${OUT_PREFIX:-results/eq-bb}"
THINKING="${THINKING:-high}"
REUSE="${REUSE:-}"
SM_BASE_URL="${SM_BASE_URL:-http://127.0.0.1:8787}"
SM_API_KEY="${SM_API_KEY:-local-dev-token}"
MEMOS_BASE_URL="${MEMOS_BASE_URL:-http://127.0.0.1:8001}"
HS_BASE_URL="${HS_BASE_URL:-http://127.0.0.1:9100}"
MEM0_BASE_URL="${MEM0_BASE_URL:-http://127.0.0.1:8420}"
MEM0_POOL_URLS="${MEM0_POOL_URLS:-}"
QA_WORKERS="${QA_WORKERS:-8}"
RETRY_PASSES="${RETRY_PASSES:-3}"   # --resume passes for failed rows after each cell
RETRY_WAIT="${RETRY_WAIT:-120}"     # seconds before each pass (lets a provider rate limit reset)

slug() { local s="${1##*/}"; echo "${s//[^A-Za-z0-9.]/-}"; }

backend_args() {
  local a=(--sm-base-url "$SM_BASE_URL" --sm-api-key "$SM_API_KEY" --memos-base-url "$MEMOS_BASE_URL"
           --hs-base-url "$HS_BASE_URL" --mem-base-url "$MEM0_BASE_URL")
  [[ -n "$REUSE" ]] && a+=(--reuse-stores "$REUSE")
  [[ "$1" == "mem0" && -n "$MEM0_POOL_URLS" ]] && a+=(--mem-pool-urls "$MEM0_POOL_URLS")
  [[ "$1" == baseline-* ]] && a+=(--char-budget 60000 --timeout 150)
  echo "${a[@]}"
}

guard() {  # guard <model> <cond> [attempt]
  local model="$1" cond="$2" out="${OUT_PREFIX}-guard-$(slug "$1")"
  echo "-- guard: openrouter/$model on $cond (1 instance, 2 questions)"
  if [[ "$cond" == *-e1 ]]; then
    # shellcheck disable=SC2046
    COND="$cond" SAMPLE="$SAMPLE" AGENT_MODEL="openrouter/$model" OUT="$out-$cond" THINKING="$THINKING" \
      EXTRA_ARGS="$(backend_args "$cond")" bash e1_smoke.sh > "$out-$cond.txt" 2>&1 || true
    if grep -q "ALL PASS" "$out-$cond.txt"; then echo "   ok"; return 0; fi
    if grep -qiE "rate limit|HTTP 429" "$out-$cond.txt" && (( ${3:-1} < 3 )); then
      echo "   rate-limited, guard retry ${3:-1} of 2 in ${RETRY_WAIT}s"; sleep "$RETRY_WAIT"
      guard "$model" "$cond" $(( ${3:-1} + 1 )); return 0
    fi
    echo "!! guard failed for $model on $cond. Verdict:"; sed -n '/=== VERDICT/,/trace:/p' "$out-$cond.txt"
    echo "   full output: $out-$cond.txt"; exit 1
  fi
  local smp rc=0; smp=$(mktemp "${TMPDIR:-/tmp}/bb_guard.XXXXXX"); head -n 1 "$SAMPLE" > "$smp"
  rm -rf "$out-$cond"
  # shellcheck disable=SC2046
  python harness.py --conditions "$cond" --framework openclaw --agent-model "openrouter/$model" \
    --sample "$smp" --max-qa 2 --no-judge --workers 1 --qa-workers 1 --out "$out-$cond" \
    --thinking "$THINKING" $(backend_args "$cond") > "$out-$cond.txt" 2>&1 || true
  rm -f "$smp"
  OUT="$out-$cond" COND="$cond" WANT="$THINKING" python3 - <<'PY' || rc=$?
import glob, json, os, re, sys
out, cond, want = os.environ["OUT"], os.environ["COND"], os.environ["WANT"]
fp = f"{out}/{cond}.jsonl"
rows = [json.loads(l) for l in open(fp)] if os.path.exists(fp) else []
ok = [r for r in rows if r.get("ok") and not str(r.get("prediction") or "").startswith("HTTP ")]
levels, rtok = set(), 0
for f in glob.glob(f"{out}/transcripts/openclaw/{cond}/sessions/*.jsonl"):
    s = open(f, errors="replace").read()
    lv = re.findall(r'"thinkingLevel":"([a-z]+)"', s)
    levels.add(lv[-1] if lv else "none")
    rtok += sum(int(x) for x in re.findall(r'"reasoningTokens":(\d+)', s))
problems = []
if not rows or len(ok) < len(rows):
    problems.append(f"{len(ok)} of {len(rows)} rows ok, e.g. {str((rows or [{}])[0].get('error') or (rows or [{}])[0].get('prediction'))[:160]!r}")
if levels != {want}:
    problems.append(f"thinking level: sessions show {sorted(levels) or 'none'}, wanted {want}")
if want != "off" and rtok == 0:
    problems.append("no reasoning tokens: the thinking level did not reach the model")
# Single-turn memory cells: a failed recall is a failed row since 4 Dec (harness.RecallFailed),
# so the check above already stops on a dead store. Memory found is shown, not required:
# Mem0 legitimately finds nothing for these two questions (every backbone, the paper's too).
mem = [r.get("injected_items") for r in ok if r.get("injected_items") is not None]
if mem:
    print(f"   memory injected: {', '.join(map(str, mem))} items on the {len(mem)} guard questions"
          + ("" if any(mem) else " (none: expected for Mem0 here; for any other system check the store)"))
if problems:
    print("!! guard failed:\n   " + "\n   ".join(problems))
    bad = [r for r in rows if r not in ok]
    rate = bool(bad) and all(re.search(r"rate limit|\b429\b", str(r.get("error") or r.get("prediction")), re.I)
                             for r in bad)
    sys.exit(2 if rate else 1)   # 2: only rate limits, worth another try
print(f"   ok ({len(ok)} answers, thinking {want}, {rtok} reasoning tokens)")
PY
  if (( rc == 0 )); then return 0; fi
  if (( rc == 2 && ${3:-1} < 3 )); then
    echo "   rate-limited, guard retry ${3:-1} of 2 in ${RETRY_WAIT}s"; sleep "$RETRY_WAIT"
    guard "$model" "$cond" $(( ${3:-1} + 1 )); return 0
  fi
  echo "   full output: $out-$cond.txt"; exit 1
}

run_cell() {  # run_cell <model> <cond>
  local model="$1" cond="$2" out="${OUT_PREFIX}-$(slug "$1")" workers=8 qa="$QA_WORKERS"
  [[ "$cond" == "mem0-e1" ]] && workers=1   # one Mem0 namespace: instances must not overlap
  if [[ "$cond" == "mem0" ]]; then           # as the DeepSeek Mem0 single-turn cell ran:
    qa=2                                     # one worker per pool server, 2 questions each
    if [[ -n "$MEM0_POOL_URLS" ]]; then IFS=, read -ra _pool <<< "$MEM0_POOL_URLS"; workers=${#_pool[@]}; fi
  fi
  echo "== $model / $cond -> $out ($(date -u +%H:%MZ))"
  # Failed agent calls (ok=false: rate limits, timeouts, provider errors) are retried by
  # --resume passes at half the question concurrency each time. Qwen3.8-27B on Near AI came
  # back "API rate limit reached" for 17% of its no-history questions at 8 x 8 (23 Nov).
  # Rows that ARE answers stay as they are, including OpenClaw's "Agent couldn't generate a
  # response" (the model ended without text; the DeepSeek cells keep these as answers too).
  # OpenClaw's own timeout reply ("LLM request failed. Request timed out ...") is NOT an answer:
  # a failed row since 5 Dec, and rows written before that as ok are asked again.
  # Questions with no row at all count as failed too: an instance whose ingest failed
  # completely is skipped with 0 rows written, which a count of bad rows never sees (luna's
  # Mem0 multi-turn cell on hostA, 4 Dec: one MemoryAgentBench instance).
  local pass=0 nbad
  while :; do
    # shellcheck disable=SC2046
    python -u harness.py --conditions "$cond" --framework openclaw --agent-model "openrouter/$model" \
      --sample "$SAMPLE" --all-qa --no-judge --resume --workers "$workers" --qa-workers "$qa" \
      --out "$out" --thinking "$THINKING" $(backend_args "$cond")
    nbad=$(python3 - "$out/$cond.jsonl" "$SAMPLE" <<'PY'
import json, os, re, sys
fp, sample = sys.argv[1], sys.argv[2]
rows = [json.loads(l) for l in open(fp) if l.strip()] if os.path.exists(fp) else []
tmo = re.compile(r"^\s*(LLM request failed\.\s+Request timed out|Request timed out before a response"
                 r"|Request was aborted|LLM request timed out\.)")   # = harness.OPENCLAW_TIMEOUT_REPLY_RE
bad = sum(1 for r in rows if not r.get("ok", True) or r.get("ingest_incomplete")
          or tmo.match(str(r.get("prediction") or "")))
want = {(s["uid"], q["qa_id"]) for s in (json.loads(l) for l in open(sample) if l.strip()) for q in s["qa"]}
miss = len(want - {(r.get("uid"), r.get("qa_id")) for r in rows})
if miss:
    print(f"   {miss} questions have no row (instance skipped, e.g. its ingest failed)", file=sys.stderr)
print(bad + miss)
PY
)
    [[ "$nbad" -eq 0 ]] && break
    if (( pass >= RETRY_PASSES )); then
      echo "!! $model / $cond: $nbad failed or missing rows left after $RETRY_PASSES retry passes; re-run to retry them"
      break
    fi
    pass=$((pass + 1)); qa=$(( qa > 1 ? qa / 2 : 1 ))
    echo "-- $model / $cond: $nbad failed or missing rows; retry pass $pass of $RETRY_PASSES at --qa-workers $qa in ${RETRY_WAIT}s"
    sleep "$RETRY_WAIT"
  done
}

bank_snapshot() {  # bank_snapshot <model> before|after : Hindsight banks around a model's E1 cells
  local base; base="${OUT_PREFIX}-bank-snapshots/hindsight_$(slug "$1")_$(hostname -s)"
  mkdir -p "${OUT_PREFIX}-bank-snapshots"
  if ! python3 hs_bank_snapshot.py "$HS_BASE_URL" > "${base}_$2.json"; then
    echo "!! bank snapshot $2 failed (run continues)"; return 0
  fi
  [[ "$2" == after && -s "${base}_before.json" ]] &&
    echo "-- bank drift from $1 (guard + multi-turn cells): $(python3 hs_bank_snapshot.py --diff "${base}_before.json" "${base}_after.json")"
  return 0
}

E0=(); E1=()
for c in $CELLS; do case "$c" in *-e1) E1+=("$c") ;; *) E0+=("$c") ;; esac; done
echo "== extra backbones: models [$MODELS] cells [$CELLS] phase $PHASE thinking $THINKING sample $SAMPLE"
[[ -n "$REUSE" ]] && echo "   reusing stores from: $REUSE"

for phase in e0 e1; do
  [[ "$PHASE" != "all" && "$PHASE" != "$phase" ]] && continue
  if [[ "$phase" == e0 ]]; then cells=(${E0[@]+"${E0[@]}"}); else cells=(${E1[@]+"${E1[@]}"}); fi
  [[ ${#cells[@]} -eq 0 ]] && continue
  for model in $MODELS; do
    snap=0
    if [[ "$phase" == e1 && " ${cells[*]} " == *" hindsight-e1 "* ]]; then snap=1; fi
    if (( snap )); then bank_snapshot "$model" before; fi
    guard "$model" "${cells[0]}"
    for cond in "${cells[@]}"; do run_cell "$model" "$cond"; done
    if (( snap )); then bank_snapshot "$model" after; fi
  done
done

echo; echo "== validity (tool-call success < 0.90 keeps a cell out of the main results)"
OUT_PREFIX="$OUT_PREFIX" MODELS="$MODELS" CELLS="$CELLS" SAMPLE="$SAMPLE" python3 - <<'PY'
import json, os, re
TMO = re.compile(r"^\s*(LLM request failed\.\s+Request timed out|Request timed out before a response"
                 r"|Request was aborted|LLM request timed out\.)")   # = harness.OPENCLAW_TIMEOUT_REPLY_RE
want = {(s["uid"], q["qa_id"]) for s in (json.loads(l) for l in open(os.environ["SAMPLE"]) if l.strip())
        for q in s["qa"]}
for m in os.environ["MODELS"].split():
    s = m.split("/")[-1]
    s = "".join(ch if ch.isalnum() or ch == "." else "-" for ch in s)
    for c in os.environ["CELLS"].split():
        fp = f"{os.environ['OUT_PREFIX']}-{s}/{c}.jsonl"
        if not os.path.exists(fp):
            continue
        rows = [json.loads(l) for l in open(fp) if l.strip()]
        ok = [r for r in rows if r.get("ok")]
        empty = sum(1 for r in ok if "couldn't generate a response" in str(r.get("prediction")))
        ts = [(r.get("trace") or {}).get("tool_call_success_rate") for r in ok]
        ts = [t for t in ts if t is not None]
        f1 = sum(r.get("f1") or 0 for r in rows) / max(1, len(rows))
        miss = len(want - {(r.get("uid"), r.get("qa_id")) for r in rows})
        # single-turn memory cells: share of answered questions that got any memory (Mem0 about
        # half, the other systems nearly all); a dead or mis-wired store shows up here
        inj = [r.get("injected_items") for r in ok if r.get("injected_items") is not None]
        share = sum(1 for x in inj if x) / len(inj) if inj else None
        # OpenClaw timeout replies still in the file: failed rows left after the retry passes
        # (or, in a file not resumed since 5 Dec, old rows that kept it as an answer)
        tmo = sum(1 for r in rows if r.get("timeout_reply") or TMO.match(str(r.get("prediction") or "")))
        print(f"  {m:28s} {c:22s} rows {len(rows):5d} ok {len(ok):5d} empty {empty:4d} F1 {100*f1:5.1f}"
              + (f"  missing {miss}" if miss else "")
              + (f"  timed out {tmo}" if tmo else "")
              + (f"  memory on {100*share:5.1f}%" if share is not None else "")
              + ("  !! little memory: check the store" if share is not None and share < 0.25 else "")
              + (f"  tool success {100*sum(ts)/len(ts):5.1f}%" if ts else ""))
PY
