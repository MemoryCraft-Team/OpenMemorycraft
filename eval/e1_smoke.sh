#!/usr/bin/env bash
# E1 smoke test and token-field health check in one shot.
#
# Runs ONE tiny E1 condition on OpenClaw (a couple of QA on 1 instance), then
# inspects a REAL session jsonl to confirm the AgentTrace token fields are actually
# captured. If this passes, E1 -> E4 cost accounting is trustworthy. If not, it
# prints exactly which knob to turn.
#
#   COND=memgpt-e1 bash e1_smoke.sh   # DEFAULT-ish: no server needed (workspace files)
#   COND=mem0-e1   bash e1_smoke.sh   # also validates set_native_tool_mode (autoRecall off)
#   COND=memos-e1  bash e1_smoke.sh   # also load-tests the new MemOS registerTool wrapper
#
# Prereqs per COND (see PIPELINE.md / E1_README.md):
#   memgpt-e1 : bash setup_memgpt_plugin.sh   (installs memory-engine 5.3.0 AND declares its
#               tools; a plain `openclaw plugins install` leaves the agent with no memory tool
#               on OpenClaw >= 2026.7)
#   mem0-e1   : mem0 server up at --mem-base-url (:8420) + bash setup_mem0_plugin.sh
#   memos-e1  : MemOS server up (:8001) + bash setup_memos_plugin.sh + relink for the wrapper
set -euo pipefail

COND="${COND:-memgpt-e1}"
N="${N:-1}"                                   # instances to sample (keep tiny)
OUT="${OUT:-results/smoke}"
AGENT_MODEL="${AGENT_MODEL:-deepseek/deepseek-v4-pro}"

# Use the conda env you're ALREADY in (e.g. aiagent); only activate one if none is
# active. Override the fallback name with CONDA_ENV=... (default mc for the server).
if [ -z "${CONDA_DEFAULT_ENV:-}" ]; then
  for c in ~/anaconda3 ~/miniconda3 ~/miniforge3 /opt/homebrew/Caskroom/miniconda/base; do
    [ -f "$c/etc/profile.d/conda.sh" ] && { . "$c/etc/profile.d/conda.sh"; break; }
  done
  conda activate "${CONDA_ENV:-mc}" 2>/dev/null || echo "[warn] no conda env activated; using python: $(command -v python || command -v python3)"
fi
# openclaw: prefer the install.sh binary (~/.openclaw/bin) over the npm copy
export PATH="$HOME/.openclaw/bin:$HOME/.npm-global/bin:$PATH"
[ -f ./.env ] && { set -a && . ./.env && set +a; }

# tiny sample: first N instances only (tip: pick a small one — a longmemeval line
# ingests in seconds; a locomo line can take a few minutes).
# SAMPLE: the file to take the first N instances from. With --reuse-stores in EXTRA_ARGS use
# sample_e1_rev1.jsonl, whose instances are the ones the reused stores were built for.
# Own temp file per run: with one fixed /tmp path, two smokes started at once on a host (e.g.
# an OpenClaw and a Hermes window) could each read the other's instance.
SMOKE_SAMPLE=$(mktemp "${TMPDIR:-/tmp}/e1_smoke_sample.XXXXXX")
trap 'rm -f "$SMOKE_SAMPLE"' EXIT
head -n "$N" "${SAMPLE:-sample.jsonl}" > "$SMOKE_SAMPLE"
rm -rf "$OUT"

# FRAMEWORK=hermes: same checks for Hermes (needs HERMES_PROVIDER/HERMES_MODEL and a set-up
# eval home, bash setup_hermes_eval.sh). EXTRA_ARGS passes backend URLs, e.g.
#   EXTRA_ARGS="--sm-base-url http://127.0.0.1:8787 --sm-api-key local-dev-token"
FRAMEWORK="${FRAMEWORK:-openclaw}"
# THINKING=<level>: pass --thinking to the harness and check the sessions really ran at it
# (extra backbones must match DeepSeek V4 Flash, which ran every cell of the paper at "high").
THINK_ARGS=(); [ -n "${THINKING:-}" ] && THINK_ARGS=(--thinking "$THINKING")
export THINKING="${THINKING:-}"
echo "=== E1 smoke: $COND  (max-qa 2, $N instance(s), framework=$FRAMEWORK, model=$AGENT_MODEL${THINKING:+, thinking=$THINKING}) ==="
# shellcheck disable=SC2086
python harness.py --conditions "$COND" --framework "$FRAMEWORK" \
  --sample "$SMOKE_SAMPLE" --max-qa 2 --no-judge \
  --agent-model "$AGENT_MODEL" --workers 1 --qa-workers 1 --out "$OUT" ${THINK_ARGS[@]+"${THINK_ARGS[@]}"} ${EXTRA_ARGS:-}

echo; echo "=== raw session inspection (distinct usage keys) ==="
SESS=$(find "$OUT/transcripts/openclaw/$COND/sessions" -name '*.jsonl' 2>/dev/null | head -1 || true)
if [ "$FRAMEWORK" != "openclaw" ]; then
  echo "(skipped for $FRAMEWORK: its trace comes from the usage file + the eval home's state.db)"
elif [ -n "$SESS" ]; then
  echo "session: $SESS"
  python e1_trace.py "$SESS"
else
  echo "!! no session jsonl under $OUT/transcripts/openclaw/$COND/sessions"
  echo "   (OpenClaw may not have persisted it; the verdict below still works off the row's"
  echo "    stdout-derived trace, but you can't map raw usage keys without the session file.)"
fi

echo; echo "=== VERDICT (from the row's captured trace) ==="
python3 - "$OUT/$COND.jsonl" <<'PY'
import json, os, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
if not rows:
    print("FAIL: no rows written — the agent call likely errored. Inspect the run log."); sys.exit(1)
tr = next((r["trace"] for r in rows if r.get("trace")), None)
if not tr:
    print("FAIL: rows exist but none carry a `trace` block (is COND an *-e1 condition?)."); sys.exit(1)
tok = sum((tr.get(k) or 0) for k in ("tokens_in_cache_miss", "tokens_in_cache_hit", "tokens_out"))
errs = [r.get("error") or r.get("prediction") for r in rows
        if not r.get("ok") or str(r.get("prediction") or "").startswith("HTTP ")]
if errs:
    print(f"FAIL: {len(errs)}/{len(rows)} rows are failed agent calls, e.g. {str(errs[0])[:200]!r}")
other = {}
for r in rows:
    for k, v in ((r.get("trace") or {}).get("other_tool_calls") or {}).items():
        other[k] = other.get(k, 0) + v
sys.path.insert(0, ".")
from e1_trace import MEMORY_TOOL_NAMES
offered = sorted({t for r in rows for t in ((r.get("trace") or {}).get("offered_tools") or [])})
extra = [t for t in offered if t != "session_status" and t not in MEMORY_TOOL_NAMES]
has_offer = any((r.get("trace") or {}).get("offered_tools") is not None for r in rows)
checks = [
    ("agent calls ok     (no failed / HTTP-error rows)",           not errs),
    ("usage_found        (token fields recognised)",            tr.get("usage_found") is True),
    ("token split > 0    (cache_miss + cache_hit + out)",       tok > 0),
    ("n_turns >= 1       (a model call happened)",              (tr.get("n_turns") or 0) >= 1),
    ("retrieval_call>0   (agent actually called the memory tool)", (tr.get("retrieval_call_count") or 0) > 0),
    ("tool_success>=0.9  (tool calls succeeded)",               (tr.get("tool_call_success_rate") or 0) >= 0.9),
    ("session_found      (trace read from the session file)",   all((r.get("trace") or {}).get("session_found") for r in rows)),
    (f"lockdown           (no non-memory tool calls; got {other or 'none'})",
     not any(k != "session_status" for k in other)),
    (f"offered tools      (only the memory system's tools; offered {offered}"
     + (f", EXTRA {extra}" if extra else "") + ")",
     has_offer and not extra),
]
want = os.environ.get("THINKING")
if want:
    import glob, re
    d, cond = os.path.dirname(sys.argv[1]), os.path.basename(sys.argv[1])[:-len(".jsonl")]
    levels, rtok = set(), 0
    for f in glob.glob(f"{d}/transcripts/openclaw/{cond}/sessions/*.jsonl"):
        s = open(f, errors="replace").read()
        lv = re.findall(r'"thinkingLevel":"([a-z]+)"', s)
        levels.add(lv[-1] if lv else "none")
        rtok += sum(int(x) for x in re.findall(r'"reasoningTokens":(\d+)', s))
    checks.append((f"thinking level     ({want} wanted; sessions show {sorted(levels) or 'none'})",
                   levels == {want}))
    if want != "off":
        checks.append((f"reasoning tokens   (> 0 at {want}; got {rtok})", rtok > 0))
allok = True
for name, ok in checks:
    allok = allok and ok
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
print("\n  trace:", json.dumps(tr, ensure_ascii=False))
print("\n" + ("ALL PASS -> E1 token accounting is verified; E4/E4b can trust these numbers."
              if allok else "SOME FAIL -> see the guidance below before running E1 at scale."))
PY

cat <<'TIPS'

--- if something FAILED ---
* usage_found / token split = 0
    The provider's token keys differ from what e1_trace.py knows. Look at the
    "distinct usage-object keys" printed above and add the real spellings to the
    *_KEYS sets at the top of e1_trace.py (that's the ONLY change needed), then re-run.
* retrieval_call = 0
    The agent didn't call the memory tool. Either autoRecall is still auto-injecting
    (so the agent never needs the tool) or the tool name isn't in MEMORY_TOOL_NAMES.
    Check:  openclaw config get plugins.entries.<plugin-id>.config   (autoRecall/autoCapture
    should be false for the *-e1 condition), and confirm the tool registered:
    the run log prints "[e1] native-tool mode for <id>".
* tool_success < 0.9
    Tool calls are erroring (bad args / backend down). Open the session jsonl above.
* lockdown
    The agent called shell/file/web/session tools. The run log should print
    "[tools] <agent>: {'profile': 'minimal', 'alsoAllow': ['<plugin-id>']}"; check
    openclaw config get agents.list  for that agent's "tools" entry.
TIPS
