#!/usr/bin/env bash
# Matched tool: every memory system behind the same search tool and prompt.
#
# Multi-turn on DeepSeek V4 Flash / OpenClaw with ONE neutral tool for every memory system:
# mc-matched-recall's `search_memory` (same name, description, single `query` parameter),
# whose result is the single-turn MEMORIES block of that system's single-turn recall (same
# k, score cut, Hindsight token limit), served by the harness. So <sys>-e1m differs from
# the single-turn cell only in who writes the query and how often, and from the main
# multi-turn cell <sys>-e1 only in the plugin's prompt surface and result format.
#
# One host's cells at a time (one harness per host):
#   hostA: CELLS=mem0-e1m                                  (Mem0 server :8420, mem0ai 2.0.14)
#   hostB: CELLS="supermemory-e1m memos-e1m memgpt-e1m"     (Supermemory :8787, MemOS :8001)
#   hostC: CELLS=hindsight-e1m                             (Hindsight daemon :9100)
#
#   MODE=smoke CELLS=... bash run_matched_tool.sh   # 5 questions per cell + verdict (default)
#   MODE=full  CELLS=... bash run_matched_tool.sh   # every question, retry passes, report
#   SUBSET=var ...                                  # the 197 questions of the repeats
#                                                   # (sample_var.jsonl; default: all 1,209)
#
# Stores: Supermemory / MemOS / Hindsight read the stores the main grid read (REUSE below:
# the same files the single-turn eq-e0 cells and the extra-backbone grid reused). Mem0 and
# MemGPT keep no per-instance store and re-ingest, as every other run of them does.
# The plugin must be installed once per host (prints the command if it is not).
set -euo pipefail
cd "$(dirname "$0")"

CELLS="${CELLS:?set CELLS to the cells of this host, see the header}"
MODE="${MODE:-smoke}"
SUBSET="${SUBSET:-all}"
AM="${AM:-openrouter/deepseek/deepseek-v4-flash}"
WORKERS="${WORKERS:-8}"             # questions of one instance answered at once
RETRY_PASSES="${RETRY_PASSES:-3}"
RETRY_WAIT="${RETRY_WAIT:-120}"
E0_DIR="${E0_DIR:-results/eq-e0}"   # single-turn cells the tool's result size is compared with
SM_BASE_URL="${SM_BASE_URL:-http://127.0.0.1:8787}"
SM_API_KEY="${SM_API_KEY:-local-dev-token}"
MEMOS_BASE_URL="${MEMOS_BASE_URL:-http://127.0.0.1:8001}"
HS_BASE_URL="${HS_BASE_URL:-http://127.0.0.1:9100}"
MEM0_BASE_URL="${MEM0_BASE_URL:-http://127.0.0.1:8420}"
PLUGIN_DIR="$(cd .. && pwd)/mem_sys/mc-matched-recall"

md5of() { if command -v md5sum >/dev/null; then md5sum "$1" | cut -d' ' -f1; else md5 -q "$1"; fi; }

case "$SUBSET" in
  all) SAMPLE=sample_e1_rev1.jsonl; WANT_MD5=386925e7c5516f80aede1ff51b639e5f; OUT="${OUT:-results/eq-e1m}" ;;
  var) SAMPLE=sample_var.jsonl; WANT_MD5=16b60afe847dba546040c328d307ad12; OUT="${OUT:-results/eq-e1m-var}" ;;
  *) echo "!! SUBSET must be all or var"; exit 1 ;;
esac
if [[ "$SUBSET" == var && ! -f "$SAMPLE" ]]; then
  # same construction as run_variance.sh: the first 4 instances per benchmark of
  # sample_e1.jsonl; the md5 check below proves it is the file the repeats used
  python3 - <<'PY'
import json, collections
per = collections.defaultdict(list)
for line in open("sample_e1.jsonl"):
    per[json.loads(line)["source"]].append(line)
open("sample_var.jsonl", "w").writelines([l for s in sorted(per) for l in per[s][:4]])
PY
fi
got=$(md5of "$SAMPLE")
if [[ "$got" != "$WANT_MD5" ]]; then
  echo "!! $SAMPLE md5 $got, expected $WANT_MD5 (the file every other cell used); stopping"; exit 1
fi

reuse_for() {
  case "$1" in
    supermemory-e1m) echo results/rev1-e1/supermemory-e1.jsonl ;;
    memos-e1m)       echo results/rev1-e1/memos-e1.jsonl ;;
    hindsight-e1m)   echo results/rev1-e1/hindsight-e1.jsonl ;;
    mem0-e1m|memgpt-e1m) echo "" ;;
    *) echo "!! unknown cell $1 (have mem0-e1m supermemory-e1m memos-e1m hindsight-e1m memgpt-e1m)" >&2; exit 1 ;;
  esac
}
REUSE=""
for c in $CELLS; do
  r=$(reuse_for "$c")
  if [[ -n "$r" ]]; then
    [[ -f "$r" ]] || { echo "!! $c reads the stores listed in $r, which is not on this host"; exit 1; }
    REUSE="${REUSE:+$REUSE,}$r"
  fi
done
BACKEND=(--sm-base-url "$SM_BASE_URL" --sm-api-key "$SM_API_KEY" --memos-base-url "$MEMOS_BASE_URL"
         --hs-base-url "$HS_BASE_URL" --mem-base-url "$MEM0_BASE_URL")
[[ -n "$REUSE" ]] && BACKEND+=(--reuse-stores "$REUSE")

# ---- preflight -----------------------------------------------------------------------
installed=$(python3 -c 'import json,os; e=json.load(open(os.path.expanduser("~/.openclaw/openclaw.json"))).get("plugins",{}).get("entries",{}); print("yes" if "mc-matched-recall" in e else "no")')
if [[ "$installed" != yes ]]; then
  echo "!! mc-matched-recall is not installed on this host. Once:"
  echo "   openclaw plugins install $PLUGIN_DIR --link"
  exit 1
fi
for c in $CELLS; do
  case "$c" in
    mem0-e1m) curl -sf "$MEM0_BASE_URL/health" >/dev/null || { echo "!! no Mem0 server at $MEM0_BASE_URL"; exit 1; }
              [[ -n "${MC_TOKEN_PROXY:-}" ]] || echo "[warn] MC_TOKEN_PROXY unset: Mem0's extraction calls go unmetered" ;;
    hindsight-e1m) curl -sf "$HS_BASE_URL/health" >/dev/null || { echo "!! no Hindsight daemon at $HS_BASE_URL"; exit 1; } ;;
  esac
done
echo "== matched tool: cells [$CELLS] mode $MODE sample $SAMPLE ($(grep -c . "$SAMPLE") instances) out $OUT"
[[ -n "$REUSE" ]] && echo "   reusing stores from: $REUSE"
COMMA=$(echo $CELLS | tr ' ' ',')

if [[ "$MODE" == smoke ]]; then
  # the first LoCoMo instance of the sample: every system has memory for it (Mem0 extracts
  # nothing from AMA-Bench) and the reused stores hold it
  SMP=$(mktemp "${TMPDIR:-/tmp}/e16_smoke.XXXXXX"); trap 'rm -f "$SMP"' EXIT
  python3 - "$SAMPLE" "$SMP" <<'PY'
import json, sys
for line in open(sys.argv[1]):
    if json.loads(line)["source"] == "locomo":
        open(sys.argv[2], "w").write(line); break
PY
  OUTS="${OUT}-smoke"; rm -rf "$OUTS"
  python -u harness.py --conditions "$COMMA" --framework openclaw --agent-model "$AM" \
    --sample "$SMP" --max-qa 5 --no-judge --workers 5 --out "$OUTS" "${BACKEND[@]}" 2>&1 | tee "$OUTS.log"
  python3 e16_report.py --smoke "$OUTS" $CELLS --e0-dir "$E0_DIR" --rows 5
  exit $?
fi

[[ "$MODE" == full ]] || { echo "!! MODE must be smoke or full"; exit 1; }
for cell in $CELLS; do
  pass=0; w="$WORKERS"
  while :; do
    echo "== $cell -> $OUT ($(date -u +%H:%MZ), pass $pass, $w at once)"
    python -u harness.py --conditions "$cell" --framework openclaw --agent-model "$AM" \
      --sample "$SAMPLE" --all-qa --no-judge --resume --workers "$w" --out "$OUT" "${BACKEND[@]}"
    nbad=$(python3 - "$OUT/$cell.jsonl" "$SAMPLE" <<'PY'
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
    print(f"   {miss} questions have no row (instance skipped: no reused store, or its ingest failed)",
          file=sys.stderr)
print(bad + miss)
PY
)
    [[ "$nbad" -eq 0 ]] && break
    if (( pass >= RETRY_PASSES )); then
      echo "!! $cell: $nbad failed or missing rows left after $RETRY_PASSES retry passes; re-run to retry them"
      break
    fi
    pass=$((pass + 1)); w=$(( w > 1 ? w / 2 : 1 ))
    echo "-- $cell: $nbad failed or missing rows; retry pass $pass of $RETRY_PASSES in ${RETRY_WAIT}s"
    sleep "$RETRY_WAIT"
  done
done

echo; echo "== report (tool success < 90% keeps a cell out of the main results)"
python3 e16_report.py --report "$OUT" $CELLS --e0-dir "$E0_DIR"
echo
echo "Next: judge with the paper's judge (rows were written with --no-judge):"
echo "   JUDGE_PROVIDER=openrouter JUDGE_MODEL=anthropic/claude-haiku-4.5 ./rejudge.sh $OUT"
