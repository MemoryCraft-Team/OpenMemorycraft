#!/usr/bin/env bash
# One backbone under Hermes: the twelve cells of the grid on the aligned 1,209 questions (both baselines and the five
# memory systems under harness-issued and agent-issued retrieval).
#
#   bash setup_hermes_eval.sh                  # once: a clean Hermes home, its built-in memory and extra tools off
#   python patch_hermes_oneshot_settings.py    # once: one-shot mode then passes the reasoning effort
#   MODEL=openai/gpt-5.6-luna HERMES_REASONING=high REUSE="<rows files that name the stores>" CELLS="..." \
#     bash run_backbone_hermes.sh 2>&1 | tee -a hermes_backbone.log
#
# Cells (CELLS; the default is the eight that need no Supermemory or MemOS store) and what each needs on this host:
#   baseline-nohistory baseline-fullcontext   nothing (full context at 60,000 characters and 150 s, as every baseline)
#   memgpt-e0 memgpt-e1                       the memory-engine and its Hermes provider; re-ingests each history
#   mem0 mem0-e1                              local Mem0 servers, started here on fresh stores and stopped after the cell
#                                             (MEM0_POOL_FIRST, MEM0_POOL_N, MEM0_E1_PORT); extraction through MEM0_PROXY
#   hindsight hindsight-e1                    the Hindsight banks that the OpenClaw runs built, at HS_BASE_URL, and in REUSE the
#                                             rows of the OpenClaw Hindsight agent-issued run (their session ids name the banks)
#   supermemory memos supermemory-e1 memos-e1 their servers at SM_BASE_URL and MEMOS_BASE_URL, the embeddings server at EMBED_URL
#                                             in the version that embedded the stores (EMBED_VERSION), and in REUSE the rows
#                                             that name the stores. Harness-issued first: the agent may write to a store.
# Settings:
#   HERMES_REASONING=<level>      reasoning effort under Hermes; empty = Hermes's default (medium). The paper's cells: high.
#   HERMES_PROVIDER_ONLY=<name>   OpenRouter provider(s) allowed; empty = no preference.
#   OUT                           results folder; default results/eq-hermes-bb-<model>[-<level>]
#   HERMES_COMMIT, HERMES_SRC, MC_HERMES_HOME   the Hermes build (v0.19.0, commit 0fa5e41) and the eval home
#
# What it does: clears settings that earlier runs left in the shell and lists the ones given; checks every server a cell
# needs before that cell; starts each cell with a pilot (1 history, 2 questions) that has to pass; prints the account
# balance before each cell and stops below MIN_LEFT dollars; gives failed rows up to RETRY_PASSES more passes at halved
# concurrency; after every pilot and every cell reads Hermes's session log and flags the cell unless every session carries
# the reasoning setting asked for. Running it again continues where it stopped. Rows are not judged here (rejudge.sh).
# Below this header the script is as it ran for the paper's Hermes cells.
cd "${EVAL:-$(dirname "$0")}" || exit 1
set -uo pipefail
set -a && . ./.env && set +a
stray=""
for v in MEM0_EMBEDDER MEM0_EMBED_MODEL MEM0_EMBED_BASE_URL MEM0_EMBED_KEY MEM0_EMBED_DIMS MEM0_MAX_TOP_K MEM0_SEARCH_THRESHOLD \
         MEM0_LLM_MAX_TOKENS MEM0_DISABLE_REASONING MEM0_ALLOW_OLD MEM0_LLM_KEY MEM0_CHROMA_PATH MEM0_PORT MEM0_HOST MEM0_USER_ID \
         MC_HERMES_HS_NATIVE MC_HERMES_MEM0_NATIVE HERMES_USAGE_DIR HERMES_USAGE_FILE HERMES_TOOLSETS HERMES_HOME \
         HERMES_INFERENCE_MODEL HERMES_INFERENCE_PROVIDER HERMES_SM_SEARCH_MODE MC_MEMGPT_WORKSPACE THINKING N; do
  [[ -n "${!v:-}" ]] && { stray+=" $v"; unset "$v"; }
done
given=""   # this script's own settings that arrive from outside: the command line, or an old export in this tmux window
for v in MODEL CELLS SAMPLE OUT REUSE HS_BASE_URL SM_BASE_URL MEMOS_BASE_URL MEM0_POOL_FIRST MEM0_POOL_N MEM0_E1_PORT MEM0_PROXY \
         HERMES_COMMIT HERMES_SRC MC_HERMES_HOME HERMES_BIN RETRY_PASSES RETRY_WAIT PILOT_WAIT RESUME PILOT NEED MIN_LEFT \
         HS_VERSION HS_WAIT ALLOW_OTHER EVAL EMBED_URL EMBED_VERSION ALLOW_E1_FIRST HERMES_REASONING HERMES_PROVIDER_ONLY; do
  [[ -n "${!v:-}" ]] && given+=" $v=${!v}"
done

MODEL="${MODEL:-openai/gpt-5.6-luna}"
AM="openrouter/$MODEL"; export HERMES_PROVIDER=openrouter HERMES_MODEL="$MODEL"
slug() { local s="${1##*/}"; echo "${s//[^A-Za-z0-9.]/-}"; }
CELLS="${CELLS:-baseline-nohistory baseline-fullcontext memgpt-e0 mem0 hindsight memgpt-e1 hindsight-e1 mem0-e1}"
SMP="${SAMPLE:-sample_e1_rev1.jsonl}"
HERMES_REASONING="${HERMES_REASONING:-}"          # reasoning effort under Hermes (none minimal low medium high xhigh); empty = Hermes's default, medium
HERMES_PROVIDER_ONLY="${HERMES_PROVIDER_ONLY:-}"  # OpenRouter provider(s) allowed, comma-separated (e.g. openai); empty = no preference
OUT="${OUT:-results/eq-hermes-bb-$(slug "$MODEL")${HERMES_REASONING:+-$HERMES_REASONING}}"
REUSE="${REUSE:-}"
HS_BASE_URL="${HS_BASE_URL:-http://127.0.0.1:9100}"
SM_BASE_URL="${SM_BASE_URL:-http://127.0.0.1:8787}"; SM_API_KEY="${SM_API_KEY:-local-dev-token}"
MEMOS_BASE_URL="${MEMOS_BASE_URL:-http://127.0.0.1:8001}"
EMBED_URL="${EMBED_URL:-http://127.0.0.1:11500}"; EMBED_VERSION="${EMBED_VERSION:-0.11.}"   # the server Supermemory and MemOS embed with, and the version (prefix) that embedded the original stores
MEM0_POOL_FIRST="${MEM0_POOL_FIRST:-8421}"; MEM0_POOL_N="${MEM0_POOL_N:-7}"; MEM0_E1_PORT="${MEM0_E1_PORT:-8430}"
MEM0_PROXY="${MEM0_PROXY:-http://127.0.0.1:8899}"
HERMES_COMMIT="${HERMES_COMMIT:-0fa5e41}"          # the build of every Hermes cell in the paper (v0.19.0)
HERMES_SRC="${HERMES_SRC:-$HOME/.hermes/hermes-agent}"; MC_HERMES_HOME="${MC_HERMES_HOME:-$HOME/.hermes-mc}"
export MC_HERMES_HOME HERMES_PY="$HERMES_SRC/venv/bin/python" HERMES_AGENT_DIR="$HERMES_SRC"   # the harness and its probe read these: one Hermes for all
RETRY_PASSES="${RETRY_PASSES:-3}"; RETRY_WAIT="${RETRY_WAIT:-120}"; PILOT_WAIT="${PILOT_WAIT:-60}"
RESUME="${RESUME:-0}"; PILOT="${PILOT:-1}"
NEED="${NEED:-75}"                                   # dollars for the 8 default cells (agent, 2 Mem0 builds, judge, margin); 110 with Supermemory and MemOS
MIN_LEFT="${MIN_LEFT:-5}"                            # dollars: below this no further cell is started
HS_VERSION="${HS_VERSION:-1.2.3}"; HS_WAIT="${HS_WAIT:-900}"   # the Hindsight server version that has served the banks to every cell since 20 Nov; seconds to wait for it
OLD=memserver/old_stores_before_hermes_bb
ONESHOT_MARK="MemoryCraft patch: one-shot reads reasoning and provider routing"
oneshot_patched() { grep -q "$ONESHOT_MARK" "$HERMES_SRC/hermes_cli/oneshot.py" 2>/dev/null; }
export MC_TOKEN_PROXY="$MEM0_PROXY"                  # tag extraction calls per instance in the proxy log
has() { [[ " $CELLS " == *" $1 "* ]]; }
balance() { curl -s -m 20 https://openrouter.ai/api/v1/credits -H "Authorization: Bearer $OPENROUTER_API_KEY" |
            python3 -c 'import json,sys; d=json.load(sys.stdin)["data"]; print(round(d["total_credits"]-d["total_usage"],2))' 2>/dev/null || true; }
hs_reuse_check() {  # <Hindsight URL> <rows file>: one line of counts; fails unless every bank the rows name is there
  python3 - "$1" "$2" <<'PY'
import json, re, sys, urllib.request
base, rows = sys.argv[1].rstrip("/"), sys.argv[2]
KNOWN_EMPTY = {"bank-mc-hindsight-e1-i32-reea213"}   # 0 facts in every snapshot since November (all cells saw it so)
pat = re.compile(r"^(mc-.+-i\d+)-q\d+-(r[0-9a-f]+)$")
want = set()
for l in open(rows):
    try: r = json.loads(l)
    except Exception: continue
    m = pat.match(r.get("session_id") or "")
    if m and r.get("ok") and not r.get("ingest_incomplete"): want.add(f"bank-{m.group(1)}-{m.group(2)}")
try:
    with urllib.request.urlopen(f"{base}/v1/default/banks?limit=5000", timeout=120) as f:
        banks = {b["bank_id"]: (b.get("fact_count") or 0) for b in json.load(f)["banks"]}
except Exception as e:
    sys.exit(f"no bank list from {base} ({e})")
missing = sorted(want - set(banks)); empty = sorted(b for b in want if b in banks and not banks[b])
print(f"{len(banks)} banks, {sum(banks.values())} facts on the server; the reuse rows name {len(want)}: "
      f"{len(want) - len(missing) - len(empty)} with facts, {len(empty)} empty, {len(missing)} missing; "
      f"{sum(banks.get(b, 0) for b in want)} facts in the named banks")
bad = missing + sorted(set(empty) - KNOWN_EMPTY)
if bad or not want: sys.exit(f"banks missing or newly empty, e.g. {bad[:3]}")
PY
}
hs_file() {  # the REUSE file whose rows name the Hindsight banks
  local f; [[ -n "$REUSE" ]] || return 1
  IFS=, read -ra _hf <<< "$REUSE"; for f in "${_hf[@]}"; do grep -q -m1 '"mc-hindsight' "$f" 2>/dev/null && { echo "$f"; return 0; }; done; return 1; }
hs_ok() {  # Hindsight usable right now: healthy, the pinned version, every named bank there. Prints why not.
  local v f line
  curl -fs -m 10 -o /dev/null "$HS_BASE_URL/health" || { echo "no healthy answer from $HS_BASE_URL/health (tunnel, daemon or its database down)"; return 1; }
  v=$(curl -s -m 10 "$HS_BASE_URL/version" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("api_version"))' 2>/dev/null || true)
  [[ "$v" == "$HS_VERSION" ]] || { echo "the Hindsight server is version '${v:-unknown}', not $HS_VERSION"; return 1; }
  f=$(hs_file) || { echo "no REUSE file with Hindsight rows (their session ids name the banks)"; return 1; }
  line=$(hs_reuse_check "$HS_BASE_URL" "$f" 2>&1) || { echo "$line"; return 1; }
  echo "version $v; $line"
}

needs_embed() { [[ "$1" == supermemory* || "$1" == memos* ]]; }
embed_ok() {  # Supermemory and MemOS embed every question with this server: it must be the version that embedded the stores
  local v; v=$(curl -s -m 10 "$EMBED_URL/api/version" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("version"))' 2>/dev/null || true)
  [[ -n "$v" && "$v" == "$EMBED_VERSION"* ]] || { echo "the embeddings server at $EMBED_URL is version '${v:-unreachable}', not $EMBED_VERSION*"; return 1; }
  echo "embeddings server $v at $EMBED_URL"
}
store_rows_ok() {  # <supermemory|memos>: a REUSE file names this backend's stores, and its rows were built under EMBED_VERSION
  python3 - "$REUSE" "$1" "$EMBED_VERSION" <<'PY'
import collections, json, sys
files, name, want = [f for f in sys.argv[1].split(",") if f], sys.argv[2], sys.argv[3]
for fp in files:
    try: rows = [json.loads(l) for l in open(fp) if l.strip()]
    except Exception as e: sys.exit(f"cannot read {fp} ({e})")
    mine = [r for r in rows if str(r.get("session_id") or "").startswith(f"mc-{name}-e1-") and r.get("ok") and not r.get("ingest_incomplete")]
    if not mine: continue
    # rows of the store rebuild without a version are its first build, made under 0.32.5-rc0
    ver = collections.Counter(r.get("embed_server_version") or ("not recorded, first rebuild" if r.get("built_by") == "e17_build_stores.py" else "not recorded") for r in mine)
    bad = {v: n for v, n in ver.items() if v != "not recorded" and not v.startswith(want)}
    if bad: sys.exit(f"{fp}: stores built under another embeddings server {bad}; these are not the stores to read")
    print(f"{len({r['uid'] for r in mine})} {name} stores named in {fp}, embeddings server at build: {dict(ver)}"); sys.exit(0)
sys.exit(f"no REUSE file names {name} stores (rows with session ids mc-{name}-e1-...)")
PY
}
command -v "${HERMES_BIN:-hermes}" >/dev/null 2>&1 || export HERMES_BIN="$HOME/.local/bin/hermes"   # tmux shells without ~/.local/bin on PATH
echo "== Hermes, $AM: cells [$CELLS] -> $OUT ($(hostname -s), $(date -u +%d%b_%H:%MZ))"
[[ -z "$stray" ]] || echo "   variables left in this shell by earlier runs, cleared for this one:$stray"
echo "   settings given from outside (one that is not on your command line is an old export in this shell: stop and unset it):${given:- none}"
# ---------------------------------------------------------------- checks: nothing is started before all pass
fail=0; no() { echo "!! $*"; fail=1; }
[[ "${CONDA_DEFAULT_ENV:-}" == mc ]] || no "conda env mc is not active (conda activate mc)"
grep -q "def mem0_guard" harness.py && grep -q 'fp.name == "mem0_guard.jsonl"' harness.py || no "harness.py lacks the Mem0 guard or its summary fix: git pull"
[[ -f "$SMP" && "$(md5sum < "$SMP" | cut -c1-8)" == 386925e7 ]] || no "$SMP is missing or is not the aligned sample (md5 386925e7)"
hc=$(git -C "$HERMES_SRC" rev-parse --short=7 HEAD 2>/dev/null || true)
[[ "$hc" == "$HERMES_COMMIT" ]] || no "Hermes at $HERMES_SRC is '${hc:-not found}', not $HERMES_COMMIT: check that commit out and reinstall its venv before any cell (one build for all Hermes cells)"
[[ -x "$(command -v "${HERMES_BIN:-hermes}")" ]] || no "the hermes command is not found (set HERMES_BIN)"
[[ -f "$MC_HERMES_HOME/config.yaml" ]] || no "$MC_HERMES_HOME is not set up: bash setup_hermes_eval.sh"
for c in $CELLS; do
  case "$c" in
    baseline-nohistory|baseline-fullcontext) ;;
    memgpt-e0|memgpt-e1) [[ -e "$MC_HERMES_HOME/plugins/mc_memgpt" ]] || no "$c: provider mc_memgpt is not linked into $MC_HERMES_HOME/plugins (setup_hermes_eval.sh; memory-engine must be installed)";;
    mem0|mem0-e1) [[ -e "$MC_HERMES_HOME/plugins/mc_mem0" ]] || no "$c: provider mc_mem0 is not linked";;
    hindsight|hindsight-e1) [[ -e "$MC_HERMES_HOME/plugins/mc_hindsight" ]] || no "$c: provider mc_hindsight is not linked";;
    supermemory|supermemory-e1) curl -fs -m 8 -o /dev/null "$SM_BASE_URL/health" || no "$c: no Supermemory server at $SM_BASE_URL (is the tunnel to hostC for 8787 up?)"
                    [[ "$c" != supermemory-e1 ]] || "$HERMES_PY" -c "import supermemory" 2>/dev/null || no "$c: the supermemory SDK is not in Hermes's venv (install it there)"
                    [[ "$c" != supermemory-e1 ]] || grep -q "MemoryCraft patch: self-hosted /v3/search" "$HERMES_SRC/plugins/memory/supermemory/__init__.py" 2>/dev/null || no "$c: Hermes's Supermemory provider is not patched for a self-hosted server (patch_hermes_supermemory.py)";;
    memos|memos-e1) [[ -e "$MC_HERMES_HOME/plugins/mc_memos" ]] || no "$c: provider mc_memos is not linked"
                    curl -fs -m 8 -o /dev/null "$MEMOS_BASE_URL/docs" || no "$c: no MemOS server at $MEMOS_BASE_URL (is the tunnel to hostC for 8001 up?)";;
    *) no "unknown cell $c";;
  esac
done
if [[ -n "$REUSE" ]]; then IFS=, read -ra _r <<< "$REUSE"; for f in "${_r[@]}"; do [[ -s "$f" ]] || no "REUSE file $f is missing or empty"; done; fi
if [[ -n "$HERMES_REASONING$HERMES_PROVIDER_ONLY" ]]; then
  oneshot_patched || no "HERMES_REASONING / HERMES_PROVIDER_ONLY need Hermes's one-shot mode patched: python patch_hermes_oneshot_settings.py"
  [[ -z "$HERMES_REASONING" || " none minimal low medium high xhigh " == *" $HERMES_REASONING "* ]] || no "HERMES_REASONING=$HERMES_REASONING is not one of: none minimal low medium high xhigh"
fi
if has hindsight || has hindsight-e1; then
  [[ -n "$REUSE" ]] || no "hindsight cells need REUSE=<rows of the OpenClaw Hindsight agent-issued run> (their session ids name the banks)"
  if hsline=$(hs_ok); then echo "   Hindsight at $HS_BASE_URL: $hsline"
  else no "Hindsight at $HS_BASE_URL is not usable: $hsline. Is the tunnel from hostC up, and its daemon and database running?"; fi
fi
for b in supermemory memos; do
  if has "$b" || has "$b-e1"; then
    if line=$(embed_ok); then echo "   $line"; else no "$b cells: $line (is the tunnel to hostC for 11500 up? the stores hold vectors of that version)"; fi
    if line=$(store_rows_ok "$b" 2>&1); then echo "   $line"; else no "$b cells: $line"; fi
  fi
done
if has mem0 || has mem0-e1; then
  curl -fs -m 5 "$MEM0_PROXY/v1/models" >/dev/null 2>&1 || no "token proxy $MEM0_PROXY is down (Mem0 extraction goes through it)"
  grep -q "limit: int | None" memserver/mem0_server.py || no "memserver/mem0_server.py is the old one: git pull"
  ports=(); has mem0 && ports+=($(seq "$MEM0_POOL_FIRST" $((MEM0_POOL_FIRST + MEM0_POOL_N - 1)))); has mem0-e1 && ports+=("$MEM0_E1_PORT")
  for p in "${ports[@]}"; do
    ss -ltn | grep -q ":$p " || continue
    if pgrep -u "$(id -u)" -f "bin/uvicorn mem0_server:app --host 127.0.0.1 --port $p\$" >/dev/null; then
      no "port $p: a Mem0 server of an earlier attempt of this script still runs. Stop exactly that one, then start again:  pkill -u \$USER -f 'bin/uvicorn mem0_server:app --host 127.0.0.1 --port $p\$'"
    else no "port $p is in use by something else (a tunnel?): choose other ports with MEM0_POOL_FIRST / MEM0_E1_PORT"; fi
  done
fi
left=$(balance)
if [[ -z "$left" ]]; then no "could not read the OpenRouter balance"
else echo "   OpenRouter balance \$$left (need about \$$NEED)"
     python3 -c "import sys; sys.exit(0 if $left >= $NEED else 1)" || no "balance too low: top up, or lower NEED for fewer cells"; fi
others=$(pgrep -af "harness.py" | grep -v "pgrep" || true)
[[ -z "$others" || "${ALLOW_OTHER:-0}" == 1 ]] || no "another harness runs on this host (ALLOW_OTHER=1 to go on anyway): $(head -c 160 <<< "$others")"
(( fail )) && { echo "== stopped at the checks; nothing was started"; exit 1; }
mkdir -p "$OUT"

# ---------------------------------------------------------------- helpers
backend_args() {  # backend_args <cell>
  local a=(--sm-base-url "$SM_BASE_URL" --sm-api-key "$SM_API_KEY" --memos-base-url "$MEMOS_BASE_URL" --hs-base-url "$HS_BASE_URL")
  [[ -n "$REUSE" ]] && a+=(--reuse-stores "$REUSE")
  case "$1" in
    baseline-*) a+=(--char-budget 60000 --timeout 150);;
    mem0)    a+=(--mem-base-url "http://127.0.0.1:$MEM0_POOL_FIRST" --mem-pool-urls "$POOL_URLS");;
    mem0-e1) a+=(--mem-base-url "http://127.0.0.1:$MEM0_E1_PORT");;
  esac
  echo "${a[@]}"
}
pat() { echo "bin/uvicorn mem0_server:app --host 127.0.0.1 --port $1\$"; }
start_servers() {  # <first port> <count> <CPU threads per server>: fresh stores unless RESUME=1
  local p; mkdir -p "$OLD"
  for p in $(seq "$1" $(( $1 + $2 - 1 ))); do
    if [[ "$RESUME" != 1 && -d memserver/chroma_store_p$p ]]; then
      mv "memserver/chroma_store_p$p" "$OLD/chroma_store_p$p.$(date -u +%d%b_%H%M)"
      cp "logs/mem0-p$p.log" "$OLD/mem0-p$p.$(date -u +%d%b_%H%M).log" 2>/dev/null || true
    fi
  done
  MEM0_LLM_BASE_URL="$MEM0_PROXY/v1" MEM0_LLM_MODEL=deepseek/deepseek-chat MEM0_THREADS="$3" \
    MEM0_BASE_PORT="$1" bash memserver/run_mem0_pool.sh "$2" >/dev/null || return 1
  for p in $(seq "$1" $(( $1 + $2 - 1 ))); do
    echo "   :$p $(curl -fs -m 20 "http://127.0.0.1:$p/count" || echo NOT UP)"
    curl -fs -m 20 "http://127.0.0.1:$p/count" >/dev/null || return 1
  done
}
stop_servers() { local p; for p in $(seq "$1" $(( $1 + $2 - 1 ))); do pkill -u "$(id -u)" -f "$(pat "$p")" || true; done; }   # only the ports this script started
nbad() {  # failed, incomplete or missing rows of cell $1 in directory $2
  python3 - "$2/$1.jsonl" "$SMP" <<'PY'
import json, os, sys
fp, sample = sys.argv[1], sys.argv[2]
rows = [json.loads(l) for l in open(fp) if l.strip()] if os.path.exists(fp) else []
bad = sum(1 for r in rows if not r.get("ok", True) or r.get("ingest_incomplete"))
want = {(s["uid"], q["qa_id"]) for s in (json.loads(l) for l in open(sample) if l.strip()) for q in s["qa"]}
print(bad + len(want - {(r.get("uid"), r.get("qa_id")) for r in rows}))
PY
}
pilot() {  # 1 instance, 2 questions; must pass before the cell's full run spends anything
  local c="$1" po="${OUT}-pilot-$1"
  echo "-- pilot: $c"
  if [[ "$c" == *-e1 ]]; then
    # shellcheck disable=SC2046
    FRAMEWORK=hermes COND="$c" SAMPLE="$SMP" AGENT_MODEL="$AM" OUT="$po" EXTRA_ARGS="$(backend_args "$c")" \
      bash e1_smoke.sh > "$po.txt" 2>&1 || true
    grep -q "ALL PASS" "$po.txt" && { echo "   ok"; return 0; }
    echo "!! pilot failed for $c. Verdict:"; sed -n '/=== VERDICT/,/trace:/p' "$po.txt"; echo "   full output: $po.txt"; return 1
  fi
  local smp; smp=$(mktemp "${TMPDIR:-/tmp}/hermes_bb_pilot.XXXXXX"); head -n 1 "$SMP" > "$smp"; rm -rf "$po"
  # shellcheck disable=SC2046
  python harness.py --framework hermes --conditions "$c" --agent-model "$AM" --sample "$smp" --max-qa 2 --no-judge \
    --workers 1 --qa-workers 1 --out "$po" $(backend_args "$c") > "$po.txt" 2>&1 || true
  rm -f "$smp"
  python3 - "$po/$c.jsonl" "$c" <<'PY' || { echo "   full output: $po.txt"; return 1; }
import json, os, sys
fp, cell = sys.argv[1], sys.argv[2]; rows = [json.loads(l) for l in open(fp) if l.strip()] if os.path.exists(fp) else []
ok = [r for r in rows if r.get("ok") and not str(r.get("prediction") or "").startswith("HTTP ")]
if len(rows) < 2 or len(ok) < len(rows):
    sys.exit(f"!! pilot failed: {len(ok)} of {len(rows)} rows ok, e.g. {str((rows or [{}])[0].get('error') or (rows or [{}])[0].get('prediction'))[:200]!r}")
mem = [r.get("injected_items") for r in ok if r.get("injected_items") is not None]
# A harness-issued memory cell with nothing injected is a store that is empty, wrong or unreachable: the rows
# would look valid and carry no memory. Mem0 is the exception: its threshold leaves some questions without a hit.
if not cell.startswith("baseline-") and cell != "mem0" and not any(mem):
    sys.exit(f"!! pilot failed: no memory was injected in {cell} (injected items per question: {mem}); the store is empty, wrong or unreachable")
print(f"   ok ({len(ok)} answers" + (f"; memory items injected per question: {mem}" if mem else "") + "); first answer: " + repr(str(ok[0].get("prediction"))[:90]))
PY
}
run_cell() {  # run_cell <cell> <workers> <qa-workers>
  local c="$1" w="$2" qw="$3" pass=0 left
  echo; echo "===== Hermes $MODEL / $c  start $(date -u +%d%b_%H:%MZ)"
  while :; do
    # shellcheck disable=SC2046
    python -u harness.py --framework hermes --conditions "$c" --agent-model "$AM" --sample "$SMP" --all-qa --no-judge --resume \
      --workers "$w" --qa-workers "$qw" --out "$OUT" $(backend_args "$c")
    left=$(nbad "$c" "$OUT")
    [[ "$left" -eq 0 ]] && break
    (( pass >= RETRY_PASSES )) && { echo "!! $c: $left failed or missing rows left after $RETRY_PASSES retry passes (re-run the script to try again)"; break; }
    pass=$((pass + 1))
    if [[ "$c" == mem0 ]]; then w=$(( w > 1 ? w / 2 : 1 )); else qw=$(( qw > 1 ? qw / 2 : 1 )); fi
    echo "-- $c: $left failed or missing rows; retry pass $pass of $RETRY_PASSES (--workers $w --qa-workers $qw) in ${RETRY_WAIT}s"; sleep "$RETRY_WAIT"
  done
  echo "===== Hermes $MODEL / $c  end $(date -u +%d%b_%H:%MZ)"
}
guard_summary() {
  python3 - "$OUT/mem0_guard.jsonl" "$1" <<'PY'
import collections, json, sys
try: L = [e for e in (json.loads(l) for l in open(sys.argv[1]) if l.strip()) if e.get("cond") == sys.argv[2]]
except FileNotFoundError: sys.exit("   !! no guard log: the Mem0 guard did not run")
c = collections.Counter((e["stage"], e["result"]) for e in L)
print(f"   guard {sys.argv[2]}: " + ", ".join(f"{s} {r} {n}" for (s, r), n in sorted(c.items())))
PY
}
bank_snapshot() {  # Hindsight banks before and after the agent-issued cell: its writes go on record
  local base="${OUT}-bank-snapshots/hindsight_$(slug "$MODEL")_hermes"; mkdir -p "${OUT}-bank-snapshots"
  # a resumed cell keeps its first before-snapshot, so the drift covers the whole cell
  [[ "$1" == before && -s "${base}_before.json" && -s "$OUT/hindsight-e1.jsonl" ]] && { echo "-- bank snapshot: the cell is resumed, its first before-snapshot is kept"; return 0; }
  python3 hs_bank_snapshot.py "$HS_BASE_URL" > "${base}_$1.json" || { echo "!! bank snapshot $1 failed (run continues)"; return 0; }
  [[ "$1" == after && -s "${base}_before.json" ]] && echo "-- bank drift from $MODEL under Hermes: $(python3 hs_bank_snapshot.py --diff "${base}_before.json" "${base}_after.json")"
  return 0
}
cell_stats() {  # one line per cell: rows, failed, F1, memory injected, tool-call success, searches
  OUT="$OUT" SMP="$SMP" python3 - "$@" <<'PY'
import json, os, sys
want = {(s["uid"], q["qa_id"]) for s in (json.loads(l) for l in open(os.environ["SMP"]) if l.strip()) for q in s["qa"]}
for c in sys.argv[1:]:
    fp = f"{os.environ['OUT']}/{c}.jsonl"
    if not os.path.exists(fp): print(f"  {c:22s} no rows"); continue
    rows = [json.loads(l) for l in open(fp) if l.strip()]; ok = [r for r in rows if r.get("ok")]
    tr = [r.get("trace") or {} for r in ok]
    ts = [t["tool_call_success_rate"] for t in tr if t.get("tool_call_success_rate") is not None]
    ret = [t["retrieval_call_count"] for t in tr if t.get("retrieval_call_count") is not None]
    dead = sum(1 for t in tr if (t.get("tool_call_count") or 0) > 0 and (t.get("tool_call_success_count") or 0) == 0)
    inj = [r.get("injected_items") for r in ok if r.get("injected_items") is not None]
    share = sum(1 for x in inj if x) / len(inj) if inj else None
    f1 = sum(r.get("f1") or 0 for r in rows) / max(1, len(rows)); miss = len(want - {(r.get("uid"), r.get("qa_id")) for r in rows})
    print(f"  {c:22s} rows {len(rows):5d} ok {len(ok):5d} failed {len(rows) - len(ok):4d} F1 {100*f1:5.1f}" + (f"  missing {miss}" if miss else "")
          + (f"  memory on {100*share:5.1f}%" if share is not None else "")
          + ("  !! little memory: check the store" if share is not None and share < 0.25 else "")
          + (f"  tool success {100*sum(ts)/len(ts):5.1f}%" + ("  !! under 90%" if sum(ts) / len(ts) < 0.9 else "") if ts else "")
          + (f"  searches {sum(ret)/len(ret):4.2f} per question, none in {sum(1 for x in ret if x == 0)}" if ret else "")
          + (f"  !! {dead} answers had only failed tool calls (memory unreachable?)" if dead else ""))
PY
}
POOL_URLS=$(printf 'http://127.0.0.1:%s,' $(seq "$MEM0_POOL_FIRST" $((MEM0_POOL_FIRST + MEM0_POOL_N - 1)))); POOL_URLS=${POOL_URLS%,}
cell_done() { [[ -s "$OUT/$1.jsonl" && "$(nbad "$1" "$OUT")" -eq 0 ]]; }
SKIPPED=""
skip() { echo "!! $1 SKIPPED: $2. The chain goes on; re-run the script for this cell once the cause is found."; SKIPPED+=" $1"; }
try_pilot() {  # a failed pilot is tried once more after a minute: one rate-limited call must not cost a cell
  [[ "$PILOT" == 1 ]] || return 0
  local t0; t0=$(date +%s)
  pilot "$1" && sessions_check "$t0" "pilot of $1" && return 0     # the pilot's sessions must carry the reasoning setting asked for
  echo "-- the pilot for $1 failed; once more in ${PILOT_WAIT}s"; sleep "$PILOT_WAIT"; t0=$(date +%s)
  pilot "$1" && sessions_check "$t0" "pilot of $1"
}
hs_gate() {  # before a Hindsight cell: a usable server, waiting up to HS_WAIT seconds for a dropped tunnel
  local t=0 why
  while :; do
    why=$(hs_ok) && { echo "-- Hindsight: $why"; return 0; }
    (( t >= HS_WAIT )) && { echo "!! Hindsight still not usable after ${HS_WAIT}s: $why"; return 1; }
    (( t == 0 )) && echo "-- Hindsight not usable ($why); waiting up to ${HS_WAIT}s"
    sleep 30; t=$((t + 30))
  done
}

hermes_settings() {  # write the two settings into the eval home (empty = cleared); print and check what one-shot mode will pass
  HERMES_HOME="$MC_HERMES_HOME" "$HERMES_PY" - "$HERMES_REASONING" "$HERMES_PROVIDER_ONLY" "$MODEL" <<'PY'
import json, sys
from hermes_cli.config import load_config, save_config
effort, only, model = sys.argv[1:4]
want_only = [x.strip() for x in only.split(",") if x.strip()]
cfg = load_config()
if not isinstance(cfg.get("agent"), dict): cfg["agent"] = {}
cfg["agent"]["reasoning_effort"] = effort                 # "" = Hermes's own default
pr = cfg.get("provider_routing") if isinstance(cfg.get("provider_routing"), dict) else {}
if want_only: pr["only"] = want_only
else: pr.pop("only", None)
cfg["provider_routing"] = pr
save_config(cfg)
cfg = load_config()
from hermes_cli.oneshot import _memorycraft_oneshot_settings as settings
got = settings(cfg, model)
rc = got.get("reasoning_config"); ok = True
if effort: ok = isinstance(rc, dict) and ((rc.get("effort") == effort and rc.get("enabled") is True) or (effort == "none" and rc.get("enabled") is False))
else: ok = rc is None
ok = ok and (got.get("providers_allowed") or []) == want_only and not (set(got) - {"reasoning_config", "providers_allowed"})
print(("   " if ok else "!! ") + "Hermes one-shot will pass: " + (json.dumps(got) if got else "nothing (Hermes's defaults: reasoning effort medium, no provider preference)"))
sys.exit(0 if ok else 1)
PY
}
sessions_check() {  # <epoch> <label>: every Hermes session since then carries the requested reasoning setting
  python3 - "$MC_HERMES_HOME/state.db" "$1" "$HERMES_REASONING" "$2" <<'PY'
import collections, json, sqlite3, sys
db, since, effort, label = sys.argv[1], float(sys.argv[2]), sys.argv[3], sys.argv[4]
try:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    rows = con.execute("select model_config, coalesce(reasoning_tokens, 0) from sessions where started_at >= ?", (since - 2,)).fetchall()
except Exception as e:
    print(f"!! {label}: Hermes's session log {db} cannot be read ({e})"); sys.exit(1)
c = collections.Counter(); rt = 0
for mc, r in rows:
    try: rc = (json.loads(mc or "{}") or {}).get("reasoning_config")
    except Exception: rc = "unreadable"
    c["default" if rc is None else (rc.get("effort") if isinstance(rc, dict) and rc.get("enabled", True) else ("none" if isinstance(rc, dict) else str(rc)))] += 1; rt += r
want = effort or "default"; n = sum(c.values()); bad = n - c.get(want, 0)
print(("   " if n and not bad else "!! ") + f"{label}: {n} Hermes sessions, reasoning setting {dict(c)}, wanted {want}; reasoning tokens per session {rt / max(1, n):.0f}"
      + ("" if n else " (no session recorded)") + ("" if not bad else f"; {bad} sessions do NOT carry the wanted setting"))
sys.exit(0 if n and not bad else 1)
PY
}
if oneshot_patched; then
  hermes_settings || { echo "!! the eval home does not hold the settings asked for: nothing was started"; exit 1; }
else echo "   Hermes one-shot is not patched: every call goes out with Hermes's defaults (reasoning effort medium, no provider preference)"; fi

# ---------------------------------------------------------------- the cells
for c in $CELLS; do
  if cell_done "$c"; then echo "== $c: complete, skipped"; continue; fi
  cell_t0=$(date +%s)
  left=$(balance); echo; echo "== next: $c ($(date -u +%d%b_%H:%MZ)); OpenRouter balance \$${left:-unknown}"
  if [[ -n "$left" ]] && ! python3 -c "import sys; sys.exit(0 if $left >= $MIN_LEFT else 1)"; then
    echo "!! balance under \$$MIN_LEFT: no further cell is started (at 0 every call fails). Rows so far are kept: top up and re-run."
    SKIPPED+=" $c-and-every-cell-after-it(balance)"; break
  fi
  case "$c" in
    baseline-*)
      try_pilot "$c" || { echo "!! the pilot of a baseline failed twice: that is not one memory system, so the chain stops here"; exit 1; }
      run_cell "$c" 8 8;;
    mem0)
      if ! start_servers "$MEM0_POOL_FIRST" "$MEM0_POOL_N" 4; then stop_servers "$MEM0_POOL_FIRST" "$MEM0_POOL_N"; skip "$c" "its Mem0 servers did not start (logs/mem0-p$MEM0_POOL_FIRST.log and the next six)"; continue; fi
      if ! try_pilot "$c"; then stop_servers "$MEM0_POOL_FIRST" "$MEM0_POOL_N"; skip "$c" "its pilot failed twice"; continue; fi
      run_cell "$c" "$MEM0_POOL_N" 2; guard_summary "$c"; stop_servers "$MEM0_POOL_FIRST" "$MEM0_POOL_N";;
    mem0-e1)
      if ! start_servers "$MEM0_E1_PORT" 1 8; then stop_servers "$MEM0_E1_PORT" 1; skip "$c" "its Mem0 server did not start (logs/mem0-p$MEM0_E1_PORT.log)"; continue; fi
      if ! try_pilot "$c"; then stop_servers "$MEM0_E1_PORT" 1; skip "$c" "its pilot failed twice"; continue; fi
      run_cell "$c" 1 8; guard_summary "$c"; stop_servers "$MEM0_E1_PORT" 1;;
    hindsight)
      hs_gate || { skip "$c" "Hindsight is not usable"; continue; }
      try_pilot "$c" || { skip "$c" "its pilot failed twice"; continue; }
      run_cell "$c" 8 8;;
    hindsight-e1)
      # This cell's agent may write to the banks, so the harness-issued cell reads them first. A few rows of
      # that cell still to be re-asked do not hold this one back (as in the OpenClaw runs); an unfinished cell does.
      if has hindsight && [[ "$(nbad hindsight "$OUT")" -gt 60 ]]; then skip "$c" "hindsight (harness-issued) has not run to its end, and this cell's agent may write to the banks"; continue; fi
      hs_gate || { skip "$c" "Hindsight is not usable"; continue; }
      bank_snapshot before
      try_pilot "$c" || { skip "$c" "its pilot failed twice"; continue; }
      run_cell "$c" 8 8; bank_snapshot after;;
    supermemory|memos|supermemory-e1|memos-e1)
      why=$(embed_ok) || { skip "$c" "$why; a question embedded by another version does not find the stores' pieces"; continue; }
      echo "-- $why"
      # The Supermemory agent can store and forget: the harness-issued cell reads the stores first (as for Hindsight).
      if [[ "$c" == supermemory-e1 && "${ALLOW_E1_FIRST:-0}" != 1 ]] && { [[ ! -s "$OUT/supermemory.jsonl" ]] || [[ "$(nbad supermemory "$OUT")" -gt 60 ]]; }; then
        skip "$c" "supermemory (harness-issued) has not run to its end, and this cell's agent may write to the stores"; continue; fi
      try_pilot "$c" || { skip "$c" "its pilot failed twice"; continue; }
      run_cell "$c" 8 8;;
    *)
      try_pilot "$c" || { skip "$c" "its pilot failed twice"; continue; }
      run_cell "$c" 8 8;;
  esac
  cell_stats "$c"
  sessions_check "$cell_t0" "$c" || echo "!! $c: see the line above. These rows were NOT all asked at the setting wanted: report it before using them"
done

echo; echo "== all cells (tool-call success under 90% keeps a cell out of the main results)"
# shellcheck disable=SC2086
cell_stats $CELLS
left=$(balance); echo "== OpenRouter balance \$${left:-unknown}"
if [[ -n "$SKIPPED" ]]; then echo "== ended $(date -u +%d%b_%H:%MZ) with cells SKIPPED:$SKIPPED. Rows in $OUT; re-run the same command for the skipped cells."; exit 1; fi
echo "== all done $(date -u +%d%b_%H:%MZ); rows in $OUT (not judged: run the judge on hostA afterwards)"
