#!/usr/bin/env bash
# Measure C_ingest in tokens for one memory system, so N* can be instantiated.
#
# A backend's extraction LLM never passes through the agent framework, so its cost appears
# in no agent trace and only wall-clock is left -- which is host-dependent and cannot be
# priced. token_proxy.py sits between the backend and the provider and meters it.
#
# Instances are chosen to SPAN the input-size range rather than to be a random handful:
# ingest cost is driven by how much text is extracted, so a size-stratified probe lets
# ingest_cost.py fit C_ingest against input size and extrapolate to the full sample with a
# reported goodness of fit -- far more defensible than averaging a few instances.
#
#   SYSTEM=mem0 ./run_ingest_probe.sh
#   SYSTEM=memos N=20 ./run_ingest_probe.sh
#
# Prereqs per system (start the server FIRST, with its LLM base URL pointed at the proxy):
#   mem0      MEM0_LLM_BASE_URL=http://127.0.0.1:8899/v1  bash memserver/run_mem0_pool.sh 1
#   memos     OPENAI_API_BASE=http://127.0.0.1:8899/v1     (restart uvicorn)
#   hindsight HS_LLM_BASE_URL=http://127.0.0.1:8899/v1     (restart daemon)
# supermemory and memgpt make no model call at ingest; C_ingest = 0 by construction, and a
# 2-3 instance run is enough to confirm it.
set -euo pipefail
cd "$(dirname "$0")"

SYSTEM="${SYSTEM:?set SYSTEM=mem0|memos|hindsight|supermemory|memgpt-e0}"
N="${N:-20}"
PROXY_PORT="${PROXY_PORT:-8899}"
PROXY="http://127.0.0.1:${PROXY_PORT}"
LOG="${LOG:-logs/ingest_tokens.jsonl}"
SAMPLE="sample_cost${N}.jsonl"
OUT="results/cost-probe-${SYSTEM}"

# ---- 1. size-stratified subset ---------------------------------------------------
if [[ ! -f "$SAMPLE" ]]; then
  N="$N" SAMPLE="$SAMPLE" python - <<'PY'
import json, os
n, out = int(os.environ["N"]), os.environ["SAMPLE"]
rows = []
for line in open("sample_e1.jsonl"):
    r = json.loads(line)
    size = sum(len(t.get("content") or "") for s in r["sessions"] for t in s["turns"])
    rows.append((size, r["source"], line))
rows.sort()
idx = [round(i * (len(rows) - 1) / (n - 1)) for i in range(n)]
sel = [rows[i] for i in sorted(set(idx))]
open(out, "w").writelines(x[2] for x in sel)
print(f"{out}: {len(sel)} instances, input size {sel[0][0]:,} -> {sel[-1][0]:,} chars "
      f"({sel[-1][0] / max(1, sel[0][0]):.0f}x span)")
PY
fi

# ---- 2. proxy must be up ---------------------------------------------------------
if ! curl -fs "${PROXY}/mc/health" >/dev/null 2>&1; then
  echo "!! token proxy not reachable at ${PROXY}"
  echo "   start it in another window:"
  echo "     python memserver/token_proxy.py --port ${PROXY_PORT} \\"
  echo "       --upstream https://openrouter.ai/api/v1 --log ${LOG}"
  exit 1
fi

# ---- 3. ingest-only run ----------------------------------------------------------
# --workers 1: concurrent instances would interleave under one proxy tag and destroy the
# per-instance attribution. --max-qa 1: the questions only exist to drive the loop.
export MC_TOKEN_PROXY="$PROXY"
EXTRA=()
case "$SYSTEM" in
  mem0)        EXTRA=(--mem-base-url "${MEM0_BASE_URL:-http://127.0.0.1:8420}") ;;
  memos)       EXTRA=(--memos-base-url "${MEMOS_BASE_URL:-http://127.0.0.1:8001}") ;;
  hindsight)   EXTRA=(--hs-base-url "${HS_BASE_URL:-http://127.0.0.1:8765}") ;;
  supermemory) EXTRA=(--sm-base-url "${SM_BASE_URL:-http://127.0.0.1:8787}"
                      --sm-api-key "${SM_API_KEY:-local-dev-token}") ;;
esac

echo "== ingest probe: $SYSTEM ($N instances, single-threaded) =="
# The single QA per instance exists only to drive the harness loop -- the probe measures
# ingestion -- but it still needs a resolvable model id, or every instance ends in an
# AGENT-FAIL that buries the ingest lines. OpenClaw wants the provider-prefixed form.
python harness.py --conditions "$SYSTEM" --sample "$SAMPLE" \
  --agent-model "${OPENCLAW_MODEL:-openrouter/deepseek/deepseek-v4-flash}" \
  --max-qa 1 --no-judge --workers 1 --qa-workers 1 --out "$OUT" "${EXTRA[@]}"

echo
echo "== C_ingest =="
python ingest_cost.py --proxy-log "$LOG" --gather "${GATHER:-$HOME/mc-gather/results}" \
  --per-instance
