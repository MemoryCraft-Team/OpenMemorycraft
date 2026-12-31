#!/usr/bin/env bash
# Build the clean Hermes home that every Hermes eval run uses (harness: MC_HERMES_HOME,
# default ~/.hermes-mc). Hermes's code and venv stay in ~/.hermes/hermes-agent; only the
# per-user state moves.
#
#   bash setup_hermes_eval.sh
#
# Why: ~/.hermes is contaminated for evaluation. memories/MEMORY.md and USER.md hold notes
# that eval agents wrote during earlier questions ('User asked about "step 40" - I don't
# have this information.', "Tim's Universal Studios excitement", ...); with
# memory_enabled=true Hermes injects them into every prompt, which it did in all 3,060
# sessions of the paper's Hermes runs. state.db is the session log that session_search
# reads. Keep ~/.hermes untouched: it is the record of what the earlier runs saw.
#
# The new home gets: the user's config.yaml with built-in notes OFF and no memory
# provider (the harness sets one per condition and reads the result back with
# hermes_probe.py), a link to the user's .env (provider key), Hermes's stock SOUL.md,
# empty notes, and links to our providers in mem_sys/hermes-plugins. Re-running it is
# safe: it refreshes config and links and keeps the eval session log.
set -euo pipefail

SRC="${HERMES_SRC_HOME:-$HOME/.hermes}"
DST="${MC_HERMES_HOME:-$HOME/.hermes-mc}"
HPY="${HERMES_PY:-$HOME/.hermes/hermes-agent/venv/bin/python}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"

[ -x "$HPY" ] || { echo "!! Hermes python not found at $HPY (set HERMES_PY)"; exit 1; }
[ -f "$SRC/config.yaml" ] || { echo "!! no $SRC/config.yaml to start from"; exit 1; }
mkdir -p "$DST/plugins" "$DST/memories"

echo "1) config.yaml (built-in notes off, no provider)…"
"$HPY" - "$SRC/config.yaml" "$DST/config.yaml" <<'PY'
import sys, yaml
c = yaml.safe_load(open(sys.argv[1])) or {}
c.setdefault("memory", {}).update(
    {"memory_enabled": False, "user_profile_enabled": False, "provider": ""})
yaml.safe_dump(c, open(sys.argv[2], "w"), sort_keys=False)
PY

echo "2) provider key: the eval's OpenRouter key from eval/.env…"
# NOT a link to ~/.hermes/.env: Hermes loads $HERMES_HOME/.env with override=True, so its
# key beats the shell's, and on hostB that key is revoked (every answer was "HTTP 401: User
# not found.", 21 Nov). The eval key is also the one OpenClaw cells are metered on.
EVAL_ENV="$REPO/eval/.env"
KEY=$(grep -m1 '^OPENROUTER_API_KEY=' "$EVAL_ENV" 2>/dev/null | cut -d= -f2- | tr -d "\"' ")
[ -n "$KEY" ] || { echo "!! no OPENROUTER_API_KEY in $EVAL_ENV"; exit 1; }
rm -f "$DST/.env"
( umask 077; printf 'OPENROUTER_API_KEY=%s\n' "$KEY" > "$DST/.env" )
FP=$(printf '%s' "$KEY" | sha256sum 2>/dev/null | cut -c1-8)
CODE=$(curl -s -m 15 -o /dev/null -w '%{http_code}' https://openrouter.ai/api/v1/key -H "Authorization: Bearer $KEY" || true)
echo "   key fingerprint $FP, OpenRouter says HTTP $CODE"
[ "$CODE" = "200" ] || { echo "!! OpenRouter does not accept this key: fix eval/.env first"; exit 1; }
unset KEY
[ -f "$SRC/SOUL.md" ] && cp "$SRC/SOUL.md" "$DST/SOUL.md"

echo "3) empty built-in notes…"
for f in MEMORY.md USER.md; do
  if [ -s "$DST/memories/$f" ]; then
    mv "$DST/memories/$f" "$DST/memories/$f.$(date +%Y%m%d%H%M%S).bak"
    echo "   moved a non-empty $f aside (an eval run wrote notes: report it)"
  fi
  : > "$DST/memories/$f"
done

echo "4) our memory providers…"
for p in "$REPO"/mem_sys/hermes-plugins/*/; do
  [ -d "$p" ] || continue
  ln -sfn "${p%/}" "$DST/plugins/$(basename "$p")"
  echo "   $(basename "$p")"
done

echo "5) prerequisites for the five E1 providers…"
"$HPY" -c "import importlib.metadata as m; m.version('hindsight-client')" 2>/dev/null \
  && echo "   hindsight-client: ok" \
  || echo "   !! hindsight-client missing from Hermes's venv (Hindsight E1 needs it): $HOME/.hermes/hermes-agent/venv/bin/pip install 'hindsight-client>=0.6.1'"
NODE=$(command -v node || ls "$HOME/.local/node/bin/node" 2>/dev/null || true)
[ -n "$NODE" ] && echo "   node: $NODE" || echo "   !! node not found (MemGPT E1 bridge needs it; set MC_NODE)"
ls -d "$HOME"/.openclaw/npm/projects/icex-labs-openclaw-memory-engine-*/node_modules/@icex-labs/openclaw-memory-engine >/dev/null 2>&1 \
  && echo "   memory-engine: ok" || echo "   !! memory-engine not installed: bash setup_memgpt_plugin.sh"

echo "6) read-back: what single-turn Hermes is offered (must be no tools, notes off)…"
HERMES_HOME="$DST" "$HPY" "$REPO/eval/hermes_probe.py" -t context_engine --configure ""
echo "Done. The harness uses $DST automatically for --framework hermes."
