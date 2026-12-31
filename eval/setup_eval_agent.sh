#!/usr/bin/env bash
# Create a CLEAN, isolated OpenClaw agent for evaluation.
#
# Why: the default `main` agent loads a large persona system prompt
# (AGENTS.md/SOUL.md/IDENTITY.md…), 9 skills, and—critically—the built-in
# `memory_search`/`memory_get` tools plus the contextpilot context engine. That
# is NOT a "naive" baseline and would contaminate the comparison. An agent with
# an EMPTY workspace gets a minimal system prompt and just answers the question.
#
# Run AFTER setup_deepseek.sh.
#   bash setup_eval_agent.sh
# Then the harness targets it with:  --agent mc-eval
set -euo pipefail

AGENT_ID="mc-eval"
WS="$HOME/.openclaw/${AGENT_ID}-workspace"

mkdir -p "$WS"

if openclaw agents list 2>/dev/null | grep -q "$AGENT_ID"; then
  echo "Agent '$AGENT_ID' already exists — refreshing its workspace."
else
  openclaw agents add "$AGENT_ID" \
    --workspace "$WS" \
    --model "${AGENT_MODEL:-deepseek/deepseek-chat}" \
    --non-interactive --json
fi

# `agents add` seeds a full persona workspace (AGENTS.md/SOUL.md/BOOTSTRAP.md…)
# that adds ~28k system-prompt chars and a "bootstrap-pending" preamble. Neutralize
# it so the agent is a lean, direct question-answerer (the naive baseline we want).
neutralize_ws() {
  cat > "$WS/AGENTS.md" <<'MD'
# Agent
You are a question-answering assistant. Answer the user's question directly and
concisely. Do not greet, role-play, run setup/bootstrap workflows, or use tools
unless the question cannot be answered otherwise.
MD
  for f in SOUL.md IDENTITY.md USER.md HEARTBEAT.md TOOLS.md; do : > "$WS/$f"; done
  rm -f "$WS/BOOTSTRAP.md"
}
neutralize_ws

echo
echo "Clean agent '$AGENT_ID' ready (workspace: $WS, persona neutralized)."
echo "Smoke test (should answer directly, not greet):"
echo "  openclaw agent --local --json --agent $AGENT_ID --model ${AGENT_MODEL:-deepseek/deepseek-chat} -m 'What is 2+2? Answer with just the number.' --session-id smoke2"
echo
echo "NOTE: the contextpilot context-engine and any memory plugins are enabled"
echo "globally in plugins.entries. For a truly memory-free baseline, also disable"
echo "contextpilot during baseline runs:  openclaw plugins disable contextpilot"
