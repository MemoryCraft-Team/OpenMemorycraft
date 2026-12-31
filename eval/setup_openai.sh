#!/usr/bin/env bash
# Register an OpenAI (ChatGPT) provider in OpenClaw (OpenAI-native API).
# Mirrors setup_deepseek.sh. The agent runs with `--local`, which reads provider
# keys from your shell env, so OPENAI_API_KEY must be exported when you run the
# harness.
#
#   export OPENAI_API_KEY=sk-...        # in your shell (or ~/.openclaw/.env)
#   bash setup_openai.sh
#
# After this, the agent model ref is:  openai/gpt-5.5
#   python harness.py --agent-model openai/gpt-5.5 ...     # as the answering model
#
# ⚠️ VERIFY BEFORE USE: the model `id`s below are examples and
# the exact API strings drift — confirm against `curl https://api.openai.com/v1/models`
# (or the OpenAI docs) and edit the ids if needed. Pricing note:
# GPT-5.5 >272K input tokens triggers the long-context tier ($10/$45 per M) — the
# harness's long_context_tier_triggered flag exists to catch this.
set -euo pipefail

if [ -z "${OPENAI_API_KEY:-}" ]; then
  echo "WARNING: OPENAI_API_KEY is not set in this shell." >&2
  echo "         The provider will be stored as \${OPENAI_API_KEY} and resolved at run time." >&2
fi

read -r -d '' PROVIDER_JSON <<'JSON' || true
{
  "baseUrl": "https://api.openai.com/v1",
  "apiKey": "${OPENAI_API_KEY}",
  "api": "openai-completions",
  "models": [
    {
      "id": "gpt-5.5",
      "name": "GPT-5.5",
      "reasoning": true,
      "input": ["text"],
      "contextWindow": 400000,
      "maxTokens": 16384
    },
    {
      "id": "gpt-5.5-mini",
      "name": "GPT-5.5 mini",
      "reasoning": false,
      "input": ["text"],
      "contextWindow": 400000,
      "maxTokens": 16384
    }
  ]
}
JSON

echo "Validating (dry-run)…"
openclaw config set models.providers.openai "$PROVIDER_JSON" --merge --strict-json --dry-run

echo "Writing config…"
openclaw config set models.providers.openai "$PROVIDER_JSON" --merge --strict-json

echo
echo "Done. Verify with:  openclaw config get models.providers.openai"
echo "Smoke test:  openclaw agent --local --json --model openai/gpt-5.5 -m 'say hi' --session-id smoke"
