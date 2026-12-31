#!/usr/bin/env bash
# Register a DeepSeek provider in OpenClaw (OpenAI-compatible API).
# The agent runs with `--local`, which reads provider keys from your shell env,
# so DEEPSEEK_API_KEY must be exported when you run the harness.
#
#   export DEEPSEEK_API_KEY=sk-...      # in your shell (or ~/.openclaw/.env)
#   bash setup_deepseek.sh
#
# After this, the model ref is:  deepseek/deepseek-chat
set -euo pipefail

if [ -z "${DEEPSEEK_API_KEY:-}" ]; then
  echo "WARNING: DEEPSEEK_API_KEY is not set in this shell." >&2
  echo "         The provider will be stored as \${DEEPSEEK_API_KEY} and resolved at run time." >&2
fi

read -r -d '' PROVIDER_JSON <<'JSON' || true
{
  "baseUrl": "https://api.deepseek.com",
  "apiKey": "${DEEPSEEK_API_KEY}",
  "api": "openai-completions",
  "models": [
    {
      "id": "deepseek-v4-pro",
      "name": "DeepSeek V4 Pro",
      "reasoning": false,
      "input": ["text"],
      "contextWindow": 131072,
      "maxTokens": 8192
    },
    {
      "id": "deepseek-v4-flash",
      "name": "DeepSeek V4 Flash",
      "reasoning": false,
      "input": ["text"],
      "contextWindow": 131072,
      "maxTokens": 8192
    },
    {
      "id": "deepseek-chat",
      "name": "DeepSeek Chat (legacy alias — may 404 on newer endpoints)",
      "reasoning": false,
      "input": ["text"],
      "contextWindow": 65536,
      "maxTokens": 8192
    }
  ]
}
JSON

echo "Validating (dry-run)…"
openclaw config set models.providers.deepseek "$PROVIDER_JSON" --merge --strict-json --dry-run

echo "Writing config…"
openclaw config set models.providers.deepseek "$PROVIDER_JSON" --merge --strict-json

echo
echo "Done. Verify with:  openclaw config get models.providers.deepseek"
echo "Smoke test:  openclaw agent --local --json --model deepseek/deepseek-chat -m 'say hi' --session-id smoke"
