#!/usr/bin/env bash
# Register a Qwen (Alibaba DashScope) provider in OpenClaw via its OpenAI-compatible
# endpoint. Mirrors setup_deepseek.sh. The agent runs with `--local`, which reads
# provider keys from your shell env, so DASHSCOPE_API_KEY must be exported when you
# run the harness.
#
#   export DASHSCOPE_API_KEY=sk-...     # in your shell (or ~/.openclaw/.env)
#   bash setup_qwen.sh
#
# After this, the agent model ref is:  qwen/qwen-max   (or qwen/qwen3-32b)
#   python harness.py --agent-model qwen/qwen3-32b ...
#
# Endpoint note: this uses DashScope's OpenAI-compatible base. Mainland-China
# accounts use aliyuncs.com; international (Singapore) accounts use the -intl host —
# swap the baseUrl below if your key is international:
#   https://dashscope-intl.aliyuncs.com/compatible-mode/v1
#
# ⚠️ VERIFY: model `id`s below are DashScope model names; confirm they match your
# account's available models (some need explicit enablement) before a full run.
set -euo pipefail

if [ -z "${DASHSCOPE_API_KEY:-}" ]; then
  echo "WARNING: DASHSCOPE_API_KEY is not set in this shell." >&2
  echo "         The provider will be stored as \${DASHSCOPE_API_KEY} and resolved at run time." >&2
fi

read -r -d '' PROVIDER_JSON <<'JSON' || true
{
  "baseUrl": "https://dashscope.aliyuncs.com/compatible-mode/v1",
  "apiKey": "${DASHSCOPE_API_KEY}",
  "api": "openai-completions",
  "models": [
    {
      "id": "qwen3-32b",
      "name": "Qwen3 32B",
      "reasoning": false,
      "input": ["text"],
      "contextWindow": 131072,
      "maxTokens": 8192
    },
    {
      "id": "qwen-max",
      "name": "Qwen Max",
      "reasoning": false,
      "input": ["text"],
      "contextWindow": 32768,
      "maxTokens": 8192
    },
    {
      "id": "qwen-plus",
      "name": "Qwen Plus",
      "reasoning": false,
      "input": ["text"],
      "contextWindow": 131072,
      "maxTokens": 8192
    }
  ]
}
JSON

echo "Validating (dry-run)…"
openclaw config set models.providers.qwen "$PROVIDER_JSON" --merge --strict-json --dry-run

echo "Writing config…"
openclaw config set models.providers.qwen "$PROVIDER_JSON" --merge --strict-json

echo
echo "Done. Verify with:  openclaw config get models.providers.qwen"
echo "Smoke test:  openclaw agent --local --json --model qwen/qwen3-32b -m 'say hi' --session-id smoke"
