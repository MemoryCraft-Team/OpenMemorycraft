#!/usr/bin/env bash
# Register an OpenRouter provider in OpenClaw (OpenAI-compatible gateway).
# OpenRouter model ids are `vendor/model`; the OpenClaw ref is openrouter/<id>.
#
# Register the models you'll experiment with (comma-separated). Models already
# registered are kept, so adding one later does not drop the others.
#
#   export OPENROUTER_API_KEY=sk-or-...
#   OR_MODELS="deepseek/deepseek-chat,anthropic/claude-sonnet-4,openai/gpt-5" bash setup_openrouter.sh
#   # single model also fine:  OR_MODEL=deepseek/deepseek-chat bash setup_openrouter.sh
#
# Pin a provider with @<endpoint tag>, as listed by
#   curl -s https://openrouter.ai/api/v1/models/<vendor>/<model>/endpoints
# e.g.  OR_MODELS="qwen/qwen3-32b@siliconflow/fp8,google/gemma-4-26b-a4b-it@novita/bf16"
# Open-weight models are served by many providers at different quantizations and context
# limits, and OpenRouter routes each request to whichever is up; without a pin, two runs
# of "the same model" can be two different deployments. A pinned model is registered with
# allow_fallbacks=false, so a provider outage fails the call instead of silently moving it.
#
# contextWindow / maxTokens come from that endpoint (unpinned: the smallest context among
# the model's tool-capable endpoints), not a fixed 131072: OpenClaw compacts against
# contextWindow, so a value above the real limit sends prompts the provider rejects.
# Override with OR_CONTEXT_WINDOW=<n> (e.g. when offline).
#
# Model refs then:  openrouter/deepseek/deepseek-chat , openrouter/qwen/qwen3-32b , …
# NOTE: the JUDGE does NOT need registration here — it's called directly against the
# OpenRouter API by the harness. Any OpenRouter model works as judge via OR_JUDGE_MODEL.
set -euo pipefail

OR_MODELS="${OR_MODELS:-${OR_MODEL:-deepseek/deepseek-chat}}"

if [ -z "${OPENROUTER_API_KEY:-}" ]; then
  echo "WARNING: OPENROUTER_API_KEY not set in this shell. Stored as a secret ref, resolved at run time." >&2
fi

EXISTING="$(openclaw config get models.providers.openrouter.models --json 2>/dev/null || echo '[]')"

PROVIDER_JSON="$(OR_MODELS="$OR_MODELS" EXISTING="$EXISTING" python3 - <<'PY'
import json, os, sys, urllib.request

def endpoints(model_id):
    url = f"https://openrouter.ai/api/v1/models/{model_id}/endpoints"
    try:
        with urllib.request.urlopen(url, timeout=20) as r:
            return json.load(r)["data"]["endpoints"]
    except Exception as e:
        print(f"   [warn] could not list endpoints for {model_id}: {e}", file=sys.stderr)
        return None

raw = os.environ["EXISTING"].strip() or "[]"
try:
    existing = json.loads(raw[raw.find("["):] if "[" in raw else raw)
except Exception:
    # dropping the registered models here would unregister the main backbone
    sys.exit(f"!! could not parse the registered models (openclaw config get):\n{raw[:300]}")
existing = existing if isinstance(existing, list) else []

override = os.environ.get("OR_CONTEXT_WINDOW")
new = []
for spec in [m.strip() for m in os.environ["OR_MODELS"].split(",") if m.strip()]:
    mid, _, pin = spec.partition("@")
    eps = endpoints(mid)
    ctx, max_out, note = 131072, 8192, "default"
    if eps is not None:
        if not eps:
            sys.exit(f"!! {mid}: OpenRouter lists no endpoint serving this model")
        if pin:
            # Exact tag first: "openai" must not resolve to "openai/flex", which OpenRouter
            # lists before it (half price, slower, a different serving tier).
            match = ([e for e in eps if e.get("tag") == pin]
                     or [e for e in eps if (e.get("tag") or "").split("/")[0] == pin])
            if not match:
                sys.exit(f"!! {mid}: no endpoint tagged {pin!r}; have "
                         f"{[e.get('tag') for e in eps]}")
            e = match[0]
            if "tools" not in (e.get("supported_parameters") or []):
                sys.exit(f"!! {mid}@{pin} does not support tool calls; E1 needs them")
            pin = e["tag"]
            ctx = e.get("context_length") or ctx
            max_out = e.get("max_completion_tokens") or max_out
            note = f"pinned {pin} ({e.get('quantization')})"
        else:
            tools = [e for e in eps if "tools" in (e.get("supported_parameters") or [])]
            if not tools:
                sys.exit(f"!! {mid}: no endpoint supports tool calls; E1 needs them")
            ctx = min(e.get("context_length") or ctx for e in tools)
            max_out = min(e.get("max_completion_tokens") or max_out for e in tools)
            note = f"unpinned, {len(tools)} tool-capable endpoints"
    if override:
        ctx, note = int(override), note + ", OR_CONTEXT_WINDOW override"
    # reasoning=True when the endpoint takes OpenRouter's reasoning parameter, so OpenClaw's
    # --thinking level reaches the model (registered with reasoning=False, a model answers at
    # its provider default whatever --thinking says). Reasoning models get a larger output
    # cap because thinking tokens count against it (OR_MAX_TOKENS overrides).
    chosen = ([e] if pin and eps else
              [x for x in (eps or []) if "tools" in (x.get("supported_parameters") or [])])
    reasoning = bool(chosen) and all("reasoning" in (x.get("supported_parameters") or [])
                                     for x in chosen)
    cap = int(os.environ.get("OR_MAX_TOKENS") or (32768 if reasoning else 8192))
    m = {"id": mid, "name": f"OR: {mid}", "reasoning": reasoning, "input": ["text"],
         "contextWindow": int(ctx), "maxTokens": int(min(cap, max_out))}
    note += ", reasoning" if reasoning else ""
    if pin:
        m["params"] = {"provider": {"order": [pin], "allow_fallbacks": False}}
    new.append(m)
    print(f"   {mid:40s} contextWindow={m['contextWindow']:<7d} maxTokens={m['maxTokens']:<5d} {note}",
          file=sys.stderr)

ids = {m["id"] for m in new}
kept = [m for m in existing if isinstance(m, dict) and m.get("id") not in ids]
for m in kept:
    print(f"   {m.get('id', '?'):40s} (already registered, kept as is)", file=sys.stderr)
print(json.dumps({"baseUrl": "https://openrouter.ai/api/v1", "apiKey": "${OPENROUTER_API_KEY}",
                  "api": "openai-completions", "models": kept + new}))
PY
)"

echo "Registering openrouter provider:"
openclaw config set models.providers.openrouter "$PROVIDER_JSON" --merge --strict-json --dry-run
openclaw config set models.providers.openrouter "$PROVIDER_JSON" --merge --strict-json

echo
echo "Done. Use any as:  --agent-model openrouter/<vendor>/<model>"
IFS=',' read -ra _MS <<< "$OR_MODELS"
for m in "${_MS[@]}"; do m="$(echo "${m%%@*}" | xargs)"; [ -n "$m" ] && echo "   openrouter/$m"; done
echo "Smoke one:  openclaw agent --local --json --model openrouter/$(echo "${_MS[0]%%@*}" | xargs) -m 'say hi' --session-id smoke"
echo "A pinned provider shows on https://openrouter.ai/activity (Provider column) — check it once."
