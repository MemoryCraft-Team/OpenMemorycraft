"""MemoryCraft E1 provider: Hermes's native Hindsight provider, with the recall budget the
agent may set, as in OpenClaw.

OpenClaw's E1 Hindsight tool (`agent_knowledge_recall`, @vectorize-io/hindsight-agent-sdk)
takes `max_tokens` from the agent: default 1024, and in the paper's run the agent raised it
in 19% of calls, up to 8,192. Hermes's native `hindsight_recall` takes only a query and
recalls with the configured `recall_max_tokens` (1024 here, set_hermes_hindsight). Equal
agent limits (since 22 Nov): both frameworks' agents may ask for 1 to 4,096 tokens, default
1,024 (OpenClaw side: eval/patch_hindsight_openclaw.py caps the SDK at 4,096). This adds
the same `max_tokens` parameter, with the same description, to `hindsight_recall`.

Everything else is the native provider: config ($HERMES_HOME/hindsight/config.json), bank,
budget, fact types, the retain and reflect tools, and the recall request itself (the native
handler runs with the requested budget swapped in). MC_HERMES_HS_NATIVE=1 keeps Hermes's
own schema and fixed budget.

Linked into the eval HERMES_HOME by eval/setup_hermes_eval.sh; selected with
memory.provider = mc_hindsight (eval/harness.py HERMES_E1_PROVIDER).
"""
import copy
import os
import threading

from plugins.memory.hindsight import HindsightMemoryProvider

MAX_RECALL_TOKENS = 4096                 # OpenClaw: patched agent-sdk parseRecallMaxTokens
MAX_TOKENS_DESCRIPTION = "Token budget for recall results (default 1024, max 4096)."


def _native():
    return os.environ.get("MC_HERMES_HS_NATIVE") == "1"


class McHindsightProvider(HindsightMemoryProvider):
    _mc_lock = threading.Lock()

    def get_tool_schemas(self):
        schemas = super().get_tool_schemas()
        if _native():
            return schemas
        out = []
        for s in schemas:
            if s.get("name") == "hindsight_recall":
                s = copy.deepcopy(s)
                s["parameters"]["properties"]["max_tokens"] = {
                    "type": "number", "description": MAX_TOKENS_DESCRIPTION}
            out.append(s)
        return out

    def _requested_tokens(self, args):
        # same parsing as the SDK's parseRecallMaxTokens: missing, non-numeric or < 1 ->
        # the default; otherwise floor, then the cap
        default = self._recall_max_tokens
        raw = args.get("max_tokens") if isinstance(args, dict) else None
        if raw is None:
            return default
        try:
            n = int(float(raw))
        except (TypeError, ValueError):
            return default
        return default if n < 1 else min(n, MAX_RECALL_TOKENS)

    def handle_tool_call(self, tool_name, args, **kwargs):
        if tool_name != "hindsight_recall" or _native():
            return super().handle_tool_call(tool_name, args, **kwargs)
        n = self._requested_tokens(args)
        args = {k: v for k, v in (args or {}).items() if k != "max_tokens"}
        # the native handler reads self._recall_max_tokens; swap it for this call only.
        # Locked so two parallel recalls with different budgets cannot see each other's.
        with self._mc_lock:
            saved = self._recall_max_tokens
            self._recall_max_tokens = n
            try:
                return super().handle_tool_call(tool_name, args, **kwargs)
            finally:
                self._recall_max_tokens = saved


def register(ctx) -> None:
    ctx.register_memory_provider(McHindsightProvider())
