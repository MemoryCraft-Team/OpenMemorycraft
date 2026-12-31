"""MemoryCraft E1 provider: Hermes's native Mem0 provider, agent-driven only.

The bundled provider (hermes-agent plugins/memory/mem0, v1.3.0) recalls for the current
question before every turn (on_turn_start -> _start_prefetch, prefetch() injects the hits)
and sends every question/answer pair back to Mem0 for extraction (sync_turn), and it has
no setting to stop either. That is the Hermes form of the leak found in the paper's
OpenClaw Mem0 E1 cell (plugin autoRecall on): retrieval the agent never asked for. In E1
the agent must issue every retrieval itself and the harness owns ingestion, so those
hooks are no-ops here; the same settings as the OpenClaw side (autoRecall=false,
autoCapture=false). Tools (mem0_search / mem0_add / mem0_update / mem0_delete), their
schemas, the system-prompt label and the self-hosted HTTP backend are the native ones.

Linked into the eval HERMES_HOME by eval/setup_hermes_eval.sh; selected with
memory.provider = mc_mem0 (eval/harness.py HERMES_E1_PROVIDER).

The search tool is described to the agent as OpenClaw's E1 Mem0 tool is
(mem_sys/openclaw-memory-mem0, `memory_recall`: "Maximum number of results (default 5)",
1 to 20): Hermes's native `mem0_search` advertises "default: 10, max: 50", and in the 22 Nov
pilot the agent passed top_k=10 on every call. Here the schema says default 5, max 20, an
omitted top_k means 5 and a larger one is cut to 20, so both frameworks' agents have the
same room (equal agent limits, since 22 Nov). The server applies the count as mem0's
top_k (it used to be dropped, so every search returned up to 20) and the 0.4 threshold.
MC_HERMES_MEM0_NATIVE=1 keeps Hermes's own schema and default.
"""
import copy
import os

from plugins.memory.mem0 import Mem0MemoryProvider

MATCHED_TOP_K = 5                        # OpenClaw memory-mem0 recallLimit / tool default
MAX_TOP_K = 20                           # every agent tool's maximum (mem0 server clamps too)


def _native():
    return os.environ.get("MC_HERMES_MEM0_NATIVE") == "1"


class McMem0Provider(Mem0MemoryProvider):
    def get_tool_schemas(self):
        schemas = super().get_tool_schemas()
        if _native():
            return schemas
        schemas = copy.deepcopy(schemas)
        for s in schemas:
            if s.get("name") == "mem0_search":
                s["parameters"]["properties"]["top_k"]["description"] = (
                    f"Max results (default: {MATCHED_TOP_K}, max: {MAX_TOP_K}).")
        return schemas

    def handle_tool_call(self, tool_name, args, **kwargs):
        if tool_name == "mem0_search" and not _native() and isinstance(args, dict):
            try:
                k = int(args.get("top_k")) if args.get("top_k") not in (None, "") else MATCHED_TOP_K
            except (TypeError, ValueError):
                k = MATCHED_TOP_K
            args = dict(args, top_k=max(1, min(k, MAX_TOP_K)))
        return super().handle_tool_call(tool_name, args, **kwargs)

    def on_turn_start(self, turn_number, message, **kwargs):
        return None                      # native: starts a background recall for `message`

    def prefetch(self, query, *, session_id=""):
        return ""                        # native: injects that recall before the turn

    def queue_prefetch(self, query, *, session_id=""):
        return None

    def sync_turn(self, user_content, assistant_content, *, session_id=""):
        return None                      # native: writes the Q/A back to Mem0 (infer=True)

    def on_session_end(self, messages):
        return None

    def on_pre_compress(self, messages):
        return ""

    def on_memory_write(self, *args, **kwargs):
        return None


def register(ctx) -> None:
    ctx.register_memory_provider(McMem0Provider())
