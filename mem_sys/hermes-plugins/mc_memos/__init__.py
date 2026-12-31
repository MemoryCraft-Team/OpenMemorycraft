"""MemoryCraft E1 provider: MemOS on Hermes.

MemOS ships no Hermes provider. On OpenClaw, MemOS E1 runs through our `memos_search`
tool (mem_sys/MemOS-Cloud-OpenClaw-Plugin/lib/native-tools.js). This is a line-for-line
port of that tool, so both frameworks query MemOS identically: same name, description and
parameters; same request (POST /product/search {query[:4000], user_id, mem_cube_id, top_k});
same de-duplication, cap (default 5, the OpenClaw config sets no recallLimit) and output
text. No prefetch and no write-back: the OpenClaw side runs with recallEnabled=false, and
its add hook (agent_end -> /add/message) never reached the self-hosted server.

Config: $HERMES_HOME/mc_memos.json {"base_url", "user_id", "mem_cube_id", "top_k"} (the
harness writes it per instance); env MC_MEMOS_BASE_URL / MC_MEMOS_USER_ID /
MC_MEMOS_CUBE / MC_MEMOS_TOP_K as fallback.
"""
from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path

from agent.memory_provider import MemoryProvider

DEFAULT_BASE = "http://127.0.0.1:8001"
DEFAULT_USER = "00000000-0000-4000-8000-000000000001"   # = harness MEMOS_USER_ID

SCHEMA = {
    "name": "memos_search",
    "description": ("Search long-term MemOS memory for facts and context relevant to the "
                    "user's question. Call this before answering when the answer may depend "
                    "on earlier conversations."),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Search query"},
            "top_k": {"type": "number", "description": "Maximum number of results (default 5)",
                      "minimum": 1, "maximum": 20},
        },
        "required": ["query"],
    },
}


def _cfg() -> dict:
    c = {}
    try:
        from hermes_constants import get_hermes_home
        p = Path(get_hermes_home()) / "mc_memos.json"
        if p.exists():
            c = json.loads(p.read_text())
    except Exception:
        c = {}
    top_k = c.get("top_k", os.environ.get("MC_MEMOS_TOP_K"))
    try:
        top_k = int(top_k)
    except (TypeError, ValueError):
        top_k = 5
    return {
        "base_url": str(c.get("base_url") or os.environ.get("MC_MEMOS_BASE_URL")
                        or DEFAULT_BASE).rstrip("/"),
        "user_id": c.get("user_id") or os.environ.get("MC_MEMOS_USER_ID") or DEFAULT_USER,
        "mem_cube_id": c.get("mem_cube_id") or os.environ.get("MC_MEMOS_CUBE"),
        "top_k": top_k,
    }


def _search(cfg: dict, query, top_k) -> list[str]:
    limit = top_k or cfg["top_k"]               # JS: `topK || cfg.topK`
    body = json.dumps({"query": str(query or "")[:4000], "user_id": cfg["user_id"],
                       "mem_cube_id": cfg["mem_cube_id"], "top_k": limit}).encode()
    req = urllib.request.Request(cfg["base_url"] + "/product/search", data=body,
                                 headers={"content-type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=120) as r:
        out = json.load(r)
    data = out["data"] if isinstance(out, dict) and out.get("data") else out
    mems = []
    for grp in (data or {}).get("text_mem") or []:
        for m in (grp or {}).get("memories") or []:
            t = (m or {}).get("memory")
            if isinstance(t, str) and t.strip():
                mems.append(t.strip())
    return list(dict.fromkeys(mems))[:limit]    # JS: [...new Set(mems)].slice(0, limit)


class McMemosProvider(MemoryProvider):
    @property
    def name(self) -> str:
        return "mc_memos"

    def is_available(self) -> bool:
        return True

    def initialize(self, session_id: str, **kwargs) -> None:
        return None

    def system_prompt_block(self) -> str:
        return ""

    def prefetch(self, query, *, session_id=""):
        return ""

    def queue_prefetch(self, query, *, session_id=""):
        return None

    def sync_turn(self, user_content, assistant_content, *, session_id=""):
        return None

    def get_tool_schemas(self):
        return [SCHEMA]

    def handle_tool_call(self, tool_name, args, **kwargs) -> str:
        if tool_name != "memos_search":
            return json.dumps({"error": f"unknown tool {tool_name}"})
        cfg = _cfg()
        if not cfg["mem_cube_id"]:
            return "MemOS memCubeId is not configured; no memory to search."
        try:
            mems = _search(cfg, (args or {}).get("query"), (args or {}).get("top_k"))
        except Exception as e:
            return json.dumps({"error": f"Memory search failed: {e}"})
        return "\n".join(f"- {m}" for m in mems) if mems else "No relevant memories found."


def register(ctx) -> None:
    ctx.register_memory_provider(McMemosProvider())
