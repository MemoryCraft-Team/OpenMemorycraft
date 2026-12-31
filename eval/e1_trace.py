#!/usr/bin/env python3
"""AgentTrace extraction for the E1 (native-tool, agent-directed) regime.

E0 answers a QA in one harness-issued model call; E1 lets the agent drive its own
memory tools inside OpenClaw's loop. To turn E1 logs into the cost/attribution
tables (E4/E4b) we need per-QA structure that the E0 rows never carried:

    n_turns · retrieval_call_count · retrieval_turn_indices ·
    tool_call_success_rate · malformed_tool_call_count ·
    tokens_in_cache_miss · tokens_in_cache_hit · tokens_out ·
    long_context_tier_triggered

OpenClaw persists the loop to ~/.openclaw/agents/<agent>/sessions/<sid>.jsonl and
prints a JSON summary on stdout. The exact key names for token usage and tool
events are NOT pinned in this repo (no local OpenClaw install), so this parser is
deliberately schema-tolerant: it walks every object, recognises usage/tool events
by a UNION of known key spellings (OpenAI, Anthropic, DeepSeek, generic), and
keeps the raw usage blobs so mappings can be re-derived later.

⚠️ Before trusting any cost number, run ONE agentic QA with
`--save-transcripts` on the real box and eyeball a session jsonl (see
`dump_trace_sample` at the bottom). If a token field is spelled differently,
add it to the *_KEYS sets below — no other code changes needed.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path

# Memory tools the five backends register (see mem_sys/*/index.ts + harness prompt).
# A tool_use whose name is in this set counts as an agent-issued retrieval.
MEMORY_TOOL_NAMES = {
    "memory_recall", "memory_store", "memory_forget",           # mem0
    "supermemory_search", "supermemory_store",                  # supermemory (underscore variant)
    "supermemory_forget", "supermemory_profile",
    "supermemory-search", "supermemory-save",                   # supermemory: ACTUAL names (index.ts
    "supermemory-forget", "supermemory-profile",               # registers with hyphens)
    "archival_search", "episode_recall", "graph_query",         # memory-engine (MemGPT) 5.3.0:
    "core_memory_read", "core_memory_append",                   # the 15 tools the lockdown
    "core_memory_replace", "archival_insert", "archival_update",  # offers (harness
    "archival_delete", "archival_stats", "archival_deduplicate",  # PLUGIN_TOOL_DENY drops
    "memory_consolidate", "graph_add", "episode_save",            # its 5 backup/admin
    "memory_reflect",                                             # tools)
    "memos_search",                                             # memos (native-tools.js wrapper)
    "memory_search", "memory_get",                              # OpenClaw built-ins
    "search_memory",                                            # mc-matched-recall (E16)
    # hindsight-openclaw 0.9 (enableKnowledgeTools), from hindsight-agent-sdk TOOL_NAMES
    "agent_knowledge_recall", "agent_knowledge_reflect",
    "agent_knowledge_list_pages", "agent_knowledge_get_page",
    "agent_knowledge_create_page", "agent_knowledge_update_page",
    "agent_knowledge_delete_page", "agent_knowledge_ingest",
    # Hermes providers (hermes-agent plugins/memory + mem_sys/hermes-plugins)
    "mem0_search", "mem0_add", "mem0_update", "mem0_delete",    # mem0 / mc_mem0
    "hindsight_recall", "hindsight_reflect", "hindsight_retain",  # hindsight
    "memory",   # Hermes built-in notes tool: offered with the `memory` toolset, inert in
                # our runs (notes off => no store), so a call is neither data nor off-protocol
}
# only these are *retrieval* (reads); store/forget are writes, counted separately.
RETRIEVAL_TOOL_NAMES = {
    "memory_recall", "supermemory_search", "archival_search",
    "supermemory-search", "supermemory-profile",               # supermemory actual (hyphen) reads
    "episode_recall", "graph_query", "core_memory_read",
    "memory_reflect", "archival_stats",                        # memory-engine reads
    "memos_search",
    "memory_search", "memory_get",
    "search_memory",                                           # mc-matched-recall (E16)
    "agent_knowledge_recall", "agent_knowledge_reflect",       # hindsight reads
    "agent_knowledge_list_pages", "agent_knowledge_get_page",
    "supermemory_profile",                                     # Hermes supermemory read
    "mem0_search",                                             # Hermes mem0
    "hindsight_recall", "hindsight_reflect",                   # Hermes hindsight
}

# ---- token usage key spellings across providers (union) --------------------
_IN_MISS_KEYS  = ("prompt_cache_miss_tokens", "cache_creation_input_tokens",
                  "cache_miss_tokens", "uncached_input_tokens")
_IN_HIT_KEYS   = ("prompt_cache_hit_tokens", "cache_read_input_tokens",
                  "cached_tokens", "cache_hit_tokens")
_IN_TOTAL_KEYS = ("prompt_tokens", "input_tokens", "inputTokens")
_OUT_KEYS      = ("completion_tokens", "output_tokens", "outputTokens")

GPT55_LONG_CONTEXT_THRESHOLD = 272_000   # >272K input => GPT-5.5 long-context tier


@dataclass
class AgentTrace:
    n_turns: int = 0
    retrieval_call_count: int = 0
    retrieval_turn_indices: list = field(default_factory=list)
    write_call_count: int = 0
    tool_call_count: int = 0
    tool_call_success_count: int = 0
    malformed_tool_call_count: int = 0
    tokens_in_cache_miss: int = 0
    tokens_in_cache_hit: int = 0
    tokens_out: int = 0
    max_call_input_tokens: int = 0
    long_context_tier_triggered: bool = False
    usage_found: bool = False           # False => token fields are unverified/zero
    # Size of each retrieval tool result the agent got back, in characters (the realised
    # injected payload; E0 rows record the same quantity as `injected_chars`).
    injected_chars_per_call: list = field(default_factory=list)
    # False => the session jsonl was gone when the trace was parsed, so everything above
    # came from the stdout summary alone: turns, retrievals and tool calls read as 0 and
    # tokens are under-counted. That is how 123 Mem0 E1 rows came to report zero
    # retrievals (another process deleted their session files). Exclude such rows from
    # trace-derived statistics instead of reading them as "the agent never retrieved".
    session_found: bool = False
    # Calls to tools that are NOT the memory system's (shell, file read, web search, other
    # sessions' history, ...), name -> count. The protocol allows none: before the tool
    # lockdown, agents with an empty memory reached for these, grepped other sessions'
    # transcripts and searched the repo for evaluation data. Must be {} after it.
    other_tool_calls: dict = field(default_factory=dict)
    # The tool names OpenClaw actually offered the model (from the run's
    # <session>.trajectory.jsonl). The proof of the lockdown: only session_status and the
    # memory plugin's tools may appear. None = no trajectory file found.
    offered_tools: list = None
    raw_usage: list = field(default_factory=list)

    @property
    def tool_call_success_rate(self):
        return (self.tool_call_success_count / self.tool_call_count
                if self.tool_call_count else None)

    def as_row(self):
        d = asdict(self)
        d.pop("raw_usage", None)         # keep the row lean; raw stays in transcripts
        d["tool_call_success_rate"] = self.tool_call_success_rate
        return d


def _num(d, keys):
    for k in keys:
        v = d.get(k)
        if isinstance(v, (int, float)):
            return int(v)
    return None


def _harvest_usage(obj, tr: AgentTrace):
    """If `obj` looks like a usage record, fold its token counts into `tr`."""
    # OpenClaw session shape: usage = {input, output, cacheRead, cacheWrite,
    # totalTokens, cost{...}}. Verified against real sessions:
    #   totalTokens == input + cacheRead + output
    # so `input` is the NON-cached prompt tokens (cache MISS) and `cacheRead` is the
    # cached prompt tokens (cache HIT); total prompt = input + cacheRead.
    if (isinstance(obj.get("input"), (int, float)) and isinstance(obj.get("output"), (int, float))
            and any(k in obj for k in ("cacheRead", "cacheWrite", "totalTokens"))):
        miss = int(obj["input"])
        hit = int(obj.get("cacheRead") or 0)
        out = int(obj["output"])
        total_in = miss + hit
        tr.usage_found = True
        tr.raw_usage.append(obj)
        tr.tokens_in_cache_hit += hit
        tr.tokens_in_cache_miss += miss
        tr.tokens_out += out
        tr.max_call_input_tokens = max(tr.max_call_input_tokens, total_in)
        if total_in > GPT55_LONG_CONTEXT_THRESHOLD:
            tr.long_context_tier_triggered = True
        return True
    total_in = _num(obj, _IN_TOTAL_KEYS)
    out = _num(obj, _OUT_KEYS)
    # nested details, e.g. OpenAI prompt_tokens_details.cached_tokens
    details = obj.get("prompt_tokens_details") or obj.get("input_tokens_details") or {}
    hit = _num(obj, _IN_HIT_KEYS)
    if hit is None and isinstance(details, dict):
        hit = _num(details, _IN_HIT_KEYS)
    miss = _num(obj, _IN_MISS_KEYS)
    if total_in is None and out is None and hit is None and miss is None:
        return False
    tr.usage_found = True
    tr.raw_usage.append(obj)
    hit = hit or 0
    if miss is None:                      # derive miss = total_in - hit when only total is given
        miss = max(0, (total_in or 0) - hit)
    tr.tokens_in_cache_hit += hit
    tr.tokens_in_cache_miss += miss
    tr.tokens_out += (out or 0)
    call_in = (total_in if total_in is not None else hit + miss)
    tr.max_call_input_tokens = max(tr.max_call_input_tokens, call_in)
    if call_in > GPT55_LONG_CONTEXT_THRESHOLD:
        tr.long_context_tier_triggered = True
    return True


def _tool_name(obj):
    for k in ("name", "tool", "toolName", "tool_name"):
        v = obj.get(k)
        if isinstance(v, str):
            return v
    fn = obj.get("function")
    if isinstance(fn, dict) and isinstance(fn.get("name"), str):
        return fn["name"]
    return None


def _is_tool_call(obj):
    # A tool RESULT (OpenClaw: role=="toolResult") carries toolCallId + toolName too,
    # so it would match the id+name fallback below — exclude it to avoid double-count.
    if _is_tool_result(obj):
        return False
    t = obj.get("type")
    if t in ("tool_use", "tool_call", "toolCall", "function_call", "tool-call"):
        return True
    return bool(obj.get("toolCallId") or obj.get("tool_call_id")) and _tool_name(obj)


def _result_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(c.get("text", "")) for c in content if isinstance(c, dict))
    return ""


def _is_tool_result(obj):
    t = obj.get("type")
    if t in ("tool_result", "toolResult", "tool-result", "function_result"):
        return True
    # OpenClaw delivers a tool result as a message with role == "toolResult"
    return obj.get("role") in ("toolResult", "tool", "tool_result")


# token counts live under these keys; harvest them once, never recurse into them
# (recursing would re-add cached_tokens / the usage object a second time).
_NO_DESCEND = {"usage", "prompt_tokens_details", "input_tokens_details",
               "output_tokens_details", "completion_tokens_details"}


def _walk(obj, tr: AgentTrace, turn_idx):
    """Recursively fold usage + tool events from an arbitrary JSON object."""
    if isinstance(obj, dict):
        u = obj.get("usage") if isinstance(obj.get("usage"), dict) else None
        if u:
            _harvest_usage(u, tr)        # dedicated usage object
        else:
            _harvest_usage(obj, tr)      # or counts inlined on this dict
        if _is_tool_call(obj):
            name = _tool_name(obj) or ""
            tr.tool_call_count += 1
            if name in MEMORY_TOOL_NAMES:
                if name in RETRIEVAL_TOOL_NAMES:
                    tr.retrieval_call_count += 1
                    tr.retrieval_turn_indices.append(turn_idx)
                else:
                    tr.write_call_count += 1
            else:
                tr.other_tool_calls[name or "?"] = tr.other_tool_calls.get(name or "?", 0) + 1
            # malformed = a tool call whose arguments don't parse as JSON
            args = obj.get("input", obj.get("arguments", obj.get("args")))
            if isinstance(args, str):
                try:
                    json.loads(args)
                except Exception:
                    tr.malformed_tool_call_count += 1
        if _is_tool_result(obj):
            err = obj.get("is_error") or obj.get("isError") or obj.get("error")
            if not err:
                tr.tool_call_success_count += 1
            if (obj.get("toolName") or _tool_name(obj)) in RETRIEVAL_TOOL_NAMES:
                tr.injected_chars_per_call.append(len(_result_text(obj.get("content"))))
        for k, v in obj.items():
            if k in _NO_DESCEND:         # already harvested; don't double-count
                continue
            _walk(v, tr, turn_idx)
    elif isinstance(obj, list):
        for v in obj:
            _walk(v, tr, turn_idx)


def _looks_like_turn(evt):
    """An assistant/model turn boundary. Count assistant messages ONLY — not user
    messages. OpenClaw uses type=="message" for both, distinguished by
    message.role, so we must not count bare type=="message"."""
    if not isinstance(evt, dict):
        return False
    if evt.get("role") == "assistant":
        return True
    msg = evt.get("message")
    if isinstance(msg, dict) and msg.get("role") == "assistant":
        return True
    return evt.get("type") in ("assistant", "model_response", "assistant_message")


def offered_tools(session_path):
    """Sorted tool names OpenClaw actually sent the model in this session: the `tools`
    of each `context.compiled` event in the sibling `<session>.trajectory.jsonl`. Only
    that event counts -- the same file also carries a plugin inventory
    (`trace.metadata ... plugins.entries[].toolNames`) listing every tool each installed
    plugin could register, which is not what the model saw. None if the file or the
    event is missing."""
    tp = Path(str(session_path)[:-len(".jsonl")] + ".trajectory.jsonl") \
        if str(session_path).endswith(".jsonl") else None
    if not tp or not tp.exists():
        return None
    names, seen = set(), False
    try:
        for line in tp.read_text(errors="replace").splitlines():
            try:
                o = json.loads(line)
            except Exception:
                continue
            if not isinstance(o, dict) or o.get("type") != "context.compiled":
                continue
            seen = True
            for t in ((o.get("data") or {}).get("tools") or []):
                n = t.get("name") if isinstance(t, dict) else t
                if n:
                    names.add(n)
    except Exception:
        return None
    return sorted(names) if seen else None


def parse_agent_trace(stdout: str, session_path) -> AgentTrace:
    """Build an AgentTrace from an OpenClaw agent call's stdout + session jsonl.
    Never raises: on any parse problem it returns whatever was recovered so a
    single QA can't crash the pool."""
    tr = AgentTrace()
    try:
        events = []
        p = Path(session_path) if session_path else None
        if p and p.exists():
            tr.session_found = True
            for line in p.read_text().splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    events.append(json.loads(line))
                except Exception:
                    continue
        # count model/assistant turns; fold each event under its turn index
        turn_idx = 0
        for evt in events:
            if _looks_like_turn(evt):
                tr.n_turns += 1
                turn_idx = tr.n_turns
            _walk(evt, tr, turn_idx)
        # stdout summary as a fallback / supplement (esp. if no session file)
        if stdout:
            idx = stdout.find("{")
            if idx != -1:
                try:
                    obj = json.loads(stdout[idx:])
                except Exception:
                    try:
                        obj = json.JSONDecoder().raw_decode(stdout[idx:])[0]
                    except Exception:
                        obj = None
                if isinstance(obj, dict) and not tr.usage_found:
                    _walk(obj, tr, tr.n_turns or 1)
        if tr.n_turns == 0 and (tr.tool_call_count or tr.usage_found):
            tr.n_turns = 1               # at least one model call happened
        if p:
            tr.offered_tools = offered_tools(p)
    except Exception:
        pass
    return tr


# ---------------------------------------------------------------------------
# One-shot schema check — run this on the real box before trusting E4/E4b.
#   python e1_trace.py <path-to-session.jsonl>
# It prints the recovered trace AND the distinct top-level keys seen, so you can
# spot any token field this parser doesn't yet recognise.
# ---------------------------------------------------------------------------
def dump_trace_sample(session_path):
    tr = parse_agent_trace("", session_path)
    print("== recovered AgentTrace ==")
    print(json.dumps(tr.as_row(), indent=2, ensure_ascii=False))
    print(f"\nusage_found={tr.usage_found}  (False => token fields unverified)")
    seen_keys, usage_keys = set(), set()
    for line in Path(session_path).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            o = json.loads(line)
        except Exception:
            continue
        if isinstance(o, dict):
            seen_keys.update(o.keys())
            u = o.get("usage")
            if isinstance(u, dict):
                usage_keys.update(u.keys())
    print("\n== distinct top-level event keys ==")
    print(sorted(seen_keys))
    print("\n== distinct usage-object keys (map these into e1_trace *_KEYS) ==")
    print(sorted(usage_keys) or "(no nested 'usage' object found — token counts may be inline)")


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2:
        raise SystemExit("usage: python e1_trace.py <session.jsonl>")
    dump_trace_sample(sys.argv[1])
