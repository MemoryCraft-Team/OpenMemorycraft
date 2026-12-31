#!/usr/bin/env python3
"""Evaluate OpenClaw (+ optional memory system) over the unified benchmarks.

Pipeline per (condition x instance):
  1. (memory conditions) reset + ingest the instance's sessions so the memory
     plugin captures them; (baseline) no ingest.
  2. For each QA, send the question to `openclaw agent --local --json` with the
     chosen model. Baselines get history in-prompt (full-context) or nothing
     (no-history); memory conditions rely on the plugin's recall hook.
  3. Score the answer: LLM-as-judge (correctness) + exact-match / token-F1.

Conditions (registry below):
  baseline-fullcontext   no plugin; entire history stuffed in the prompt
  baseline-nohistory     no plugin; question only (floor)
  mem0 / supermemory / memos
                         enable that OpenClaw plugin; ingest then recall.
                         REQUIRES the plugin installed + its key/server.

Usage:
  export DEEPSEEK_API_KEY=...   ANTHROPIC_API_KEY=...
  python harness.py --conditions baseline-fullcontext,baseline-nohistory \
                    --max-qa 3 --out results

Add --dry-run to print prompts and skip all API calls.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import secrets
import shutil
import string
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import frameworks
from e1_trace import parse_agent_trace

HERE = Path(__file__).resolve().parent
SAMPLE = HERE / "sample.jsonl"

# ---------------------------------------------------------------------------
# Conditions
# ---------------------------------------------------------------------------
CONDITIONS = {
    "baseline-fullcontext": {"plugin": None, "mode": "fullcontext", "ingest": False},
    "baseline-nohistory":   {"plugin": None, "mode": "nohistory",   "ingest": False},
    # oracle-evidence: no plugin; the QA's gold evidence turns are injected in the same
    # MEMORIES block the direct-recall systems use, so the only difference from them is
    # what was retrieved. Upper bound on evidence use: separates "retrieval missed it"
    # from "retrieved but not used". QA without resolvable evidence are skipped (see
    # oracle_evidence).
    "oracle-evidence":      {"plugin": None, "mode": "oracle",      "ingest": False},
    # memory systems — need the plugin installed + key/server (see README)
    # ingest "direct" = POST sessions straight to the local Mem0 server (fast);
    # ingest "agent"  = replay sessions as agent turns so a cloud plugin's
    #                   auto-capture stores them (slow: ~49s per session).
    # isolate="user": instance-parallel mem0. Each instance gets its own mem0
    # SERVER (from a pool, --mem-pool-urls) with an isolated Chroma store, and the
    # harness does recall DIRECTLY (search top-k, filter by score, inject) with a
    # plain plugin-free agent — replicating the memory-mem0 plugin's auto-recall
    # but without the global plugin config, so instances run in parallel.
    "mem0":        {"plugin": "memory-mem0", "mode": "memory", "ingest": "direct",
                    "reset": "http", "isolate": "user"},
    "supermemory": {"plugin": "openclaw-supermemory",        "mode": "memory", "ingest": "agent"},
    # isolate="cube": instance-parallel memos. ONE MemOS server (--memos-base-url,
    # default :8001); each instance gets a fresh mem_cube_id (auto-isolated, like
    # hindsight's bank). The harness talks DIRECTLY to MemOS /product/add and
    # /product/search (no shim, no plugin) + injects recalled memories, plain
    # agent. Neo4j+Qdrant handle concurrent per-cube writes, so no slot queue —
    # instances run in parallel (up to --workers), QA within an instance too
    # (--qa-workers). The shim/plugin path (memos_shim.py) is the old sequential way.
    "memos":       {"plugin": "memos-cloud-openclaw-plugin", "mode": "memory",
                    "ingest": "memos", "reset": "cube", "isolate": "cube"},
    # hindsight: local hindsight-embed daemon; auto-retain captures replayed
    # sessions (agent ingest). Isolation = pin a fresh bankId per instance
    # (dynamicBankId must be false in plugin config).
    # isolate="bank": instance-parallel hindsight. A POOL of daemons
    # (--hs-pool-urls); each instance gets a fresh bankId (auto-isolated), harness
    # does direct ingest + direct recall (/memories/recall) + inject, plain agent.
    "hindsight":   {"plugin": "hindsight-openclaw", "mode": "memory", "ingest": "hs",
                    "reset": "bank", "isolate": "bank"},
    # memgpt = openclaw-memory-engine: local MemGPT-style memory, files under the
    # agent workspace's memory/. Recall is AGENT-TOOL-driven (no auto-inject), so
    # the QA prompt instructs the agent to search memory ("agentic"). Keyword-only
    # (no OpenAI embeddings key) — noted as a handicap vs the embedding systems.
    # isolate="workspace": memory lives in the agent's workspace files (no shared
    # server/recall-config), so instances can run in PARALLEL — each on its own
    # worker agent + workspace. This removes the sequential-instance bottleneck
    # that hurts 1-QA benchmarks (membench/longmemeval).
    "memgpt":      {"plugin": "memory-engine", "mode": "memory", "ingest": "me",
                    "reset": "me-files", "agentic": True, "isolate": "workspace"},
    # supermemory: local self-hosted server (Postgres+pgvector, Ollama embeddings).
    # Direct ingest to /v3/documents; auto-recall injects at QA time; reset deletes
    # all docs (recall is global, not tag-scoped).
    # isolate="tag": instance-parallel supermemory. Per-instance containerTag; the
    # harness ingests + recalls DIRECTLY (/v3/search filtered by tag, top-k inject)
    # with a plain plugin-free agent. One Docker server, tag-isolated, instances
    # parallel (no slot queue needed — Postgres handles concurrent tagged writes).
    "supermemory": {"plugin": "memory-supermemory", "mode": "memory", "ingest": "sm",
                    "reset": "sm", "isolate": "tag"},
    # -----------------------------------------------------------------------
    # E0 clean control (direct-recall for ALL five systems)
    # -----------------------------------------------------------------------
    # memgpt-e0: the E0 regime requires MemGPT to use HARNESS-issued direct recall
    # (keyword search over the workspace archival + inject), NOT its agentic tools —
    # otherwise E0's MemGPT column isn't a clean single-turn zero point.
    # Same workspace isolation as `memgpt`, but plugin-free + injected.
    "memgpt-e0":   {"plugin": None, "mode": "memory", "ingest": "me",
                    "reset": "me-files", "direct_recall": True, "isolate": "workspace"},
    # -----------------------------------------------------------------------
    # E1 — native-tool, agent-directed loop (regime="e1")
    # -----------------------------------------------------------------------
    # The REAL plugin is enabled and its auto-recall/auto-capture hooks DISABLED
    # (set_native_tool_mode), so the agent must call the memory tool itself inside
    # OpenClaw's loop — the framework runs the loop, not the harness. Ingest is the
    # same fast direct path as E0; only the QUERY path differs. Instances run
    # sequentially (the plugin's memory namespace/config is global), QA concurrent
    # within. Full AgentTrace captured (n_turns, retrieval_call_count, tokens…).
    # PREREQ: the plugin must be configured to point at the SAME backend the harness
    # ingests into (setup_<sys>_plugin.sh) — see E1_README.md.
    "mem0-e1":        {"plugin": "memory-mem0", "mode": "memory", "ingest": "direct",
                       "reset": "http", "regime": "e1", "native_tools": True, "agentic": True},
    "hindsight-e1":   {"plugin": "hindsight-openclaw", "mode": "memory", "ingest": "hs",
                       "reset": "bank", "regime": "e1", "native_tools": True, "agentic": True},
    "supermemory-e1": {"plugin": "memory-supermemory", "mode": "memory", "ingest": "sm",
                       "reset": "sm", "regime": "e1", "native_tools": True, "agentic": True},
    "memgpt-e1":      {"plugin": "memory-engine", "mode": "memory", "ingest": "me",
                       "reset": "me-files", "regime": "e1", "native_tools": True,
                       "agentic": True, "isolate": "workspace"},
    # memos-e1: MemOS is hook-only upstream, so we added a `memos_search` registerTool
    # wrapper (mem_sys/MemOS-Cloud-OpenClaw-Plugin/lib/native-tools.js, opt-in via
    # config nativeTools=true). Sequential instances: per instance the harness sets
    # the plugin's memCubeId/baseUrl/userId (set_memos_cube) and ingests to that cube,
    # then the agent's memos_search tool recalls from it.
    "memos-e1":       {"plugin": "memos-cloud-openclaw-plugin", "mode": "memory",
                       "ingest": "memos", "reset": "memos-cube", "regime": "e1",
                       "native_tools": True, "agentic": True},
    # probe-e1: NO backend — a tiny plugin (mem_sys/mc-e1-probe) registers one
    # plain-registerTool memory_recall tool returning a canned string. Confirms the
    # E1 agent-loop actually exposes + calls a memory tool (the plain-registerTool
    # pattern mem0/supermemory/memos use), decoupled from any server. Expect
    # retrieval_call>0 + tool_success 100%.
    # NOT native_tools: mc-e1-probe is a general (non-memory-kind) plugin, so its
    # memory_recall surfaces as a normal agent tool — no memory-slot wiring needed
    # (and setting a non-memory plugin as the slot would fail config validation).
    "probe-e1":       {"plugin": "mc-e1-probe", "mode": "memory", "ingest": "me",
                       "reset": "me-files", "regime": "e1",
                       "agentic": True, "isolate": "workspace"},
    # -----------------------------------------------------------------------
    # E16 — matched tool (the same search tool and prompt for every system), regime="e1"
    # -----------------------------------------------------------------------
    # Multi-turn, but every system answers through the SAME tool: mc-matched-recall's
    # `search_memory` (one neutral description, one `query` parameter, no size knob), and
    # the tool's result is the single-turn MEMORIES block. The harness serves the tool
    # (MatchedRecall below) with that system's single-turn recall call for the current
    # instance (same k, score cut, Hindsight token limit), so <sys>-e1m differs from <sys>
    # (single-turn) only in who writes the query and how often, and from <sys>-e1 only in
    # the plugin's prompt surface and result format. No native memory plugin is enabled.
    # Instances run one at a time (the tool serves one instance), QA concurrent within.
    # Stores: --reuse-stores for Supermemory / MemOS / Hindsight (the stores the main grid
    # read); Mem0 and MemGPT re-ingest, as in every other run. OpenClaw only.
    "mem0-e1m":        {"plugin": "mc-matched-recall", "mode": "memory", "ingest": "direct",
                        "regime": "e1", "agentic": True, "matched_tool": True},
    "supermemory-e1m": {"plugin": "mc-matched-recall", "mode": "memory", "ingest": "sm",
                        "regime": "e1", "agentic": True, "matched_tool": True},
    "memos-e1m":       {"plugin": "mc-matched-recall", "mode": "memory", "ingest": "memos",
                        "regime": "e1", "agentic": True, "matched_tool": True},
    "hindsight-e1m":   {"plugin": "mc-matched-recall", "mode": "memory", "ingest": "hs",
                        "regime": "e1", "agentic": True, "matched_tool": True},
    "memgpt-e1m":      {"plugin": "mc-matched-recall", "mode": "memory", "ingest": "me",
                        "regime": "e1", "agentic": True, "matched_tool": True},
}

# ---------------------------------------------------------------------------
# Rendering the "memory" (sessions) into plain text
# ---------------------------------------------------------------------------
def render_memory(rec, char_budget):
    out = []
    for s in rec["sessions"]:
        ts = f" ({s['timestamp']})" if s.get("timestamp") else ""
        out.append(f"### {s['session_id']}{ts}")
        for t in s["turns"]:
            who = t.get("speaker") or t.get("role") or "?"
            out.append(f"{who}: {t['content']}")
    text = "\n".join(out)
    truncated = len(text) > char_budget
    if truncated:
        text = text[:char_budget] + TRUNC_MARK
    return text, truncated


TRUNC_MARK = "\n…[TRUNCATED]"
ARGV_BYTE_CAP = 131_000      # Linux MAX_ARG_STRLEN is 131,072 bytes per argv string


ANSWER_RULE = (
    "Answer the question as concisely as possible using only the information "
    "available to you. If the information is not available, reply exactly: "
    "\"I don't know\"."
)


def oracle_evidence(rec, qa):
    """The QA's gold evidence turns, rendered as memory lines; [] when the benchmark has
    no evidence annotation (MemoryAgentBench, AMA-Bench) or none of it resolves.

    Evidence granularity is the turn everywhere:
      locomo       evidence = turn ids ("D1:9")
      longmemeval  turns flagged has_answer; falls back to the evidence sessions
                   (evidence = session ids) when no turn is flagged
      membench     evidence = "[turn_index, session_index]" -> turns "<i>_u"/"<i>_a"
    """
    ev = qa.get("evidence") or []
    sessions = rec.get("sessions") or []
    picked = []          # (session, turn)
    if rec["source"] == "locomo":
        want = {p for e in ev for p in re.split(r"[;,\s]+", str(e)) if p}
        picked = [(s, t) for s in sessions for t in s["turns"] if t.get("turn_id") in want]
    elif rec["source"] == "longmemeval":
        want = set(map(str, ev))
        ev_sess = [s for s in sessions if s.get("session_id") in want]
        picked = [(s, t) for s in ev_sess for t in s["turns"]
                  if (t.get("metadata") or {}).get("has_answer")]
        if not picked:
            picked = [(s, t) for s in ev_sess for t in s["turns"]]
    elif rec["source"] == "membench":
        for e in ev:
            try:
                ti, si = json.loads(e) if isinstance(e, str) else e
                s = sessions[int(si)]
            except Exception:
                continue
            tids = {f"{ti}_u", f"{ti}_a"}
            picked += [(s, t) for t in s["turns"] if t.get("turn_id") in tids]
    out, seen = [], set()
    for s, t in picked:
        who = t.get("speaker") or t.get("role") or "?"
        ts = s.get("timestamp") or (t.get("metadata") or {}).get("time")
        line = f"[{ts}] {who}: {t['content']}" if ts else f"{who}: {t['content']}"
        if line not in seen:              # membench repeats some turns verbatim
            seen.add(line)
            out.append(line)
    return out


def build_qa_message(rec, qa, mode, char_budget, agentic=False):
    q = qa["question"]
    truncated = False
    if mode == "oracle":
        return build_mem_inject_message(qa, oracle_evidence(rec, qa)), False
    if mode == "fullcontext":
        mem, truncated = render_memory(rec, char_budget)

        def wrap(m):
            return (f"You answer questions based ONLY on the conversation/history below.\n\n"
                    f"=== HISTORY ===\n{m}\n=== END HISTORY ===\n\n"
                    f"{ANSWER_RULE}\n\nQuestion: {q}")
        msg = wrap(mem)
        # The prompt travels as one argv string, and Linux caps one at 128 KB of BYTES.
        # char_budget counts characters, so a 120k-char history with multi-byte text (some
        # AMA-Bench trajectories) failed with "Argument list too long" before the agent
        # ran. Trim the history further at the same end until the bytes fit; only prompts
        # that would otherwise fail are affected, and the row is marked truncated.
        if len(msg.encode("utf-8")) > ARGV_BYTE_CAP:
            core = mem[:-len(TRUNC_MARK)] if mem.endswith(TRUNC_MARK) else mem
            lo, hi = 0, len(core)              # longest prefix whose prompt still fits
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if len(wrap(core[:mid] + TRUNC_MARK).encode("utf-8")) <= ARGV_BYTE_CAP:
                    lo = mid
                else:
                    hi = mid - 1
            msg = wrap(core[:lo] + TRUNC_MARK)
            truncated = True
    elif agentic:  # E1 / tool-based memory: let the agent drive its OWN memory tools
        # Plugin-agnostic on purpose — the agent sees its actually-registered memory
        # tools (memory_recall / supermemory_search / archival_search / …) in its
        # tool list; naming a specific backend's tools here would mislead the others.
        msg = ("You have long-term memory tools available. Before answering, use "
               "them to search your memory for information relevant to the question "
               "(retrieve more than once if needed), then answer.\n\n"
               f"{ANSWER_RULE}\n\nQuestion: {q}")
    else:  # nohistory or auto-recall memory (plugin injects context)
        msg = f"{ANSWER_RULE}\n\nQuestion: {q}"
    return msg, truncated


# ---------------------------------------------------------------------------
# OpenClaw agent call
# ---------------------------------------------------------------------------
def run_agent(framework, message, model, session_id, timeout, agent=None):
    """Framework-agnostic 'answer this prompt' call (the E0 seam). OpenClaw is
    native here; hermes/jiuwen route through eval/frameworks.py adapters. All
    return the same {ok, reply, latency, raw, stdout} dict."""
    if framework == "openclaw":
        return run_openclaw(message, model, session_id, timeout, agent=agent)
    if framework == "hermes":
        return frameworks.run_hermes(message, model, session_id, timeout, agent=agent)
    if framework == "jiuwen":
        return frameworks.run_jiuwen(message, model, session_id, timeout, agent=agent)
    raise SystemExit(f"unknown framework: {framework} (have openclaw, hermes, jiuwen)")


def _clear_session(agent, sid):
    """Remove any prior session files for (agent, sid) so each QA starts a fresh
    OpenClaw conversation (sid.jsonl + sid.trajectory*.jsonl/json). No-op if none."""
    if not agent:
        return
    sdir = Path.home() / ".openclaw" / "agents" / agent / "sessions"
    try:
        for p in sdir.glob(f"{sid}.*"):
            try:
                p.unlink()
            except Exception:
                pass
    except Exception:
        pass


# OpenClaw thinking level for every agent call, set from --thinking in main(). None leaves
# it to OpenClaw, which picks per model: every DeepSeek V4 Flash cell of the paper ran at
# "high", while OpenClaw 2026.5.28 left gpt-5.6-luna at "off". Any other
# backbone must pass --thinking high so all backbones answer at the same level.
OPENCLAW_THINKING = None

# Gemma 4 needs its own thinking switch, the "<|think|>" control token, on top of the API's
# reasoning setting. Diagnosed 2 Dec 2026 (OpenRouter, google-vertex/global): OpenClaw sends
# reasoning={"effort": "high"} on every call (captured request), but once a request carries a
# system prompt (OpenClaw always sends one) Gemma treats the setting as permission, not an
# instruction. It thought on long single-prompt E0 questions (79% of Hindsight sessions, 12%
# of no-history) and on none of the E1 tool-loop turns (replays of the guard conversation: 0
# reasoning tokens on turns 1-3). With "<|think|>" at the start of the user message it thinks
# on every turn (121-850 reasoning tokens); the token without the reasoning setting does
# nothing, and no system prompt at all also restores thinking. So every QA message of a
# gemma-4 model at any thinking level but "off" starts with the token, in E0 and E1 alike.
# Set in main(); rows record think_token. --no-think-token turns it off (pre-fix cells).
GEMMA4_THINK_TOKEN = "<|think|>"
THINK_PREFIX = ""

# OpenClaw's answer when a model ends its turn without visible text (thinking only, or a tool
# call where no tool is offered) twice in a row. Rows keep it as the answer,
# and OpenClaw 2026.7.1-2 (hostB, hostC) returns it as the reply. OpenClaw
# 2026.5.28 (hostA) reaches the same payload, but its model-fallback classifier then turns a
# payload matching /Agent couldn't generate a response/ into "<model> ended with an incomplete
# terminal response" (code incomplete_result) and, with no fallback model, exits non-zero
# (7.1-2 marks the same case preserveResultOnExhaustion and returns it). The harness used to
# record that as a failed row, so run_backbone_eq.sh's --resume passes re-asked the question
# until the model answered: Qwen's Mem0 single-turn cell on hostA had 61 re-asked rows, 59 of
# them empty turns (3 Dec). It is now recorded as the same answer 7.1-2 gives,
# with empty_turn_from_error on the row.
OPENCLAW_EMPTY_REPLY = "⚠️ Agent couldn't generate a response. Please try again."
OPENCLAW_528_EMPTY_TURN_ERROR = "ended with an incomplete terminal response"

# OpenClaw's reply when its own --timeout stops the model call: it exits 0 and returns
# "LLM request failed.\nRequest timed out before a response was generated. Please try again, or
# increase `agents.defaults.timeoutSeconds` ..." (or "Request was aborted ..." / "LLM request
# timed out. ...") as the answer text. Until 5 Dec rows kept that as an ok answer scored wrong,
# and the retry passes never asked it again: 293 rows in the 35 finished E11/DeepSeek cells,
# almost all Qwen and Gemma on AMA-Bench / MemoryAgentBench prompts, each at the limit.
# Decided 5 Dec: a timeout is a failed call, like the harness's
# own subprocess timeout, so the row is ok=false (timeout_reply on the row) and --resume asks
# the question again; --resume also drops rows written before this rule (see main()).
OPENCLAW_TIMEOUT_REPLY_RE = re.compile(
    r"^\s*(LLM request failed\.\s+Request timed out|Request timed out before a response"
    r"|Request was aborted|LLM request timed out\.)")


def is_openclaw_timeout_reply(text):
    return isinstance(text, str) and bool(OPENCLAW_TIMEOUT_REPLY_RE.match(text))


def run_openclaw(message, model, session_id, timeout, agent=None):
    # argv strings can't contain NULs (some MemoryAgentBench docs have stray
    # \x00) — strip them so the call runs instead of raising "embedded null byte".
    if "\x00" in message:
        message = message.replace("\x00", "")
    # FRESH conversation per QA: OpenClaw APPENDS to an existing --session-id, and
    # our sids are deterministic (mc-<cond>-i<i>-q<j>), so a re-run / --resume retry
    # would leak the prior exchange into the agent's context and contaminate the
    # trace (turns/tokens double-counted). Each eval QA is independent — memory comes
    # from the backend, not the chat history — so wipe any prior session first.
    _clear_session(agent, session_id)
    cmd = ["openclaw", "agent", "--local", "--json", "--model", model,
           "--session-id", session_id, "-m", message, "--timeout", str(timeout)]
    if agent:
        cmd += ["--agent", agent]
    if OPENCLAW_THINKING:
        cmd += ["--thinking", OPENCLAW_THINKING]
    t0 = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout + 60)
    except subprocess.TimeoutExpired:
        # the giant full-context prompts can wedge openclaw's compaction loop;
        # fail this call gracefully so it never aborts the whole pool.
        return {"ok": False, "error": f"timeout after {timeout + 60}s",
                "latency": time.time() - t0, "raw": None, "stdout": ""}
    except Exception as e:  # spawn errors, decode errors, etc.
        return {"ok": False, "error": f"subprocess error: {e}",
                "latency": time.time() - t0, "raw": None, "stdout": ""}
    dt = time.time() - t0
    if p.returncode != 0:
        if OPENCLAW_528_EMPTY_TURN_ERROR in p.stderr:   # OpenClaw 5.28's empty turn, see above
            return {"ok": True, "reply": OPENCLAW_EMPTY_REPLY, "latency": dt, "raw": None,
                    "stdout": p.stdout, "empty_turn_from_error": True}
        return {"ok": False, "error": p.stderr.strip()[-500:] or "nonzero exit",
                "latency": dt, "raw": p.stdout[-500:], "stdout": p.stdout}
    reply = extract_reply(p.stdout)
    if is_openclaw_timeout_reply(reply):   # OpenClaw's own --timeout fired
        return {"ok": False, "reply": reply, "latency": dt, "raw": None, "stdout": p.stdout,
                "timeout_reply": True,
                "error": f"OpenClaw timeout reply after {dt:.0f}s (--timeout {timeout}): "
                         + " ".join(reply.split())[:120]}
    return {"ok": reply is not None, "reply": reply, "latency": dt,
            "raw": None if reply is not None else p.stdout[-800:], "stdout": p.stdout}


def _load_json_blob(stdout):
    """`openclaw agent --json` prints one (pretty) JSON object, sometimes after
    a log line. Find the first '{' and decode from there (tolerates trailing)."""
    idx = stdout.find("{")
    if idx == -1:
        return None
    blob = stdout[idx:]
    try:
        return json.loads(blob)
    except Exception:
        try:
            return json.JSONDecoder().raw_decode(blob)[0]
        except Exception:
            return None


def extract_reply(stdout):
    """Pull the assistant's visible text out of the agent JSON.

    Observed shape:
      {"payloads": [{"text": "..."}], "meta": {"finalAssistantVisibleText": "..."}}
    """
    obj = _load_json_blob(stdout)
    if not isinstance(obj, dict):
        return None
    payloads = obj.get("payloads")
    if isinstance(payloads, list):
        parts = [p["text"] for p in payloads
                 if isinstance(p, dict) and isinstance(p.get("text"), str) and p["text"].strip()]
        if parts:
            return "\n".join(parts).strip()
    meta = obj.get("meta") or {}
    for k in ("finalAssistantVisibleText", "finalAssistantRawText"):
        v = meta.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    for key in ("reply", "text", "message", "content", "output", "result", "response"):
        v = obj.get(key)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return None


# ---------------------------------------------------------------------------
# Ingestion (memory conditions) — replay sessions as agent turns
# ---------------------------------------------------------------------------
def ingest(rec, model, session_id, timeout, agent=None):
    """Feed each session to the agent so the memory plugin's capture hook stores
    it. Generic across lifecycle-hook plugins. Returns count of ingest turns."""
    n = 0
    for s in rec["sessions"]:
        lines = [f"{(t.get('speaker') or t.get('role') or '?')}: {t['content']}"
                 for t in s["turns"]]
        body = "\n".join(lines)
        msg = ("Please remember the following conversation segment for later "
               f"questions. Acknowledge briefly.\n\n{body}")
        run_openclaw(msg, model, session_id, timeout, agent=agent)
        n += 1
    return n


MEM0_SPLIT_CHARS = 30000                    # set from --mem0-split-chars in main()


def ingest_direct(rec, base_url, user_id, timeout=600):
    """POST each session straight to the Mem0 server (fast path). Mem0 extracts
    facts via its configured LLM; the OpenClaw plugin later recalls them.

    One add() per session, except that a session longer than MEM0_SPLIT_CHARS is
    split into pieces of that size (since 22 Nov). Until then every
    session went to Mem0's extraction LLM in one call: MemoryAgentBench documents
    (one turn of up to 5.66M chars) overflowed deepseek-chat's 163,840-token context
    on every try, and 240k-char AMA trajectories came back with ~0 facts. mem0ai
    2.0.4 swallowed the failures (no facts, no error); 2.0.14 raises them. 30k is just
    above the longest conversational session in the sample (MemBench 28.6k chars), so
    LoCoMo, LongMemEval and MemBench sessions still go in whole; only AMA and
    MemoryAgentBench are split. Every other direct-ingest path splits too (Hindsight
    12k, MemOS 8k, Supermemory 6k chars). A session counts as ingested only if every
    piece landed.

    The server answers 500 when its extraction LLM fails (429 storms on deepseek-chat,
    or a DeepInfra fallback with a 32k context), so 429/5xx are retried with backoff
    (as ingest_hindsight does). Timeouts are not retried: the add may still complete
    server-side, and Mem0 has no document id to make a retry idempotent."""
    n = 0
    url = f"{base_url.rstrip('/')}/memories"
    split = MEM0_SPLIT_CHARS
    for s in rec["sessions"]:
        lines = [f"{(t.get('speaker') or t.get('role') or '?')}: {t['content']}"
                 for t in s["turns"]]
        # Strip NUL (0x00): ama_bench trajectories embed them and Postgres/pgvector
        # 500s on NUL in UTF8 columns, silently dropping the whole session's ingest
        # (matches ingest_supermemory / run_openclaw, which already strip).
        content = "\n".join(lines).replace("\x00", "")
        if split and len(content) > split:
            pieces = [content[i:i + split] for i in range(0, len(content), split)]
        else:
            pieces = [content]
        try:
            for ci, c in enumerate(pieces):
                body = json.dumps({"content": c, "user_id": user_id}).encode()
                for wait in (30, 60, 120, 240, 480, 900, 900, 900, None):
                    req = urllib.request.Request(url, data=body, method="POST",
                                                 headers={"content-type": "application/json"})
                    try:
                        with urllib.request.urlopen(req, timeout=timeout) as r:
                            json.load(r)
                        break
                    except urllib.error.HTTPError as e:
                        if wait is None or not (e.code == 429 or e.code >= 500):
                            raise
                        print(f"  [retry] mem0 add {s.get('session_id', '?')} piece {ci + 1}/"
                              f"{len(pieces)}: HTTP {e.code}; retrying in {wait}s")
                        time.sleep(wait)
            n += 1
        except Exception as e:
            print(f"  [warn] direct ingest failed for a session: {e}")
    return n


class RecallFailed(Exception):
    """A single-turn (direct) recall call failed: HTTP error, timeout, unreadable reply.

    The search functions below used to print a warning and return [] on any error, so the
    question was answered with no memory and the row looked like a valid answer. That hid
    hostC's Hindsight database being down for a week: Gemma's Hindsight single-turn cell of
    3 Dec had 1,072 failed recalls and not one row flagged. Called with
    strict=True (the E0 answer paths), they raise this instead; process_qa turns it into a
    failed row (ok=false), which run_backbone_eq.sh's retry passes ask again and count.
    Probes and readiness polls keep the old non-raising behaviour (strict=False)."""


def mem0_search(base_url, query, user_id, limit, threshold, timeout=60, strict=False):
    """Direct recall against the mem0 server: GET /memories/search, then keep the
    top matches with score >= threshold (mirrors the memory-mem0 plugin's
    auto-recall). Returns a list of memory strings. strict: raise RecallFailed on an
    error instead of returning []."""
    import urllib.parse
    # threshold goes to the server too, which applies it in mem0 itself (same value the E1
    # tools get as the server default); the client-side filter below is then a no-op guard.
    params = urllib.parse.urlencode({"query": query[:4000], "user_id": user_id, "limit": limit,
                                     "threshold": threshold})
    url = f"{base_url.rstrip('/')}/memories/search?{params}"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            data = json.load(r)
    except Exception as e:
        print(f"  [warn] mem0 search failed ({e})")
        if strict:
            raise RecallFailed(f"mem0 search failed: {e}") from e
        return []
    out = []
    for m in data.get("memories", []):
        sc = m.get("score")
        if sc is None or sc >= threshold:
            txt = m.get("memory")
            if txt:
                out.append(txt)
    return out


def build_mem_inject_message(qa, memories):
    """Build a QA prompt with recalled memories injected (direct-recall path)."""
    q = qa["question"]
    if memories:
        mem = "\n".join(f"- {m}" for m in memories)
        return (f"You answer the question using the relevant memories retrieved below.\n\n"
                f"=== MEMORIES ===\n{mem}\n=== END MEMORIES ===\n\n{ANSWER_RULE}\n\nQuestion: {q}")
    return f"{ANSWER_RULE}\n\nQuestion: {q}"


MEMORY_PLUGINS = ["memory-mem0", "openclaw-supermemory", "memos-cloud-openclaw-plugin",
                  "hindsight-openclaw", "memory-engine", "memory-supermemory",
                  "mc-e1-probe", "mc-matched-recall"]


def _hs_post(base, path, body, timeout=180):
    data = json.dumps(body).encode()
    req = urllib.request.Request(base.rstrip("/") + path, data=data,
                                 headers={"content-type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r) if r.length != 0 else {}


def hs_daemon_up(base):
    try:
        with urllib.request.urlopen(base.rstrip("/") + "/health", timeout=5) as r:
            return 200 <= r.status < 300
    except Exception:
        return False


def ingest_hindsight(rec, bank, base, timeout=1800):
    """Fast path: POST each session to the Hindsight daemon's retain endpoint
    (POST /memories), into the per-instance bank (auto-created on first retain).
    Long documents (e.g. MemoryAgentBench ~1MB) are split so each synchronous
    DeepSeek extraction is bounded; failures are logged and skipped so one slow
    instance can't abort the whole run."""
    n = 0
    for s in rec["sessions"]:
        lines = [f"{(t.get('speaker') or t.get('role') or '?')}: {t['content']}" for t in s["turns"]]
        # strip NUL (0x00): ama_bench trajectories embed them and the backend 500s
        content = "\n".join(lines).replace("\x00", "")
        # chunk very long sessions (~12k chars) to bound each extraction call. The request
        # timeout must outlast the daemon's own LLM timeout (HS_LLM_TIMEOUT, 600 s in
        # run_hindsight_pool.sh), or a slow but healthy retain is abandoned client-side.
        chunks = [content[i:i + 12000] for i in range(0, len(content), 12000)] or [""]
        try:
            for ci, c in enumerate(chunks):
                item = {"content": c, "document_id": f"{bank}-{s['session_id']}-{ci}"}
                # The daemon answers 500 when its extraction LLM is rate-limited upstream
                # (OpenRouter 429 "temporarily rate-limited upstream") after its own retries.
                # Back off and retry rather than lose the session; the same document_id makes
                # a retry replace, not duplicate. Be patient (~1 h per chunk): giving up drops
                # the whole session, and a MemoryAgentBench document is ONE session whose other
                # chunks are already paid for -- on 2026-11-19 a 7.5-min budget threw away
                # ~$20 of finished extraction across 6 documents during a 429 storm.
                for attempt, wait in enumerate((30, 60, 120, 240, 480, 900, 900, 900, None)):
                    try:
                        _hs_post(base, f"/v1/default/banks/{bank}/memories",
                                 {"items": [item], "async": False}, timeout=timeout)
                        break
                    except urllib.error.HTTPError as e:
                        if wait is None or not (e.code == 429 or e.code >= 500):
                            raise
                        print(f"  [retry] hindsight retain {s['session_id']} chunk {ci}: "
                              f"HTTP {e.code}; retrying in {wait}s")
                        time.sleep(wait)
            n += 1
        except Exception as e:
            print(f"  [warn] hindsight ingest failed for session {s['session_id']}: {e}")
    return n


HS_RECALL_MAX_TOKENS = 1024                 # set from --hs-recall-max-tokens in main()
HS_RECALL_TYPES = ["world", "experience"]


def hindsight_recall(base, bank, query, budget="mid", timeout=120, strict=False):
    """Direct recall against the Hindsight daemon: POST /memories/recall for this
    bank, return the recalled fact texts (mirrors the plugin's auto-recall).
    Equal retrieval settings (since 22 Nov): the same fact types and token limit the
    multi-turn tool uses by default (OpenClaw `agent_knowledge_recall`: world+experience,
    max_tokens 1024, budget mid). Before, only budget was sent, so the API default of
    4,096 tokens applied: ~4.1k tokens per call vs ~100-250 for the k=5 systems."""
    try:
        data = _hs_post(base, f"/v1/default/banks/{bank}/memories/recall",
                        {"query": query[:4000], "budget": budget,
                         "max_tokens": HS_RECALL_MAX_TOKENS, "types": HS_RECALL_TYPES},
                        timeout=timeout)
    except Exception as e:
        print(f"  [warn] hindsight recall failed ({e})")
        if strict:   # see RecallFailed
            raise RecallFailed(f"hindsight recall failed: {e}") from e
        return []
    out = []
    for r in (data.get("results") or []):
        t = r.get("text")
        if t:
            ctx = r.get("context")
            out.append(f"{t} ({ctx})" if ctx else t)
    return out


def hindsight_wait_ready(base, bank, timeout=900, probe="summary of the conversation"):
    """Hindsight consolidates ingested observations ASYNCHRONOUSLY (a background
    LLM worker turns raw memories into the recallable graph). Recall returns HTTP
    500 for a bank until its consolidation completes, so QA issued right after
    ingest races the worker and every recall 500s. Poll a probe recall until it
    answers (any non-500), or until `timeout`. The wait IS part of hindsight's
    ingest cost, so callers fold it into ingest_seconds."""
    deadline = time.time() + timeout
    delay = 2.0
    while time.time() < deadline:
        try:
            _hs_post(base, f"/v1/default/banks/{bank}/memories/recall",
                     {"query": probe, "budget": "mid"}, timeout=60)
            return True                      # 200 -> consolidation done, recall serving
        except Exception as e:
            if getattr(e, "code", None) not in (None, 500):
                return True                  # answering (just not 500) -> don't block
        time.sleep(delay)
        delay = min(delay * 1.5, 15)
    print(f"  [warn] hindsight bank {bank} not consolidated after {timeout}s; proceeding anyway")
    return False


def ingest_memengine(rec, ws):
    """Direct ingest for openclaw-memory-engine: append archival records to
    <ws>/memory/archival.jsonl (per-turn, chunked). Fast, no agent turns, and
    avoids auto-capture's 500-char truncation. Keyword-searchable via `content`."""
    import os
    md = os.path.join(ws, "memory")
    os.makedirs(md, exist_ok=True)
    path = os.path.join(md, "archival.jsonl")
    n = 0
    with open(path, "a") as f:
        for s in rec["sessions"]:
            for t in s["turns"]:
                who = t.get("speaker") or t.get("role") or "?"
                text = f"{who}: {t['content']}".strip()
                for c in (text[i:i + 600] for i in range(0, len(text), 600)):
                    if len(c.strip()) < 3:
                        continue
                    line = {"id": f"arch-mc-{n}", "ts": "2024-01-01T00:00:00.000Z",
                            "last_accessed": None, "access_count": 0, "importance": 1,
                            "content": c, "tags": ["mc-ingest"]}
                    f.write(json.dumps(line, ensure_ascii=False) + "\n")
                    n += 1
    return len(rec["sessions"])


ME_VERSION = "5.3.0"                         # memory-engine version every MemGPT cell runs
ME_SEARCH_JS = Path(__file__).resolve().parent / "memserver" / "me_search.mjs"


def _memengine_index():
    """memory-engine's index.js: env MC_MEMGPT_INDEX, else the 5.3.0 install under
    ~/.openclaw/npm/projects (same lookup as mem_sys/hermes-plugins/mc_memgpt)."""
    import glob
    if os.environ.get("MC_MEMGPT_INDEX"):
        return os.environ["MC_MEMGPT_INDEX"]
    for d in sorted(glob.glob(os.path.expanduser(
            "~/.openclaw/npm/projects/icex-labs-openclaw-memory-engine-*/node_modules/"
            "@icex-labs/openclaw-memory-engine"))):
        try:
            if json.loads(Path(d, "package.json").read_text()).get("version") == ME_VERSION:
                return str(Path(d, "index.js"))
        except Exception:
            continue
    return None


def _node_bin():
    for c in (os.environ.get("MC_NODE"), shutil.which("node"),
              os.path.expanduser("~/.local/node/bin/node")):
        if c and os.path.exists(c):
            return c
    return None


def memengine_search(ws, query, limit=5):
    """Direct (E0) recall for MemGPT: memory-engine's OWN search (hybridSearch, what its
    archival_search tool runs: keyword + phrase bonus + recency/access/importance, top_k
    default 5, max 20) over <ws>/memory/archival.jsonl, issued once by the harness and
    injected, so the single-turn column retrieves with the multi-turn agent's code. Until
    22 Nov this was a word-overlap stand-in written here.

    hybridSearch writes access stats back to the archive and the access bonus feeds later
    rankings, so each question searches a throwaway copy: questions of one instance run
    concurrently and must not reorder each other's results. No OPENAI_API_KEY in the
    child's env: memory-engine then searches by keyword only, as in every E1 run.
    Raises on failure: an empty injection marked ok would look like a weak memory."""
    import tempfile
    src = Path(ws) / "memory"
    if not (src / "archival.jsonl").exists():
        return []
    index, node = _memengine_index(), _node_bin()
    if not (index and node):
        raise RuntimeError(f"memgpt E0 search needs node ({node!r}) and memory-engine "
                           f"{ME_VERSION} ({index!r}); set MC_NODE / MC_MEMGPT_INDEX")
    env = {k: v for k, v in os.environ.items() if k != "OPENAI_API_KEY"}
    err = None
    for _attempt in range(2):
        with tempfile.TemporaryDirectory(prefix="mc-me-e0-") as tmp:
            dst = Path(tmp) / "memory"
            dst.mkdir()
            for fn in ("archival.jsonl", "archival.embeddings.json"):
                if (src / fn).exists():
                    shutil.copy(src / fn, dst / fn)
            p = subprocess.run([node, str(ME_SEARCH_JS), index, tmp],
                               input=json.dumps({"query": query, "top_k": limit}),
                               capture_output=True, text=True, timeout=120, env=env)
            if p.returncode == 0:
                try:
                    out = json.loads(p.stdout.strip().splitlines()[-1])
                    return [h["content"] for h in out["hits"] if h.get("content")]
                except Exception as e:
                    err = f"bad output {p.stdout[-300:]!r} ({e})"
            else:
                err = f"exit {p.returncode}: {p.stderr[-300:]!r}"
    raise RuntimeError(f"memgpt E0 search failed: {err}")


def me_reset(ws):
    """Clear memory-engine store for the workspace (per-instance isolation)."""
    import os
    md = os.path.join(ws, "memory")
    for fn in ("archival.jsonl", "archival.embeddings.json", "graph.jsonl",
               "episodes.jsonl", "core.json"):
        try:
            os.remove(os.path.join(md, fn))
        except FileNotFoundError:
            pass
        except Exception as e:
            print(f"  [warn] me_reset {fn}: {e}")


def _sm_req(base, path, body, key, method="POST", timeout=180):
    data = json.dumps(body).encode()
    req = urllib.request.Request(base.rstrip("/") + path, data=data, method=method,
                                 headers={"content-type": "application/json",
                                          "authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r) if r.length != 0 else {}


SM_TAG = "mc"  # all eval docs share one container tag; reset deletes the tag


def supermemory_reset(base, key, tag=SM_TAG):
    """Delete this tag's docs via /v4/memories (the /v3/documents/bulk route is
    shadowed by /:id)."""
    try:
        _sm_req(base, "/v4/memories", {"containerTag": tag}, key, method="DELETE", timeout=60)
    except Exception as e:
        print(f"  [warn] supermemory reset failed ({e}); instances may leak memory")


def ingest_supermemory(rec, base, key, tag=SM_TAG):
    """Direct ingest: POST each session (chunked) as a document under `tag`; the
    server embeds via Ollama. Returns (n_sessions, n_failed)."""
    n = nfail = 0
    for s in rec["sessions"]:
        lines = [f"{(t.get('speaker') or t.get('role') or '?')}: {t['content']}" for t in s["turns"]]
        # Postgres rejects NUL (0x00) in UTF8 text columns -> INSERT 500s and the
        # whole session's ingest fails (ama_bench trajectories embed NUL bytes).
        content = "\n".join(lines).replace("\x00", "")
        chunks = [content[i:i + 6000] for i in range(0, len(content), 6000)] or [content]
        try:
            for c in chunks:
                if c.strip():
                    _sm_req(base, "/v3/documents", {"content": c, "containerTag": tag}, key)
            n += 1
        except Exception as e:
            nfail += 1
            print(f"  [warn] supermemory ingest failed for session {s['session_id']}: {e}")
    return len(rec["sessions"]), nfail


def supermemory_search(base, key, query, tag, limit=5, threshold=0.3, timeout=60, strict=False):
    """Direct recall: POST /v3/search filtered by containerTag; keep top matches.
    Returns a list of memory strings (mirrors plugin auto-recall, but bounded).
    strict: raise RecallFailed on an error (see there); the readiness poll keeps []."""
    try:
        data = _sm_req(base, "/v3/search",
                       {"q": query[:4000], "containerTag": tag, "limit": limit, "threshold": threshold},
                       key, timeout=timeout)
    except Exception as e:
        print(f"  [warn] supermemory search failed ({e})")
        if strict:
            raise RecallFailed(f"supermemory search failed: {e}") from e
        return []
    return [r["content"] for r in (data.get("results") or []) if r.get("content")]


def supermemory_wait_ready(base, key, tag=SM_TAG, timeout=90, probe="the"):
    """supermemory indexes ingested docs ASYNCHRONOUSLY — a search issued right
    after ingest returns 'No relevant memories found'. In E1 the agent's QA fires
    immediately after ingest and races the indexer (every recall empty -> f1~0).
    Poll a probe search until it returns anything (or timeout), so the memory is
    searchable before QA. Analogue of hindsight_wait_ready."""
    deadline = time.time() + timeout
    delay = 1.0
    while time.time() < deadline:
        if supermemory_search(base, key, probe, tag, limit=1, threshold=0.0):
            return True
        time.sleep(delay)
        delay = min(delay * 1.5, 8)
    print(f"  [warn] supermemory tag {tag} not searchable after {timeout}s; proceeding")
    return False


# --- memos (self-hosted MemOS server) direct ingest/recall -----------------
# A fixed user_id; per-instance isolation is by mem_cube_id (auto-created on add).
MEMOS_USER_ID = "00000000-0000-4000-8000-000000000001"


def _memos_post(base, path, body, timeout=300):
    data = json.dumps(body).encode()
    req = urllib.request.Request(base.rstrip("/") + path, data=data,
                                 headers={"content-type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r) if r.length != 0 else {}


def ingest_memos(rec, base, cube, user_id=MEMOS_USER_ID, timeout=300):
    """Direct ingest: POST each session to MemOS /product/add under `cube`. MemOS
    extracts memories synchronously via its mem-reader LLM (DeepSeek). Long
    sessions are chunked so each extraction call is bounded. The cube auto-creates
    on first add; a fresh per-instance cube isolates instances (no reset needed)."""
    n = 0
    for s in rec["sessions"]:
        lines = [f"{(t.get('speaker') or t.get('role') or '?')}: {t['content']}" for t in s["turns"]]
        # strip NUL (0x00): ama_bench trajectories embed them and the backend 500s
        content = "\n".join(lines).replace("\x00", "")
        chunks = [content[i:i + 8000] for i in range(0, len(content), 8000)] or [""]
        try:
            for c in chunks:
                if c.strip():
                    # mode=fast does NOT extract. Verified directly: a single
                    # message posted this way comes back stored verbatim with a
                    # timestamp prefix and an unresolved relative date ("last
                    # Tuesday"), in 0.1 s -- the signature of embed-and-store, not of
                    # a mem-reader LLM. So MemOS makes no model call on the write path
                    # under this configuration and C_ingest = 0 by construction, like
                    # Supermemory. (An earlier comment here claimed the opposite.)
                    # async_mode=sync still matters: it keeps the write synchronous so
                    # recall is ready before the first question.
                    _memos_post(base, "/product/add",
                                {"user_id": user_id, "mem_cube_id": cube,
                                 "async_mode": "sync", "mode": "fast",
                                 "messages": [{"role": "user", "content": c}]}, timeout=timeout)
            n += 1
        except Exception as e:
            print(f"  [warn] memos ingest failed for session {s['session_id']}: {e}")
    return n


def memos_search(base, cube, query, user_id=MEMOS_USER_ID, limit=5, timeout=120, strict=False):
    """Direct recall against MemOS /product/search for this cube. Returns the
    recalled (LLM-rewritten) memory strings from data.text_mem[].memories[].memory.
    A freshly-written cube is intermittently not yet queryable (collection-init
    race, esp. under concurrent ingest), so retry briefly on an empty result (an error
    counts as empty here). strict: raise RecallFailed if the last try was an error."""
    def _once():
        try:
            out = _memos_post(base, "/product/search",
                              {"query": query[:4000], "user_id": user_id,
                               "mem_cube_id": cube, "top_k": limit}, timeout=timeout)
        except Exception as e:
            print(f"  [warn] memos search failed ({e})")
            return [], e
        data = out.get("data", out) if isinstance(out, dict) else {}
        mems = []
        for grp in (data.get("text_mem") or []):
            for m in (grp.get("memories") or []):
                t = m.get("memory")
                if isinstance(t, str) and t.strip():
                    mems.append(t.strip())
        return list(dict.fromkeys(mems))[:limit], None

    mems, err = _once()
    for backoff in (1.0, 2.0):          # cold-cube race: only pays the wait when empty
        if mems:
            break
        time.sleep(backoff)
        mems, err = _once()
    if strict and not mems and err is not None:
        raise RecallFailed(f"memos search failed: {err}") from err
    return mems


def _openclaw(*argv, why=""):
    """Run an openclaw config/plugin command and COMPLAIN if it fails.

    These calls used to swallow their exit status. A plugin that is not installed on this
    host fails to enable, the harness proceeds, the agent has no memory tool to call, and
    the condition scores its no-history floor on a run whose log looks clean --
    `retrieval_call_count` = 0 being the only trace. That is the same silent-integration
    failure the study is about, in our own tooling.
    """
    r = subprocess.run(["openclaw", *argv], capture_output=True, text=True)
    if r.returncode != 0:
        # The runtime prefixes unrelated warnings (state migrations, plugin-allow notices)
        # ahead of the real error, so printing the first line reports the noise and hides
        # the cause. Drop the known banners and show what is left.
        NOISE = ("[state-migrations]", "Legacy state migration", "Config warnings:",
                 "Doctor warnings", "[plugins]", "- plugins.entries", "│", "╭", "╰", "├")
        msg = [l.strip() for l in (r.stderr or "").splitlines() + (r.stdout or "").splitlines()
               if l.strip() and not any(l.strip().startswith(n) for n in NOISE)]
        print(f"  [FAIL] openclaw {' '.join(argv)} -> exit {r.returncode}"
              f"{' (' + why + ')' if why else ''}")
        for l in msg[:3]:
            print(f"         {l}")
        if not msg:
            print(f"         (no message beyond the runtime's own warnings — run the "
                  f"command by hand to see it)")
    return r


def set_plugin(plugin_id, enable):
    """Enable or disable one memory plugin.

    Only ENABLE failures matter. Disabling a plugin that is not installed on this host
    fails, but the goal -- "this plugin is not active" -- already holds, and every run
    disables every plugin it is not using, so reporting those would print several benign
    failures per run. Warnings that always fire get skimmed, and the one that matters (an
    enable that failed, leaving the agent with no memory tool) would be lost in them.
    """
    sub = "enable" if enable else "disable"
    r = subprocess.run(["openclaw", "plugins", sub, plugin_id],
                       capture_output=True, text=True)
    if r.returncode != 0 and enable:
        msg = (r.stderr or r.stdout or "").strip().splitlines()
        print(f"  [FAIL] could not enable {plugin_id} on this host -- the agent will have "
              f"no memory tool and this condition will score its floor.")
        if msg:
            print(f"         {msg[0]}")
    return r


def check_hindsight_wiring(args):
    """E1 Hindsight talks to the daemon twice: the harness ingests to --hs-base-url, and
    the plugin recalls from its own hindsightApiUrl. Both must be the same live daemon,
    or the agent searches somewhere other than where the data went (an empty bank, or a
    port with nothing on it) and every answer is a floor answer marked ok."""
    if not hs_daemon_up(args.hs_base_url):
        raise SystemExit(f"!! no Hindsight daemon at --hs-base-url {args.hs_base_url}. Use the "
                         f"URL run_hindsight_pool.sh printed ('daemon ready at ...', port 9100 "
                         f"by default).")
    got = subprocess.run(["openclaw", "config", "get",
                          "plugins.entries.hindsight-openclaw.config.hindsightApiUrl"],
                         capture_output=True, text=True).stdout
    urls = re.findall(r"https?://[^\s\"',]+", got)
    plugin_url = urls[-1].rstrip("/") if urls else None
    if plugin_url != args.hs_base_url.rstrip("/"):
        raise SystemExit(f"!! the hindsight plugin recalls from {plugin_url!r} but --hs-base-url "
                         f"is {args.hs_base_url}: the agent would search a different daemon than "
                         f"the one ingested into.\n   Fix: HS_URL={args.hs_base_url} bash "
                         f"setup_hindsight_external.sh")
    print(f"[hindsight] ingest and plugin recall both at {plugin_url} (daemon up)")


def set_hindsight_bank(bank_id):
    """Pin a fresh bank for the next instance (requires dynamicBankId=false).
    A new bankId = empty bank, so each instance is isolated without a delete API."""
    subprocess.run(["openclaw", "config", "set",
                    "plugins.entries.hindsight-openclaw.config.bankId", bank_id],
                   capture_output=True, text=True)


# E1 native-tool mode: turn OFF the plugins' auto-recall/auto-capture hooks so
# retrieval happens ONLY when the agent calls the tool (the E1 definition). Without
# this the plugin's before_agent_start hook auto-injects memories, which is E0
# behaviour wearing an E1 costume. Key names follow each plugin's openclaw.plugin.json.
# ⚠️ VERIFY: a wrong/absent config key silently no-ops — confirm with
# `openclaw config get plugins.entries.<id>.config` after running this.
NATIVE_TOOL_CONFIG = {
    "memory-mem0":        {"autoRecall": False, "autoCapture": False},
    "memory-supermemory": {"autoRecall": False, "autoCapture": False},
    # hindsight-openclaw >= 0.9 registers its agent tools (agent_knowledge_*) ONLY with
    # enableKnowledgeTools=true; without it the agent has no memory tool at all.
    "hindsight-openclaw": {"autoRecall": False, "autoRetain": False, "enableKnowledgeTools": True},
    "memory-engine":      {},   # memory-engine is already tool-driven (no auto hooks)
    # memos: turn ON the registerTool wrapper (nativeTools) and turn OFF the
    # auto-inject recall hook so retrieval is purely agent-driven.
    "memos-cloud-openclaw-plugin": {"nativeTools": True, "recallEnabled": False},
    "mc-e1-probe": {},   # plain registerTool, no hooks to disable
}


def set_native_tool_mode(plugin_id):
    """Configure `plugin_id` so recall is agent-tool-driven (E1), not auto-injected,
    and mount it in the single-select memory slot so its tools are available."""
    _openclaw("config", "set", "plugins.slots.memory", plugin_id,
              why="mounting the memory slot")
    want = NATIVE_TOOL_CONFIG.get(plugin_id, {})
    set_errors = []
    for k, v in want.items():
        # No --merge: OpenClaw 2026.7 refuses it on a single value ("Cannot merge
        # <path>; use --replace"), so the flag silently kept its old value.
        r = subprocess.run(["openclaw", "config", "set",
                            f"plugins.entries.{plugin_id}.config.{k}",
                            "true" if v else "false", "--strict-json"],
                           capture_output=True, text=True)
        set_errors += [f"{k}: {l.strip()}" for l in (r.stdout + r.stderr).splitlines()
                       if l.strip().startswith("Error:")]
    print(f"[e1] native-tool mode for {plugin_id}: "
          f"{NATIVE_TOOL_CONFIG.get(plugin_id, {}) or '(already tool-driven)'}")
    failures = []

    # Read the config back rather than trusting exit codes. The runtime exits non-zero
    # whenever ANY config warning is pending -- a stale entry for a plugin that is not
    # installed on this host is enough -- so a `config set` that worked reports failure and
    # the warning becomes noise that hides a real one. What matters is the value that ended
    # up there, which is also the only thing that catches a key the plugin never defined:
    # such a key is accepted and ignored, leaving auto-recall ON, i.e. E0 behaviour wearing
    # an E1 costume with no error anywhere.
    got = subprocess.run(["openclaw", "config", "get",
                          f"plugins.entries.{plugin_id}.config"],
                         capture_output=True, text=True).stdout
    for k, v in want.items():
        exp = "true" if v else "false"
        if f'"{k}"' in got:
            seen = got.split(f'"{k}"', 1)[1].lstrip(": ").split(",")[0].split("\n")[0].strip()
            if seen.lower() not in (exp, exp + "\n"):
                failures.append(f"{plugin_id}.config.{k} reads back as {seen!r}, wanted {exp}. "
                                f"Auto-recall left on would make this cell E0 in E1 clothing.")
        else:
            print(f"  [warn] {plugin_id} does not define config.{k} — the setting is "
                  f"accepted and ignored; confirm the plugin's own hook names.")

    slot = _openclaw("config", "get", "plugins.slots.memory")
    got = (slot.stdout or "").strip()
    if plugin_id not in got:
        failures.append(f"memory slot is {got!r}, expected {plugin_id!r} — the agent will "
                        f"have no memory tool to call and this condition will score its floor.")
    if failures:
        # Stop before any row is written: a run that only prints [FAIL] keeps going and
        # mixes E0-behaving rows into an E1 file.
        raise SystemExit("!! E1 setup failed, no rows written:\n" +
                         "\n".join(f"   [FAIL] {f}" for f in failures) +
                         ("\n   openclaw said:\n" + "\n".join(f"     {e}" for e in set_errors)
                          if set_errors else ""))


def set_memos_cube(args, cube):
    """E1 memos: point the memos plugin's native `memos_search` tool at this
    instance's cube (and the self-hosted server) so it recalls exactly what the
    harness ingested. Mirrors set_hindsight_bank's per-instance isolation."""
    for k, v in (("memCubeId", cube), ("baseUrl", args.memos_base_url),
                 ("userId", MEMOS_USER_ID)):
        subprocess.run(["openclaw", "config", "set",
                        f"plugins.entries.memos-cloud-openclaw-plugin.config.{k}", v],
                       capture_output=True, text=True)


def set_mem0_plugin_target(args):
    """E1 mem0: point the memory-mem0 plugin's tools at the server and user the harness
    ingests into (--mem-base-url / --mem-user-id). The plugin keeps its own baseUrl; it
    happened to equal the 8420 default, so every run on another port (E8 nomic on 8440,
    21 Nov pilot) ingested into one server and searched another. Read back, stop on a
    mismatch: that failure looks exactly like weak memory ("I don't know")."""
    want = {"baseUrl": args.mem_base_url, "userId": args.mem_user_id}
    for k, v in want.items():
        _openclaw("config", "set", f"plugins.entries.memory-mem0.config.{k}", v,
                  why=f"pointing memory-mem0 at {v}")
    got = subprocess.run(["openclaw", "config", "get", "plugins.entries.memory-mem0.config"],
                         capture_output=True, text=True).stdout
    bad = [f"{k} should be {v!r}" for k, v in want.items() if f'"{v}"' not in got]
    if bad:
        raise SystemExit("!! memory-mem0 plugin config did not take, no rows written: "
                         + "; ".join(bad))
    print(f"[e1] memory-mem0 -> {args.mem_base_url} (user {args.mem_user_id})")


def set_supermemory_tag(args, tag=SM_TAG):
    """E1 supermemory: point the plugin's `supermemory-search` at the SAME
    containerTag the harness ingested into (SM_TAG). Without this the plugin
    searches its config-default tag (a different namespace) and recalls nothing,
    so every answer is memory-free (f1≈0). Analogue of set_memos_cube."""
    subprocess.run(["openclaw", "config", "set",
                    "plugins.entries.memory-supermemory.config.containerTag", tag],
                   capture_output=True, text=True)


def _hermes_home():
    return os.environ.get("HERMES_HOME", os.path.expanduser("~/.hermes"))


def _hermes_config_set(key, value):
    """`hermes config set <key> <value>`, best-effort (analogue of set_plugin for OpenClaw)."""
    subprocess.run([os.environ.get("HERMES_BIN", "hermes"), "config", "set", key, value],
                   capture_output=True, text=True)


# Hermes's own interpreter (hermes_probe.py imports Hermes) and the dedicated eval home.
HERMES_PY = os.environ.get("HERMES_PY",
                           os.path.expanduser("~/.hermes/hermes-agent/venv/bin/python"))
HERMES_EVAL_HOME = os.environ.get("MC_HERMES_HOME", os.path.expanduser("~/.hermes-mc"))
# E1 memory provider on Hermes, per backend (spec["ingest"]). mc_* are ours, under
# mem_sys/hermes-plugins and linked into the eval home by setup_hermes_eval.sh:
#   mc_mem0   = Hermes's native Mem0 provider with prefetch()/sync_turn() off. The native
#               one recalls for the question before every turn and writes every Q/A back,
#               with no setting to stop either (the Hermes form of the paper's Mem0
#               autoRecall leak).
#   mc_memos  = MemOS has no Hermes provider; same search call as the OpenClaw
#               memos_search wrapper (native-tools.js).
#   mc_memgpt = memory-engine is an OpenClaw-only plugin; a port of its tools over the
#               same archival files. Disclosed as our port.
# hs: mc_hindsight = native provider + the agent-set recall budget OpenClaw has (22 Nov)
HERMES_E1_PROVIDER = {"direct": "mc_mem0", "sm": "supermemory", "hs": "mc_hindsight",
                      "memos": "mc_memos", "me": "mc_memgpt"}
# backends whose Hermes E1 path is wired end to end (provider + per-instance namespace)
HERMES_E1_READY = {"direct", "sm", "hs", "memos", "me"}


def use_hermes_eval_home():
    """Run Hermes from a clean HERMES_HOME (built by setup_hermes_eval.sh), never ~/.hermes:
    the user home holds MEMORY.md/USER.md notes written by earlier eval questions and a
    session log that session_search can read. Hermes's code and venv stay where they are."""
    home = Path(HERMES_EVAL_HOME)
    if not (home / "config.yaml").exists():
        raise SystemExit(f"!! Hermes eval home {home} is not set up. Run: bash setup_hermes_eval.sh")
    os.environ["HERMES_HOME"] = str(home)
    # Hermes loads $HERMES_HOME/.env with override=True, so a key there beats the shell's
    # (which check_openrouter_key verified). 21 Nov: the home linked ~/.hermes/.env, whose
    # OpenRouter key is revoked, and every pilot answer was "HTTP 401: User not found."
    env_file = home / ".env"
    shell_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if env_file.exists() and shell_key:
        for line in env_file.read_text(errors="replace").splitlines():
            k, _, v = line.partition("=")
            if k.strip() == "OPENROUTER_API_KEY":
                v = v.strip().strip("\"'")
                if v and v != shell_key:
                    fp = lambda s: hashlib.sha256(s.encode()).hexdigest()[:8]
                    raise SystemExit(
                        f"!! {env_file} sets OPENROUTER_API_KEY (fingerprint {fp(v)}) to a "
                        f"different key than this shell (fingerprint {fp(shell_key)}), and Hermes "
                        f"lets that file win. Re-run: bash setup_hermes_eval.sh")
    for f in ("MEMORY.md", "USER.md"):
        p = home / "memories" / f
        if p.exists() and p.read_text(errors="replace").strip():
            raise SystemExit(f"!! {p} is not empty: an eval run wrote Hermes notes. Move it "
                             f"aside (keep it as evidence) before running.")


def hermes_lockdown(spec, provider=""):
    """Hermes counterpart of set_agent_tool_policy. Configures the eval home (built-in
    notes OFF in every condition; memory.provider = `provider` in E1, none in E0), picks
    the toolset (E0: context_engine = zero tools; E1: memory, the only route Hermes has
    for provider tools), then builds the agent the way `hermes -z` does (hermes_probe.py,
    no model call) and stops unless exactly the allowed tools are offered: nothing in E0;
    the provider's tools plus Hermes's built-in `memory` tool in E1 (inert: with the
    notes off it has no store, so it can neither read nor carry anything between
    questions). Returns the offered tool names for the rows."""
    e1 = spec.get("regime") == "e1"
    toolsets = "memory" if e1 else "context_engine"
    os.environ["HERMES_TOOLSETS"] = toolsets
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    r = subprocess.run([HERMES_PY, str(Path(__file__).with_name("hermes_probe.py")),
                        "-t", toolsets, "--configure", provider if e1 else ""],
                       capture_output=True, text=True, timeout=300, env=env)
    try:
        got = json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        raise SystemExit(f"!! Hermes lockdown probe failed (rc={r.returncode}):\n"
                         f"{(r.stderr or r.stdout)[-2000:]}")
    tools, ptools = set(got.get("tools") or []), set(got.get("provider_tools") or [])
    problems = []
    if Path(got.get("hermes_home", "")).resolve() != Path(os.environ["HERMES_HOME"]).resolve():
        problems.append(f"probe ran in HERMES_HOME={got.get('hermes_home')}")
    if got.get("memory_store") or got.get("memory_text"):
        problems.append("Hermes's built-in notes are loaded")
    if e1:
        if not ptools:
            problems.append(f"provider {provider!r} offers no tools (installed? reachable?)")
        extra = tools - ptools - {"memory"}
        if extra:
            problems.append(f"non-memory tools offered: {sorted(extra)}")
        if not ptools <= tools:
            problems.append(f"provider tools missing from the offer: {sorted(ptools - tools)}")
    elif tools:
        problems.append(f"E0 must offer no tools, got {sorted(tools)}")
    if problems:
        raise SystemExit("!! Hermes tool lockdown failed, no rows written:\n   "
                         + "\n   ".join(problems) + f"\n   probe: {json.dumps(got)}")
    print(f"  [tools] hermes -t {toolsets}: offered {sorted(tools) or 'nothing'}"
          f"{' via provider ' + provider if e1 else ''}; built-in notes off")
    return sorted(tools)


def set_hermes_supermemory(args, tag):
    """Hermes E1 supermemory: point Hermes's NATIVE supermemory provider at the
    self-hosted server + this instance's containerTag, agent-driven. From the plugin
    source: base_url/api_key/containerTag come from env (SUPERMEMORY_BASE_URL /
    SUPERMEMORY_API_KEY / SUPERMEMORY_CONTAINER_TAG); auto_recall / auto_capture /
    search_mode come from $HERMES_HOME/supermemory.json. auto_recall=false forces the
    agent to call supermemory_search itself (clean E1); auto_capture=false keeps
    ingest harness-owned. The plugin sanitizes the tag hyphens->underscores, so `tag`
    is already the underscore form (sm_tag) the harness ingested into. search_mode=
    documents avoids the SDK's /v4 memories route that ignores containerTag on
    self-hosted (the OpenClaw-JS lesson) — verify on first run and flip if empty."""
    os.environ["SUPERMEMORY_BASE_URL"] = args.sm_base_url
    os.environ["SUPERMEMORY_API_KEY"] = args.sm_api_key
    os.environ["SUPERMEMORY_CONTAINER_TAG"] = tag
    # memory.provider / toolsets / built-in notes are set once per condition by
    # hermes_lockdown(). (This used to switch memory_enabled ON, on the belief that the
    # provider's tools need it. They don't: Hermes offers them whenever the `memory`
    # toolset is requested. What memory_enabled=true did add was the built-in notes,
    # injected into every prompt: all 3,060 sessions of the paper's Hermes E1 carried
    # notes like 'User asked about "step 40" - I don't have this information.')
    home = _hermes_home()
    os.makedirs(home, exist_ok=True)
    with open(os.path.join(home, "supermemory.json"), "w") as f:
        # container_tag is written here as well as exported: the plugin prefers the env
        # var, but persisting it means a manual `hermes -z` reproduces exactly what the
        # harness ran, which is the only way to debug an empty recall by hand.
        json.dump({"auto_recall": False, "auto_capture": False,
                   "base_url": args.sm_base_url, "container_tag": tag,
                   "search_mode": os.environ.get("HERMES_SM_SEARCH_MODE", "documents")}, f)


def set_hermes_mem0(args, user_id):
    """Hermes E1 mem0: point the mc_mem0 provider (Hermes's native Mem0 provider with
    prefetch/sync_turn off, mem_sys/hermes-plugins/mc_mem0) at the self-hosted mem0
    server + this instance's user_id. MEM0_HOST set => the self-hosted HTTP backend
    (POST /search, POST/PUT/DELETE /memories, served by memserver/mem0_server.py).
    NB the native provider DOES auto-recall: prefetch() searches with the question
    before every turn and injects the hits, and sync_turn() writes each Q/A back; there
    is no setting for either, hence the wrapper. mem0.json is the canonical home for
    host/user_id; env is the fallback the subprocess inherits."""
    os.environ["MEM0_HOST"] = args.mem_base_url
    os.environ["MEM0_USER_ID"] = str(user_id)
    os.environ.setdefault("MEM0_API_KEY", "local-dev-token")
    home = _hermes_home()
    os.makedirs(home, exist_ok=True)
    with open(os.path.join(home, "mem0.json"), "w") as f:
        json.dump({"host": args.mem_base_url, "user_id": str(user_id)}, f)


def set_hermes_hindsight(args, bank):
    """Hermes E1 hindsight: Hermes's NATIVE provider (plugins/memory/hindsight, needs
    hindsight-client in Hermes's venv) in local_external mode against the harness's
    Hindsight API, on this instance's bank. auto_recall/auto_retain off and
    memory_mode=tools (no context injection: the provider defaults to recalling before
    every turn and retaining every turn). Read from $HERMES_HOME/hindsight/config.json.

    Recall is matched to what OpenClaw's E1 agent gets from `agent_knowledge_recall`
    (@vectorize-io/hindsight-agent-sdk + hindsight-client): fact types world+experience,
    max_tokens 1024 by default, budget mid. The provider is mc_hindsight (Hermes's native one
    plus a `max_tokens` the agent may raise to 4,096, as OpenClaw's agent may after
    eval/patch_hindsight_openclaw.py; 22 Nov). Hermes's own defaults differ (observation-only, 4096):
    observations exist only after the server's async consolidation, which lags by hours
    on the big MemoryAgentBench banks, so the defaults would measure consolidation
    timing, not the framework. MC_HERMES_HS_NATIVE=1 keeps Hermes's defaults instead."""
    d = Path(_hermes_home()) / "hindsight"
    d.mkdir(parents=True, exist_ok=True)
    cfg = {"mode": "local_external", "api_url": args.hs_base_url, "bank_id": bank,
           "auto_recall": False, "auto_retain": False, "memory_mode": "tools",
           "budget": "mid"}
    if os.environ.get("MC_HERMES_HS_NATIVE") != "1":
        cfg.update({"recall_types": "world,experience", "recall_max_tokens": 1024})
    (d / "config.json").write_text(json.dumps(cfg))


def set_hermes_memos(args, cube):
    """Hermes E1 memos: point mc_memos (port of the OpenClaw memos_search wrapper) at the
    MemOS server and this instance's cube; same user id as set_memos_cube."""
    (Path(_hermes_home()) / "mc_memos.json").write_text(json.dumps({
        "base_url": args.memos_base_url, "user_id": MEMOS_USER_ID, "mem_cube_id": cube}))


def hermes_trace_row(qa_sid):
    """E1 AgentTrace row for Hermes, built from its `--usage-file` JSON dump (written
    per-QA to HERMES_USAGE_DIR). Gives the token split + api_calls; retrieval_call_count
    / tool_call_success aren't in the usage file (they'd need agent.log parsing) so they
    stay null. Shape mirrors parse_agent_trace().as_row() so write_summary reads it."""
    row = {"n_turns": None, "retrieval_call_count": None, "retrieval_turn_indices": [],
           "write_call_count": None, "tool_call_count": None, "tool_call_success_count": None,
           "malformed_tool_call_count": None, "tokens_in_cache_miss": None,
           "tokens_in_cache_hit": None, "tokens_out": None, "max_call_input_tokens": None,
           "long_context_tier_triggered": False, "usage_found": False,
           "tool_call_success_rate": None}
    usage_dir = os.environ.get("HERMES_USAGE_DIR")
    if not usage_dir:
        return row
    try:
        with open(os.path.join(usage_dir, f"{qa_sid}.usage.json")) as f:
            u = json.load(f)
    except Exception:
        return row
    # Hermes normalises usage (agent/usage_pricing.py): input_tokens = prompt total minus
    # cache_read minus cache_write, i.e. ALREADY the uncached part, and
    # total_tokens = input + output + cache_read + cache_write. So miss = input (+ writes,
    # which are uncached too; 0 on DeepSeek). The first version subtracted cache_read a
    # second time and clamped at 0 (MemOS pilot: miss 0 instead of 27,759).
    inp = u.get("input_tokens") or 0
    hit = u.get("cache_read_tokens") or 0
    wr = u.get("cache_write_tokens") or 0
    out = u.get("output_tokens")
    tot = u.get("total_tokens")
    if tot is not None and tot != inp + hit + wr + (out or 0):
        print(f"  [warn] Hermes usage for {qa_sid} does not add up: total {tot} != input {inp} "
              f"+ cache_read {hit} + cache_write {wr} + output {out}")
    row.update({"n_turns": u.get("api_calls"), "tokens_in_cache_hit": hit,
                "tokens_in_cache_miss": inp + wr,
                "tokens_out": out, "usage_found": True,
                "session_id": u.get("session_id")})
    row.update(hermes_session_tools(u.get("session_id")))
    return row


def hermes_session_tools(session_id):
    """Tool-call side of a Hermes E1 trace, from the eval home's session log (state.db:
    assistant `tool_calls` + `tool` result rows). The usage file names the session, so
    every QA maps to exactly one session even with --qa-workers. Same fields and the
    same name sets (e1_trace) as the OpenClaw trace, so the two frameworks' rows compare
    directly; previously Hermes rows carried tokens only. Result rows whose JSON has an
    "error" key count as failed calls.

    A call to a tool that was never offered (the model invents one, e.g. `session_search`
    in the 21 Nov MemGPT pilot) gets Hermes's refusal "Tool 'X' does not exist. Available
    tools: ..." and no data. It counts as a FAILED call and goes to
    `unavailable_tool_calls`, not `other_tool_calls`: nothing outside memory was reached,
    so it is not an off-protocol tool use (the lockdown check), but it is a broken call
    (the tool-success gate)."""
    from e1_trace import MEMORY_TOOL_NAMES, RETRIEVAL_TOOL_NAMES
    db = Path(os.environ.get("HERMES_HOME", _hermes_home())) / "state.db"
    if not session_id or not db.exists():
        return {"session_found": False}
    import sqlite3
    try:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=30)
        try:
            msgs = con.execute("SELECT role, tool_calls, tool_name, content FROM messages "
                               "WHERE session_id=? ORDER BY id", (session_id,)).fetchall()
        finally:
            con.close()
    except Exception as e:
        return {"session_found": False, "session_error": str(e)[:200]}
    if not msgs:
        return {"session_found": False}
    turn, calls, results, other, unavailable = 0, [], [], {}, {}
    malformed = 0
    for role, tool_calls, tool_name, content in msgs:
        if role == "assistant":
            turn += 1
            try:
                tcs = json.loads(tool_calls) if tool_calls else []
            except Exception:
                tcs, malformed = [], malformed + 1
            for tc in tcs or []:
                name = ((tc or {}).get("function") or {}).get("name")
                if not name:
                    malformed += 1
                    continue
                calls.append((turn, name))
                if name not in MEMORY_TOOL_NAMES:
                    other[name] = other.get(name, 0) + 1
        elif role == "tool":
            m = _HERMES_NO_TOOL_RE.match((content or "").lstrip())
            if m:
                unavailable[m.group(1)] = unavailable.get(m.group(1), 0) + 1
                results.append((m.group(1), True, len(content or "")))
                continue
            err = False
            try:
                obj = json.loads(content or "")
                err = isinstance(obj, dict) and bool(obj.get("error"))
            except Exception:
                err = (content or "").lstrip().lower().startswith("error")
            results.append((tool_name, err, len(content or "")))
    for name, k in unavailable.items():          # refused, so not an off-protocol use
        left = other.get(name, 0) - k
        if left > 0:
            other[name] = left
        else:
            other.pop(name, None)
    retr = [(t, n) for t, n in calls if n in RETRIEVAL_TOOL_NAMES]
    ok = sum(1 for _, err, _ in results if not err)
    return {"session_found": True,
            "tool_call_count": len(calls),
            "tool_call_success_count": ok,
            "tool_call_success_rate": (ok / len(results)) if results else None,
            "malformed_tool_call_count": malformed,
            "retrieval_call_count": len(retr),
            "retrieval_turn_indices": [t for t, _ in retr],
            "write_call_count": sum(1 for _, n in calls
                                    if n in MEMORY_TOOL_NAMES and n not in RETRIEVAL_TOOL_NAMES),
            "injected_chars_per_call": [c for n, _, c in results if n in RETRIEVAL_TOOL_NAMES],
            "other_tool_calls": other,
            "unavailable_tool_calls": unavailable}


_HERMES_NO_TOOL_RE = re.compile(r"Tool '([^']+)' does not exist")


def ensure_memory_plugins(active):
    """Enable exactly `active` (or none, for baselines) and disable every other
    memory plugin — so a baseline run is genuinely memory-free even if a memory
    plugin was left enabled by a previous run/manual setup."""
    for p in MEMORY_PLUGINS:
        set_plugin(p, p == active)


def mem_reset(base_url, user_id):
    """Clear the memory store for this user so each instance starts clean.
    Targets the Mem0 server's /reset (see memserver/mem0_server.py)."""
    if not base_url:
        return
    try:
        url = f"{base_url.rstrip('/')}/reset?user_id={user_id}"
        req = urllib.request.Request(url, data=b"", method="POST")
        with urllib.request.urlopen(req, timeout=300) as r:
            d = json.load(r)
        # Servers from before the fix return no "remaining"; the fixed one deletes until
        # empty and says what is left. Anything left would leak into the next instance.
        if isinstance(d, dict) and d.get("remaining"):
            print(f"  [FAIL] memory reset left {d['remaining']} memories for {user_id} at "
                  f"{base_url}; the next instance will see them")
    except Exception as e:
        print(f"  [warn] memory reset failed ({e}); instances may leak memory")


# ---------------------------------------------------------------------------
# Mem0 guard
# ---------------------------------------------------------------------------
# A running mem0_server process can stop finding memories it has stored (found 10-12 Dec
# 2026): no error, the search just returns other memories, so the instance is answered
# from a worse recall and Mem0 scores lower. The files are fine -- a new process on the
# same store finds them -- and the fault appeared within one cell on servers started on
# empty stores (1 of 7 servers per 3-h cell; one server within 31 min), with or without a
# lock around the store calls (stress test, 12 Dec). Cause not pinned down, so the guard
# checks what matters: after each instance's ingest, search a sample of its stored
# memories by their exact text; a healthy server returns every one in its top 5. On a
# miss, restart that server (same command, environment and log; store kept, so nothing
# is ingested again) and check again before any question is asked. After the questions
# the check runs again (logged; restarts a failing server so the next instance starts on
# a new process). Every check goes to <out>/mem0_guard.jsonl; Mem0 rows carry the
# pre-question result as `mem0_guard`.
MEM0_GUARD = True             # --no-mem0-guard turns it off
MEM0_GUARD_SAMPLE = 20        # --mem0-guard-sample
MEM0_GUARD_LOG = None         # <out>/mem0_guard.jsonl, set in main()
MEM0_GUARD_STATS = Counter()
MEM0_GUARD_STOP = threading.Event()   # set when a server cannot be restarted: queued instances return
_MEM0_GUARD_LOCK = threading.Lock()


class Mem0GuardFailed(Exception):
    """The server still fails the exact-text check after a restart: skip the instance
    (no rows; --resume retries it)."""


def mem0_selfcheck(base_url, user_id, sample=20, seed=""):
    """Exact-text self-recall. Lists the user's memories (GET /memories with a large limit;
    an older server ignores the limit and lists 20), takes up to `sample` of them spread
    over the store (seeded, so a rerun checks the same ones), and searches each by its own
    text (top 5, threshold 0). Returns (found, checked, missed texts)."""
    import random
    import urllib.parse
    base = base_url.rstrip("/")
    q = urllib.parse.urlencode({"user_id": user_id, "limit": 100000})
    with urllib.request.urlopen(f"{base}/memories?{q}", timeout=120) as r:
        items = [m for m in json.load(r).get("memories", []) if (m.get("memory") or "").strip()]
    if len(items) > sample:
        items = random.Random(f"{seed}|{len(items)}").sample(items, sample)
    found, missed = 0, []
    for it in items:
        txt = it["memory"].strip()
        p = urllib.parse.urlencode({"query": txt[:4000], "user_id": user_id, "limit": 5,
                                    "threshold": 0})
        with urllib.request.urlopen(f"{base}/memories/search?{p}", timeout=120) as r:
            rs = json.load(r).get("memories", [])
        hit = any((it.get("id") and x.get("id") == it.get("id"))
                  or (x.get("memory") or "").strip() == txt for x in rs)
        found += hit
        if not hit:
            missed.append(txt[:80])
    return found, len(items), missed


def mem0_restart_local(base_url, wait=300):
    """Restart the Mem0 server behind base_url, if it is a process on THIS host started as
    `uvicorn mem0_server:app --host 127.0.0.1 --port P` (memserver/run_mem0_pool.sh): stop
    exactly that process, start the same command in the same directory with the same
    environment, appending to the same log, and wait for /health. The store on disk is
    kept. Raises RuntimeError when it cannot (another host, a tunnel, no /proc)."""
    import signal
    import urllib.parse
    u = urllib.parse.urlparse(base_url)
    port = u.port
    if u.hostname not in ("127.0.0.1", "localhost") or not port:
        raise RuntimeError(f"{base_url} is not a server on this host")
    if not Path("/proc").is_dir():
        raise RuntimeError("no /proc on this host; cannot find the server process")
    pids = []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            argv = [a.decode(errors="replace") for a in (d / "cmdline").read_bytes().split(b"\0") if a]
        except OSError:
            continue
        if ("mem0_server:app" in argv and "--port" in argv
                and argv[argv.index("--port") + 1:argv.index("--port") + 2] == [str(port)]
                and any(a.endswith("uvicorn") for a in argv)):
            pids.append(int(d.name))
    if len(pids) != 1:
        raise RuntimeError(f"expected one mem0_server process on port {port} on this host, "
                           f"found {len(pids)} (a tunnel or a remote server cannot be restarted)")
    pid = pids[0]
    proc = Path(f"/proc/{pid}")
    argv = [a.decode(errors="replace") for a in (proc / "cmdline").read_bytes().split(b"\0") if a]
    env = dict(kv.decode(errors="replace").split("=", 1)
               for kv in (proc / "environ").read_bytes().split(b"\0") if b"=" in kv)
    cwd = os.readlink(proc / "cwd")
    try:
        log = os.readlink(proc / "fd" / "1")
    except OSError:
        log = ""
    log = log if log.startswith("/") and not log.endswith(" (deleted)") else ""
    os.kill(pid, signal.SIGTERM)
    t = time.time()
    while proc.exists() and time.time() - t < 60:
        time.sleep(0.5)
    if proc.exists():
        os.kill(pid, signal.SIGKILL)
        time.sleep(2)
    out = open(log, "a") if log else subprocess.DEVNULL
    if log:
        out.write(f"\n=== restarted by the harness Mem0 guard "
                  f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} (old pid {pid}) ===\n")
        out.flush()
    new = subprocess.Popen(argv, cwd=cwd, env=env, stdout=out, stderr=subprocess.STDOUT,
                           stdin=subprocess.DEVNULL, start_new_session=True)
    t = time.time()
    while time.time() - t < wait:
        if new.poll() is not None:
            raise RuntimeError(f"restarted {base_url} but the new process exited "
                               f"(code {new.returncode}; log {log or 'none'})")
        try:
            with urllib.request.urlopen(base_url.rstrip("/") + "/health", timeout=5) as r:
                if r.status == 200:
                    return f"pid {pid} -> {new.pid}, healthy after {time.time() - t:.0f}s"
        except Exception:
            pass
        time.sleep(2)
    raise RuntimeError(f"restarted {base_url} but /health did not answer within {wait}s "
                       f"(log {log or 'none'})")


def _mem0_guard_log(entry):
    entry["t"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with _MEM0_GUARD_LOCK:
        if MEM0_GUARD_LOG:
            with open(MEM0_GUARD_LOG, "a") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def mem0_guard(base_url, user_id, cond, uid, stage="pre-qa"):
    """Check the server that holds this instance's memories; restart it on a miss.
    stage "pre-qa": after ingest, before any question. Returns a small dict for the rows,
    raises Mem0GuardFailed if the check still misses more than one memory after the
    restart, and SystemExit if the server cannot be restarted from here.
    stage "post-qa": after the questions; logs, restarts a failing server, never raises
    for a miss (the rows are written; the log shows which instances to look at)."""
    if not MEM0_GUARD:
        return None
    seed = f"{cond}|{uid}"
    entry = {"cond": cond, "uid": uid, "stage": stage, "url": base_url, "user": user_id}

    def check():
        try:
            return mem0_selfcheck(base_url, user_id, MEM0_GUARD_SAMPLE, seed)
        except Exception as e:                      # server down or broken: same as a miss
            return 0, -1, [f"check failed: {type(e).__name__}: {e}"]

    found, n, missed = check()
    entry.update(found=found, checked=n, missed=missed[:5])
    with _MEM0_GUARD_LOCK:
        MEM0_GUARD_STATS[f"{stage} checks"] += 1
    if n >= 0 and found == n:
        entry["result"] = "pass"
        _mem0_guard_log(entry)
        print(f"  [mem0-guard] {uid} {stage} {base_url}: {found}/{n} pass")
        return {"result": "pass", "found": found, "checked": n, "restarts": 0}
    print(f"  [mem0-guard] {uid} {stage} {base_url}: {found}/{max(n, 0)} -- restarting the "
          f"server (store kept)")
    if stage == "post-qa":
        with _MEM0_GUARD_LOCK:
            MEM0_GUARD_STATS["post-qa misses (rows already written)"] += 1
    try:
        how = mem0_restart_local(base_url)
    except RuntimeError as e:
        entry.update(result="cannot-restart", error=str(e))
        _mem0_guard_log(entry)
        raise SystemExit(f"!! Mem0 guard: {base_url} fails the exact-text check ({found}/"
                         f"{max(n, 0)} found, {uid}, {stage}) and cannot be restarted from "
                         f"here: {e}.\n   Restart that server by hand (store kept), then re-run "
                         f"with --resume.")
    with _MEM0_GUARD_LOCK:
        MEM0_GUARD_STATS["restarts"] += 1
    found2, n2, missed2 = check()
    ok = n2 >= 0 and found2 >= n2 - 1                # one miss tolerated after a restart
    entry.update(restart=how, found_after=found2, checked_after=n2, missed_after=missed2[:5],
                 result="restarted-pass" if ok else "fail-after-restart")
    _mem0_guard_log(entry)
    print(f"  [mem0-guard] {uid} {stage} {base_url}: restarted ({how}); "
          f"{found2}/{max(n2, 0)} {'pass' if ok else 'FAIL'}")
    if not ok:
        with _MEM0_GUARD_LOCK:
            MEM0_GUARD_STATS[f"{stage} fail after restart"] += 1
        if stage == "pre-qa":
            raise Mem0GuardFailed(f"{base_url}: {found2}/{n2} after a restart")
    return {"result": entry["result"], "found": found, "checked": n, "found_after": found2,
            "checked_after": n2, "restarts": 1}


def mem0_guard_report(cond):
    if MEM0_GUARD and MEM0_GUARD_STATS:
        print(f"[mem0-guard] {cond}: " + ", ".join(f"{k} {v}" for k, v in sorted(MEM0_GUARD_STATS.items()))
              + (f" (log {MEM0_GUARD_LOG})" if MEM0_GUARD_LOG else ""))
        MEM0_GUARD_STATS.clear()


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def normalize(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(pred, golds):
    p = normalize(pred)
    return any(p == normalize(g) for g in golds)


def token_f1(pred, golds):
    pt = normalize(pred).split()
    best = 0.0
    for g in golds:
        gt = normalize(g).split()
        if not pt or not gt:
            best = max(best, float(pt == gt))
            continue
        common = Counter(pt) & Counter(gt)
        same = sum(common.values())
        if same == 0:
            continue
        prec, rec = same / len(pt), same / len(gt)
        best = max(best, 2 * prec * rec / (prec + rec))
    return best


def golds_for(qa):
    g = qa.get("metadata", {}).get("answers_all")
    if g:
        return [str(x) for x in g]
    return [qa["answer"]] if qa.get("answer") else []


def _judge_prompt(question, golds, pred, abstention, choices=None):
    gold_txt = " OR ".join(golds) if golds else "(none / unanswerable)"
    extra = ""
    if abstention:
        extra = ("\nNOTE: This question is unanswerable from the available "
                 "information. The prediction is CORRECT if it declines / says "
                 "it doesn't know / states the info isn't available.")
    if choices:
        extra += f"\nMultiple-choice options: {json.dumps(choices)}"
    return (
        "You are grading a memory-QA answer. Decide if the PREDICTION is "
        "semantically correct given the GOLD answer(s). The prediction may be "
        "verbose; it is correct if it contains the gold answer.\n"
        f"Question: {question}\nGold answer(s): {gold_txt}\n"
        f"Prediction: {pred}{extra}\n\n"
        'Reply with ONLY a JSON object: {"correct": true|false, "reason": "<short>"}')


def _verdict_bool(v):
    """The judge's "correct" value as True/False, or None when it isn't one.
    bool() is wrong here: bool("false") is True and bool(None) is False."""
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)) and v in (0, 1):
        return bool(v)
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("true", "yes", "correct", "1"):
            return True
        if s in ("false", "no", "incorrect", "0"):
            return False
    return None


# a backslash that does not start a valid JSON escape (e.g. \' or \$ in the reason text)
_BAD_ESCAPE = re.compile(r'\\(?!["\\/bfnrtu])')


def _parse_verdict(text):
    """Read {"correct": ..., "reason": ...} out of the judge's reply.

    Tolerates what the judge sometimes adds around the object: code fences, prose before
    or after, a second JSON object ("Extra data"), and stray backslashes in the reason
    ("Invalid \\escape"). The first object that carries "correct" wins. If no verdict can
    be read, correct is None, not False: the row stays "not judged", so
    --rejudge --only-missing asks again, instead of being silently scored wrong (the old
    parser turned a reply without JSON into correct=False)."""
    text = text or ""
    dec = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        tail = text[i:]
        for cand in (tail, _BAD_ESCAPE.sub(r"\\\\", tail)):
            try:
                obj, _ = dec.raw_decode(cand)
            except ValueError:
                continue
            if isinstance(obj, dict) and "correct" in obj:
                ok = _verdict_bool(obj.get("correct"))
                if ok is not None:
                    return {"correct": ok, "reason": obj.get("reason")}
            break
    # last resort: the key/value pair alone, e.g. a reply cut off by max_tokens
    m = re.search(r'"correct"\s*:\s*"?(true|false)\b', text, re.I)
    if m:
        r = re.search(r'"reason"\s*:\s*"([^"]*)', text)
        return {"correct": m.group(1).lower() == "true", "reason": r.group(1) if r else None}
    return {"correct": None, "reason": f"judge reply not parsed: {text[:120]}"}


def run_judge(question, golds, pred, abstention, jcfg, choices=None):
    """jcfg: {"provider": "anthropic"|"openai", "model", "api_key", "base_url"}."""
    if not jcfg.get("api_key"):
        return {"correct": None, "reason": f"no API key for judge ({jcfg.get('provider')})"}
    prompt = _judge_prompt(question, golds, pred, abstention, choices)
    try:
        if jcfg["provider"] == "anthropic":
            body = json.dumps({"model": jcfg["model"], "max_tokens": 200,
                               "messages": [{"role": "user", "content": prompt}]}).encode()
            req = urllib.request.Request(
                "https://api.anthropic.com/v1/messages", data=body,
                headers={"x-api-key": jcfg["api_key"], "anthropic-version": "2023-06-01",
                         "content-type": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = json.load(r)
            text = "".join(b.get("text", "") for b in data.get("content", []))
        else:  # openai-compatible (e.g. DeepSeek)
            body = json.dumps({"model": jcfg["model"], "max_tokens": 200,
                               "messages": [{"role": "user", "content": prompt}]}).encode()
            req = urllib.request.Request(
                jcfg["base_url"].rstrip("/") + "/chat/completions", data=body,
                headers={"authorization": f"Bearer {jcfg['api_key']}",
                         "content-type": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = json.load(r)
            text = data["choices"][0]["message"]["content"]
        return _parse_verdict(text)
    except Exception as e:
        # Reading the error body (e.read()) can itself hang/timeout on a flaky
        # connection; never let the error handler crash the whole rejudge run.
        try:
            detail = e.read().decode()[:160] if hasattr(e, "read") else str(e)
        except Exception:
            detail = str(e)[:160]
        return {"correct": None, "reason": f"judge error: {detail}"}


def build_judge_cfg(args):
    p = args.judge_provider
    if p == "deepseek":
        return {"provider": "openai", "model": args.judge_model or "deepseek-v4-flash",
                "api_key": os.environ.get("DEEPSEEK_API_KEY"),
                "base_url": "https://api.deepseek.com/v1"}
    if p in ("openai", "chatgpt"):
        return {"provider": "openai", "model": args.judge_model or "gpt-4o-mini",
                "api_key": os.environ.get("OPENAI_API_KEY"),
                "base_url": "https://api.openai.com/v1"}
    if p == "openrouter":
        return {"provider": "openai",
                "model": args.judge_model or os.environ.get("OR_JUDGE_MODEL", "deepseek/deepseek-chat"),
                "api_key": os.environ.get("OPENROUTER_API_KEY"),
                "base_url": "https://openrouter.ai/api/v1"}
    return {"provider": "anthropic", "model": args.judge_model or "claude-haiku-4-5",
            "api_key": os.environ.get("ANTHROPIC_API_KEY"), "base_url": None}


# ---------------------------------------------------------------------------
# One harness process per host
# ---------------------------------------------------------------------------
_HOST_LOCK = None   # the open lock file; the lock lives as long as this reference


def check_openrouter_key(args):
    """Stop at once if OpenRouter rejects this shell's key. A revoked key otherwise shows
    up only as one AGENT-FAIL row per question, after the ingest has already run against
    a memory server that was started from the same shell and holds the same dead key
    (its extraction calls fail too, so the ingest looks fast and stores nothing)."""
    if not ("openrouter" in (args.agent_model or "")
            or os.environ.get("HERMES_PROVIDER") == "openrouter"):
        return
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise SystemExit("!! OPENROUTER_API_KEY is not set in this shell; source eval/.env first")
    fp = hashlib.sha256(key.encode()).hexdigest()[:8]
    req = urllib.request.Request("https://openrouter.ai/api/v1/key",
                                 headers={"Authorization": f"Bearer {key}"})
    try:
        urllib.request.urlopen(req, timeout=20).read()
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            raise SystemExit(
                f"!! OpenRouter rejects the key in this shell (HTTP {e.code}, key fingerprint "
                f"{fp}).\n   Re-source eval/.env, then restart any memory server started from "
                f"this shell: it holds the same key.")
        print(f"[warn] could not verify the OpenRouter key (HTTP {e.code}); continuing")
    except Exception as e:
        print(f"[warn] could not verify the OpenRouter key ({e}); continuing")
    else:
        print(f"[key] OpenRouter key ok (fingerprint {fp})")


def acquire_host_lock(args, conditions):
    """Refuse to start while another harness process runs on this host.

    Two processes share more than CPU: the OpenClaw config (which memory plugin is
    enabled, auto-recall on or off), the eval agents and their session files, and the
    backends' namespaces (mem0-e1 has a single user_id). A baseline run disables every
    memory plugin under a running E1 condition; two runs of one condition delete each
    other's session files, which is how 123 Mem0 E1 rows lost their traces. flock is
    released by the kernel when the process exits, however it exits, so there is no
    stale lock to clean up."""
    global _HOST_LOCK
    fp = Path.home() / ".mc-harness.lock"
    fh = open(fp, "a+")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fh.seek(0)
        holder = fh.read().strip() or "unknown"
        if args.allow_concurrent:
            print(f"[lock] WARNING: another harness process holds {fp} ({holder}); "
                  f"continuing because of --allow-concurrent")
            return
        raise SystemExit(f"!! another harness process is running on this host:\n"
                         f"   {holder}\n"
                         f"   Wait for it, or pass --allow-concurrent if the two runs share no\n"
                         f"   OpenClaw config, agent or backend namespace.")
    fh.seek(0)
    fh.truncate()
    fh.write(f"pid={os.getpid()} run_tag={args.run_tag} conditions={','.join(conditions)} "
             f"out={args.out} started={time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    fh.flush()
    _HOST_LOCK = fh


def inst_key(cond, i, run_tag):
    """Per-instance session id and backend namespace (hindsight bank, supermemory tag,
    memos cube). Carries the run tag, so a later run never lands in a namespace an earlier
    run filled: instance indices shift whenever the sample file changes, and the memos /
    hindsight paths do not reset a namespace before ingesting into it."""
    return f"mc-{cond}-i{i}-{run_tag}"


# ---------------------------------------------------------------------------
# Parallel work units
# ---------------------------------------------------------------------------
def process_qa(cond, spec, rec, qa, qa_sid, args, jcfg, ingest_seconds, out_dir,
               agent=None, message=None, sessions_ingested=None, injected=None,
               recall_error=None):
    """Answer one QA and score it. No shared mutable state, so many of these run
    concurrently. `qa_sid` is unique per QA to avoid concurrent writes to one
    OpenClaw session file. `agent` overrides args.agent (used for per-worker
    isolated agents). `message` overrides the built prompt (used for direct-recall
    memory injection). `sessions_ingested` = how many of the instance's sessions
    actually made it into the store (< total => partial ingest, e.g. a session
    timed out or 500'd); recorded so partial instances are never silently trusted.
    `injected` = the memory lines put into `message` (direct-recall / oracle), recorded
    as injected_items / injected_chars. `recall_error` = the RecallFailed of this question's
    direct recall: no model call, a failed row instead. Returns (row, res)."""
    src = rec["source"]
    agent = agent or args.agent
    # Callers build qa_sid from (cond, instance index, qa index), which repeats across
    # runs; the run tag makes it unique per process, so no other run can delete or append
    # to this QA's session file.
    if not qa_sid.endswith(args.run_tag):
        qa_sid = f"{qa_sid}-{args.run_tag}"
    n_sess = len(rec.get("sessions") or [])
    # `None` means the caller did not report a count, which is not the same as "all
    # sessions landed" -- treat it as unknown rather than as complete, so a path that
    # forgets to report shows up as a flagged row instead of a clean one.
    # Baselines and the oracle condition ingest nothing, so there is no count to check.
    ingest_incomplete = bool(spec.get("ingest")) and (sessions_ingested is None
                                                      or sessions_ingested < n_sess)
    try:
        if recall_error is not None:   # failed direct recall: a failed row, not a memory-less answer
            raise recall_error
        if message is not None:
            msg, truncated = message, False
        else:
            msg, truncated = build_qa_message(rec, qa, spec["mode"], args.char_budget,
                                              agentic=spec.get("agentic", False))
        # THINK_PREFIX: Gemma 4's thinking switch (see GEMMA4_THINK_TOKEN); "" for every other
        # model. prompt_chars below stays the length of the question message itself.
        res = run_agent(args.framework, THINK_PREFIX + msg, args.agent_model, qa_sid, args.timeout,
                        agent=agent)
        pred = res.get("reply") or ""
        golds = golds_for(qa)
        em = float(exact_match(pred, golds)) if golds else 0.0
        f1 = token_f1(pred, golds) if golds else 0.0
        if args.no_judge or not res["ok"]:
            verdict = {"correct": None, "reason": "judge skipped (--no-judge)"}
        else:
            verdict = run_judge(qa["question"], golds, pred, qa.get("abstention", False),
                                jcfg, qa.get("metadata", {}).get("choices"))
    except Exception as e:  # never let one QA crash the pool
        return ({"condition": cond, "framework": args.framework, "source": src, "uid": rec["uid"],
                 "qa_id": qa["qa_id"], "question_type": qa.get("question_type"),
                 "question": qa["question"], "gold": golds_for(qa),
                 "abstention": qa.get("abstention", False), "prediction": "",
                 "ok": False, "truncated": False, "judge_correct": None,
                 "judge_reason": None, "em": 0.0, "f1": 0.0, "latency": 0.0,
                 "ingest_seconds": ingest_seconds, "sessions_ingested": sessions_ingested,
                 "sessions_total": n_sess, "ingest_incomplete": ingest_incomplete,
                 "session_id": qa_sid, "run_tag": args.run_tag,
                 "error": f"process_qa: {e}"},
                {"ok": False})
    # an OpenClaw 5.28 empty turn exits non-zero with nothing on stdout; keep its session file
    if args.save_transcripts and (res.get("stdout") or res.get("empty_turn_from_error")):
        # namespace by framework so multiple frameworks pointed at the same --out
        # don't overwrite each other's transcripts (uid__qa_id isn't unique across them).
        tdir = out_dir / "transcripts" / args.framework / cond
        tdir.mkdir(parents=True, exist_ok=True)
        fn = f"{rec['uid']}__{qa['qa_id']}".replace("/", "_")[:150] + ".json"
        (tdir / fn).write_text(res["stdout"])
        # session jsonl (OpenClaw-only; other frameworks just have stdout above)
        sf = Path.home() / ".openclaw" / "agents" / agent / "sessions" / f"{qa_sid}.jsonl"
        if sf.exists():
            sdir = tdir / "sessions"
            sdir.mkdir(parents=True, exist_ok=True)
            shutil.copy(sf, sdir / f"{qa_sid}.jsonl")
    row = {
        "condition": cond, "framework": args.framework, "source": src, "uid": rec["uid"],
        "qa_id": qa["qa_id"], "question_type": qa["question_type"],
        "question": qa["question"], "gold": golds, "abstention": qa.get("abstention", False),
        "prediction": pred, "ok": res["ok"], "truncated": truncated,
        "judge_correct": verdict.get("correct"), "judge_reason": verdict.get("reason"),
        "em": em, "f1": round(f1, 3), "latency": round(res["latency"], 2),
        "ingest_seconds": ingest_seconds,
        "sessions_ingested": sessions_ingested, "sessions_total": n_sess,
        "ingest_incomplete": ingest_incomplete,
        # Mem0 only: the session-split size this row's store was built with (see
        # ingest_direct)
        "ingest_split_chars": MEM0_SPLIT_CHARS if spec.get("ingest") == "direct" else None,
        "session_id": qa_sid, "run_tag": args.run_tag, "prompt_chars": len(msg),
        "tool_lockdown": not getattr(args, "no_tool_lockdown", False),
        "think_token": bool(THINK_PREFIX),
    }
    if getattr(args, "framework", "") == "hermes":
        # what hermes_lockdown() read back for this condition ([] in E0)
        row["hermes_offered_tools"] = getattr(args, "_hermes_offered", None)
    try:
        _reuse = reuse_store(spec, rec)
    except KeyError:
        _reuse = None
    if _reuse:
        row["store_reused_from"] = _reuse[0]   # instance key of the run that filled it
    if injected is not None:
        row["injected_items"] = len(injected)
        row["injected_chars"] = sum(len(m) for m in injected)
    if res.get("empty_turn_from_error"):
        row["empty_turn_from_error"] = True   # OpenClaw 5.28's error, recorded as 7.1-2's answer
    if res.get("timeout_reply"):
        row["timeout_reply"] = True   # OpenClaw's own --timeout: a failed row
    if not res["ok"]:
        row["error"] = res.get("error") or res.get("raw")
    # E1 regime: capture the agent-loop trace (turns, agent-issued retrievals,
    # tool success, token split) — the raw material for E4/E4b. E0 rows stay lean.
    if spec.get("regime") == "e1":
        if getattr(args, "framework", "") == "hermes":
            row["trace"] = hermes_trace_row(qa_sid)   # usage file + eval-home session log
            row["trace"]["offered_tools"] = getattr(args, "_hermes_offered", None)
        else:
            sf = Path.home() / ".openclaw" / "agents" / agent / "sessions" / f"{qa_sid}.jsonl"
            trace = parse_agent_trace(res.get("stdout") or "", sf)
            row["trace"] = trace.as_row()
            if res["ok"] and not trace.session_found:
                print(f"  [warn] {cond} {qa['qa_id']}: no session file at {sf}; trace is "
                      f"stdout-only (session_found=false), turns/retrievals not counted")
    elif getattr(args, "framework", "") == "openclaw":
        # E0 / baselines: one model call, no tools. Keep the evidence on the row (the
        # paper's E0 runs turned out to use shell/web tools in up to 56% of sessions).
        sf = Path.home() / ".openclaw" / "agents" / agent / "sessions" / f"{qa_sid}.jsonl"
        t = parse_agent_trace(res.get("stdout") or "", sf)
        row["tool_audit"] = {"n_turns": t.n_turns, "tool_call_count": t.tool_call_count,
                             "other_tool_calls": t.other_tool_calls,
                             "offered_tools": t.offered_tools,
                             "session_found": t.session_found}
    return row, res


def token_proxy_tag(tag, phase):
    """Attribute the memory backend's own LLM calls to an instance.

    A backend's extraction/consolidation LLM never passes through the agent framework, so
    its tokens appear in no agent trace and only wall-clock is left -- which is not
    comparable across hosts and cannot be priced. With memserver/token_proxy.py in front
    of the provider, this marks which instance the next calls belong to. No-op unless
    MC_TOKEN_PROXY is set, and failures are swallowed: metering must never break a run."""
    base = os.environ.get("MC_TOKEN_PROXY")
    if not base:
        return
    try:
        req = urllib.request.Request(
            base.rstrip("/") + "/mc/tag",
            data=json.dumps({"tag": tag, "phase": phase}).encode(),
            headers={"content-type": "application/json"}, method="POST")
        urllib.request.urlopen(req, timeout=5).read()
        token_proxy_tag.ok = getattr(token_proxy_tag, "ok", 0) + 1
    except Exception as e:
        # Swallowing the exception is right -- metering must never break a run -- but
        # swallowing it SILENTLY is not. A whole campaign once completed with every call
        # attributed to one stale tag, and the only symptom was a per-instance breakdown
        # that had a single row in it. Warn once per process, loudly enough to abort by
        # hand while the run is still cheap to restart.
        if not getattr(token_proxy_tag, "warned", False):
            token_proxy_tag.warned = True
            print(f"  [FAIL] token proxy tagging is not working ({e}).\n"
                  f"         MC_TOKEN_PROXY={base} — ingest tokens will all land under one\n"
                  f"         tag and per-instance attribution will be lost. Stop the run.")


REUSE_STORES = {}   # backend (spec["ingest"]) -> {uid: instance key of the run that filled it}


def load_reuse_stores(paths):
    """--reuse-stores FILE[,FILE]: row files of the OpenClaw E1 runs whose stores this run
    queries instead of ingesting again. Hermes reads the stores the OpenClaw runs built, so
    the two frameworks see identical memory contents and only the framework differs, and
    Hindsight's extraction is not paid twice. A row's session_id is
    mc-<cond>-i<i>-q<j>-<run_tag>; its instance key mc-<cond>-i<i>-<run_tag> names the store
    (bank-<key> for Hindsight banks and MemOS cubes, <key> with '-' -> '_' for Supermemory
    tags). Rows exist only for instances whose ingest completed. Mem0 (one user id, reset
    per instance) and MemGPT (workspace reset per instance) keep no per-instance store, so
    they re-ingest."""
    import collections
    import re
    pat = re.compile(r"^(mc-.+-i\d+)-q\d+-(r[0-9a-f]+)$")
    for fp in paths:
        votes, kind = collections.defaultdict(collections.Counter), None
        for line in open(fp):
            try:
                r = json.loads(line)
            except Exception:
                continue
            if not r.get("ok") or r.get("ingest_incomplete"):
                continue
            k = (CONDITIONS.get(r.get("condition")) or {}).get("ingest")
            kind = kind or k
            if k != kind:
                raise SystemExit(f"!! --reuse-stores {fp}: rows from more than one backend")
            m = pat.match(r.get("session_id") or "")
            if m:
                votes[r["uid"]][f"{m.group(1)}-{m.group(2)}"] += 1
        if kind not in ("hs", "memos", "sm"):
            raise SystemExit(f"!! --reuse-stores {fp}: backend {kind!r} keeps no per-instance "
                             f"store (only hindsight, memos, supermemory E1 files)")
        REUSE_STORES[kind] = {u: c.most_common(1)[0][0] for u, c in votes.items()}
        multi = sum(1 for c in votes.values() if len(c) > 1)
        print(f"[reuse] {fp}: {len(REUSE_STORES[kind])} instances -> their {kind} stores"
              + (f" ({multi} answered from two stores; the more-used one is kept)" if multi else ""))


def reuse_store(spec, rec):
    """(instance key, namespace) of the reused store for this instance, or None when the
    backend is not reused. KeyError when it is reused but this instance has no store; the
    callers then skip the instance (no rows) rather than ingest a fresh one, which would
    break the same-store matching."""
    kind = spec.get("ingest")
    if kind not in REUSE_STORES:
        return None
    sid = REUSE_STORES[kind][rec["uid"]]
    return sid, (sid.replace("-", "_") if kind == "sm" else f"bank-{sid}")


def do_instance_ingest(cond, spec, rec, sid, bank, args, reused=False):
    """Reset + ingest one instance's sessions for a memory condition. Mutates the
    shared backend store and the plugin's recall config (e.g. hindsight bankId),
    so instances MUST run one at a time. Returns (ingest_seconds, sessions_ingested).
    reused=True (--reuse-stores): `sid`/`bank` name the store another run already filled;
    point the framework at it, but neither reset nor ingest."""
    hermes = getattr(args, "framework", "") == "hermes"
    token_proxy_tag(rec.get("uid") or sid, f"ingest:{cond}")
    # supermemory-e1 tag: the plugin normalizes containerTag hyphens -> underscores
    # (verified via mc-diag: config "mc-x" is searched as "mc_x"). The harness ingests
    # directly (no normalization), so it must ingest into the SAME underscore form the
    # plugin will search, else plugin-search tag != ingest tag and recall is always empty.
    sm_tag = sid.replace("-", "_")
    # hindsight-e1: point the framework's recall at this instance's bank (OpenClaw: the
    # plugin's bankId; Hermes: its native provider's config.json)
    if spec.get("reset") == "bank":
        (set_hermes_hindsight(args, bank) if hermes else set_hindsight_bank(bank))
    if not args.no_mem_reset and not reused:
        rk = spec.get("reset")
        if rk == "http":
            mem_reset(args.mem_base_url, args.mem_user_id)
        elif rk == "me-files":
            me_reset(args.me_workspace)
        elif rk == "sm":
            # Per-instance tag (sm_tag), NOT the shared "mc": resetting "mc" prefix-raced
            # the just-ingested docs (and scanned all leftover mc-* tags), leaving QA
            # to search an empty namespace. Mirrors E0's isolate=tag path.
            supermemory_reset(args.sm_base_url, args.sm_api_key, tag=sm_tag)
    # memos-e1: a fresh per-instance cube is isolation enough (no destructive reset),
    # but the plugin's native tool must be pointed at it — always, even --no-mem-reset.
    if spec.get("reset") == "memos-cube":
        (set_hermes_memos(args, bank) if hermes else set_memos_cube(args, bank))
    # supermemory-e1: point the framework's memory search at the SAME per-instance tag
    # (sm_tag) the harness ingested into, else the agent searches an empty namespace.
    # OpenClaw uses the plugin config; Hermes uses its native provider (env + json).
    if spec.get("regime") == "e1" and spec.get("ingest") == "sm":
        if getattr(args, "framework", "") == "hermes":
            set_hermes_supermemory(args, sm_tag)
        else:
            set_supermemory_tag(args, tag=sm_tag)
    # mem0-e1 under Hermes: point Hermes's native mem0 provider at the self-hosted
    # server + this instance's user_id (OpenClaw uses the plugin, set up separately).
    if (spec.get("regime") == "e1" and spec.get("ingest") == "direct"
            and getattr(args, "framework", "") == "hermes"):
        set_hermes_mem0(args, args.mem_user_id)
    if reused:
        # The OpenClaw run's rows for this instance exist only because its ingest was
        # complete (incomplete ingests write no rows), so every session is in the store.
        token_proxy_tag(rec.get("uid") or sid, f"post-ingest:{cond}")
        print(f"[{cond}/{rec['source']}] reusing store {sid} for {rec['uid']} (no ingest)")
        return None, len(rec["sessions"])
    t_ing = time.time()
    ing = spec["ingest"]
    if ing == "direct":
        ning = ingest_direct(rec, args.mem_base_url, args.mem_user_id, timeout=args.mem_ingest_timeout)
    elif ing == "sm":
        # Ingest into the per-instance tag (sid) — the shared "mc" tag left QA empty
        # (see reset note above). sid matches what set_supermemory_tag pointed the
        # plugin at, so the agent's supermemory-search hits the data it just ingested.
        ning, _ = ingest_supermemory(rec, args.sm_base_url, args.sm_api_key, tag=sm_tag)
        supermemory_wait_ready(args.sm_base_url, args.sm_api_key, tag=sm_tag)  # wait out async indexing before QA
    elif ing == "memos":                       # E1 memos: ingest to this instance's cube
        ning = ingest_memos(rec, args.memos_base_url, bank)
    elif ing == "me":
        ning = ingest_memengine(rec, args.me_workspace)
    elif ing == "hs":
        if not hs_daemon_up(args.hs_base_url):
            # No fallback: the old agent-replay path stores through autoRetain, which E1
            # turns off, so it ingested nothing and the run went on answering from an
            # empty bank with every row marked ok.
            raise SystemExit(f"!! hindsight daemon down at {args.hs_base_url} while ingesting "
                             f"{rec['uid']}; stopping. Restart the pool, then re-run with --resume "
                             f"(rows already written are kept).")
        ning = ingest_hindsight(rec, bank, args.hs_base_url)
    else:
        ning = ingest(rec, args.agent_model, sid, args.timeout, agent=args.agent)
    ingest_seconds = round(time.time() - t_ing, 1)
    # Close the attribution window: calls after this point are query-side, and a backend
    # that consolidates asynchronously would otherwise keep billing into this instance.
    token_proxy_tag(rec.get("uid") or sid, f"post-ingest:{cond}")
    print(f"[{cond}/{rec['source']}] ingested {ning} sessions for {rec['uid']} in {ingest_seconds}s")
    # Return the session count too. Every E1 condition routes through this function, and
    # its caller used to drop the count -- so `ingest_incomplete` (which needs
    # sessions_ingested to compare against) could never fire for a multi-turn cell. A
    # silently dropped session there would have been invisible, which is the same shape as
    # the silent integration defects listed in the paper's supplement.
    return ingest_seconds, ning


def _neutralize_ws(ws, e1=False):
    """Mirror setup_eval_agent.sh's neutralization so a worker agent is a lean,
    direct question-answerer (no persona/bootstrap).

    E0 (e1=False): tool-AVERSE — the harness injects memory, the agent just answers.
    E1 (e1=True):  tool-ENABLED — the agent MUST drive its own memory tools, so the
    'do not use tools' line is replaced with one telling it to search first.
    Otherwise the model reports 'I don't have any memory tools available' and never
    retrieves (retrieval_call_count stays 0)."""
    md = Path(ws)
    md.mkdir(parents=True, exist_ok=True)
    if e1:
        (md / "AGENTS.md").write_text(
            "# Agent\nYou are a question-answering assistant with long-term memory "
            "tools. Before answering, ALWAYS use your memory/search tools to look up "
            "information relevant to the question (retrieve more than once if needed), "
            "then answer directly and concisely. Do not greet or role-play.\n")
    else:
        (md / "AGENTS.md").write_text(
            "# Agent\nYou are a question-answering assistant. Answer the user's "
            "question directly and concisely. Do not greet, role-play, run "
            "setup/bootstrap workflows, or use tools unless the question cannot be "
            "answered otherwise.\n")
    blanks = ["SOUL.md", "IDENTITY.md", "USER.md", "HEARTBEAT.md"]
    if not e1:
        blanks.append("TOOLS.md")   # E0: strip tool docs too; E1: keep them so the agent sees its tools
    for fn in blanks:
        (md / fn).write_text("")
    try:
        (md / "BOOTSTRAP.md").unlink()
    except FileNotFoundError:
        pass


# Defensive: these show up in the request's plugin inventory (bundled file-transfer and
# ollama plugins), not in the compiled tool list sent to the model; denied anyway. E1
# agents therefore see their memory tools + session_status (the one tool "minimal" keeps,
# no data behind it) -- identical for every E1 system.
LOCKDOWN_DENY = ("file_fetch", "dir_list", "dir_fetch", "file_write", "node_inference")
# E0 agents additionally lose session_status: E0 is one model call with no tools (with it,
# 1 of 3 pilot answers spent a second turn on it). OpenClaw's empty-toolset guard fires
# only for explicit `allow` lists, not for a profile, so a zero-tool run goes text-only.
E0_EXTRA_DENY = ("session_status",)
# Per-plugin tools withheld in E1 although the plugin registers them: memory-engine's
# backup/admin tools take file paths (memory_import reads any JSON file, memory_export /
# memory_dashboard / memory_migrate write files, memory_quality rewrites the whole store),
# i.e. a route to data outside the memory system, which is what the lockdown closes. The
# 15 memory operations (core, archival, graph, episode, reflect, dedup/consolidate) stay.
PLUGIN_TOOL_DENY = {
    "memory-engine": ("memory_export", "memory_import", "memory_migrate",
                      "memory_dashboard", "memory_quality"),
}


def set_agent_tool_policy(agent_ids, plugin_id=None, off=False):
    """Tool lockdown. An answering agent may call only its memory system's tools:
    profile "minimal" (OpenClaw's smallest base set, `session_status` only) plus, in E1,
    the active memory plugin by id (a plugin id in an allowlist admits exactly that
    plugin's tools). E0 and the baselines get no plugin, i.e. nothing that reaches data.

    Without this the agents kept OpenClaw's default "coding" tools (shell, file read,
    web search, other sessions' history) and used them whenever memory came back empty:
    56% of no-history and 21% of Mem0 E0 sessions, grepping other sessions' transcripts
    and searching the repo for evaluation data. Set per condition, because the same
    agent ids serve E0 and E1 conditions. Stops the run if the policy does not read back."""
    policy = {"profile": "minimal"}
    if plugin_id:
        policy["alsoAllow"] = [plugin_id]
    # deny wins over profile and alsoAllow
    policy["deny"] = (list(LOCKDOWN_DENY) + ([] if plugin_id else list(E0_EXTRA_DENY))
                      + list(PLUGIN_TOOL_DENY.get(plugin_id, ())))
    if off:
        # --no-tool-lockdown (ablation only): the pre-lockdown setup, OpenClaw's full
        # default toolset. Rows are marked tool_lockdown=false.
        policy = {}
        print("  [tools] LOCKDOWN OFF (--no-tool-lockdown, ablation only): the agent gets "
              "OpenClaw's full default toolset")
    cfg_fp = Path.home() / ".openclaw" / "openclaw.json"
    agents = json.loads(cfg_fp.read_text()).get("agents", {}).get("list", [])
    index = {a.get("id"): i for i, a in enumerate(agents)}
    errors = []
    for aid in agent_ids:
        if aid not in index:
            errors.append(f"agent {aid!r} is not in agents.list")
            continue
        path = f"agents.list[{index[aid]}].tools"
        r = subprocess.run(["openclaw", "config", "set", path, json.dumps(policy),
                            "--strict-json", "--replace"], capture_output=True, text=True)
        errors += [f"{aid}: {l.strip()}" for l in (r.stdout + r.stderr).splitlines()
                   if l.strip().startswith("Error:")]
    agents = json.loads(cfg_fp.read_text()).get("agents", {}).get("list", [])
    got = {a.get("id"): a.get("tools") for a in agents}
    wrong = [aid for aid in agent_ids if got.get(aid) != policy]
    if wrong or errors:
        raise SystemExit("!! tool lockdown failed, no rows written:\n" +
                         "\n".join(f"   {aid}: tools reads back as {got.get(aid)!r}, wanted "
                                   f"{policy!r}" for aid in wrong) +
                         ("\n   openclaw said:\n" + "\n".join(f"     {e}" for e in errors)
                          if errors else ""))
    print(f"[tools] {', '.join(agent_ids)}: {policy}")


def ensure_e1_agent(base_agent, model):
    """Create/refresh a tool-ENABLING agent `<base>-e1` for NON-workspace E1
    conditions (mem0-e1, hindsight-e1, supermemory-e1, memos-e1). Those answer on the
    shared eval agent, but the default `mc-eval` is tool-AVERSE (built for clean E0),
    so it never calls the memory tool. This clone gets the E1 posture. Returns its id."""
    aid = f"{base_agent}-e1"
    ws = str(Path.home() / ".openclaw" / f"{aid}-workspace")
    listing = subprocess.run(["openclaw", "agents", "list"], capture_output=True, text=True).stdout
    if not re.search(rf"\b{re.escape(aid)}\b", listing):
        subprocess.run(["openclaw", "agents", "add", aid, "--workspace", ws,
                        "--model", model, "--non-interactive", "--json"],
                       capture_output=True, text=True)
    _neutralize_ws(ws, e1=True)
    print(f"[e1] answering on tool-enabling agent: {aid}")
    return aid


def ensure_worker_agents(base_agent, n, model, e1=False):
    """Create n isolated worker agents (base_agent-w0..-w{n-1}), each with its own
    workspace, cloning base_agent's clean setup. Used for workspace-isolated
    memory conditions (memgpt) so instances run in parallel without sharing memory.
    Idempotent: existing agents are reused (workspace re-neutralized). Returns
    [(agent_id, workspace), ...]."""
    listing = subprocess.run(["openclaw", "agents", "list"],
                             capture_output=True, text=True).stdout
    slots = []
    for k in range(n):
        aid = f"{base_agent}-w{k}"
        ws = str(Path.home() / ".openclaw" / f"{aid}-workspace")
        if not re.search(rf"\b{re.escape(aid)}\b", listing):
            subprocess.run(["openclaw", "agents", "add", aid, "--workspace", ws,
                            "--model", model, "--non-interactive", "--json"],
                           capture_output=True, text=True)
        _neutralize_ws(ws, e1=e1)
        slots.append((aid, ws))
    print(f"[isolate] using {len(slots)} worker agents: {base_agent}-w0..-w{n-1}")
    return slots


# ---------------------------------------------------------------------------
# E16: matched tool (<sys>-e1m). The harness serves mc-matched-recall's search_memory.
# ---------------------------------------------------------------------------
MATCHED_PLUGIN = "mc-matched-recall"
MATCHED_TOOL = "search_memory"
MATCHED_PLUGIN_DIR = HERE.parent / "mem_sys" / MATCHED_PLUGIN


def render_memory_block(memories):
    """The single-turn MEMORIES block (build_mem_inject_message's middle part), returned
    as the matched tool's result, so a multi-turn agent reads its memory in the same form
    a single-turn prompt shows it. Empty recall: the single-turn prompt has no block at
    all; the tool says so in the words the native plugins use."""
    if not memories:
        return "No relevant memories found."
    mem = "\n".join(f"- {m}" for m in memories)
    return f"=== MEMORIES ===\n{mem}\n=== END MEMORIES ==="


def matched_recall_items(ctx, query, args):
    """One single-turn recall for the instance in `ctx` with the agent's `query`: the same
    function and settings the single-turn (E0) path of that backend uses. Raises
    RecallFailed (or RuntimeError for MemGPT) on a backend error."""
    kind, ns = ctx["kind"], ctx["ns"]
    if kind == "direct":     # Mem0: as the isolate=user single-turn path
        return mem0_search(args.mem_base_url, query, ns, args.mem_recall_limit,
                           args.mem_recall_threshold, strict=True)
    if kind == "sm":         # Supermemory: as the isolate=tag path
        return supermemory_search(args.sm_base_url, args.sm_api_key, query, ns,
                                  args.mem_recall_limit, args.sm_recall_threshold, strict=True)
    if kind == "memos":      # MemOS: as the isolate=cube path
        return memos_search(args.memos_base_url, ns, query, limit=args.mem_recall_limit,
                            strict=True)
    if kind == "hs":         # Hindsight: as the isolate=bank path (HS_RECALL_MAX_TOKENS)
        return hindsight_recall(args.hs_base_url, ns, query, strict=True)
    if kind == "me":         # MemGPT: as memgpt-e0 (memory-engine's own search)
        return memengine_search(ns, query, args.mem_recall_limit)
    raise RecallFailed(f"matched tool: no recall for backend {kind!r}")


class MatchedRecall:
    """HTTP endpoint behind mc-matched-recall's search_memory, for ONE instance at a time.

    POST /recall {query, session_id, tool_call_id} -> {text, n_items, items_chars}.
    The instance being served is set with activate() after its store is ready and cleared
    with deactivate() once all its questions are answered. A call whose session id
    belongs to another instance (or arrives between instances) gets an error, which the
    agent sees as a failed tool call and the row's tool-success rate records. Every call
    is appended to <out>/matched_calls/<cond>.jsonl (not *.jsonl in <out>, which the
    summary would read as rows) and summed per session id for the row."""

    def __init__(self, args, out_dir):
        import http.server
        self.args = args
        self.lock = threading.Lock()
        self.ctx = None
        self.stats = {}
        self.log_dir = Path(out_dir) / "matched_calls"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        owner = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):      # quiet: every call goes to the jsonl log
                pass

            def _send(self, code, obj):
                body = json.dumps(obj, ensure_ascii=False).encode()
                self.send_response(code)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path.rstrip("/") == "/health":
                    with owner.lock:
                        c = owner.ctx
                    self._send(200, {"ok": True, "cond": c and c["cond"], "uid": c and c["uid"]})
                else:
                    self._send(404, {"error": "unknown path"})

            def do_POST(self):
                if self.path.rstrip("/") != "/recall":
                    self._send(404, {"error": "unknown path"})
                    return
                try:
                    n = int(self.headers.get("content-length") or 0)
                    body = json.loads(self.rfile.read(n) or b"{}")
                except Exception as e:
                    self._send(400, {"error": f"bad request: {e}"})
                    return
                code, reply = owner.handle(body)
                self._send(code, reply)

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", args.matched_port), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def activate(self, ctx):
        with self.lock:
            self.ctx = dict(ctx)

    def deactivate(self):
        with self.lock:
            self.ctx = None

    def handle(self, body):
        q = str(body.get("query") or "").strip()
        sid = body.get("session_id")
        with self.lock:
            ctx = self.ctx
        entry = {"ts": round(time.time(), 3), "session_id": sid,
                 "tool_call_id": body.get("tool_call_id"), "query": q,
                 "cond": ctx and ctx["cond"], "uid": ctx and ctx["uid"], "inst": ctx and ctx["i"]}
        err, items, code, t0 = None, [], 200, time.time()
        if ctx is None:
            err, code = "no instance is being served (call arrived between instances)", 409
        elif sid and not (sid.startswith(f"mc-{ctx['cond']}-i{ctx['i']}-q")
                          and sid.endswith(f"-{ctx['run_tag']}")):
            err, code = (f"session {sid} is not a question of the instance being served "
                         f"({ctx['uid']})"), 409
        elif not q:
            err, code = "empty query", 400
        else:
            try:
                items = matched_recall_items(ctx, q, self.args)
            except Exception as e:      # RecallFailed, MemGPT RuntimeError: a failed tool call
                err, code = f"{type(e).__name__}: {e}", 502
        text = render_memory_block(items) if err is None else ""
        entry.update({"n_items": len(items), "items_chars": sum(len(m) for m in items),
                      "text_chars": len(text), "latency_s": round(time.time() - t0, 3),
                      "error": err})
        with self.lock:
            with open(self.log_dir / f"{entry['cond'] or 'none'}.jsonl", "a") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            st = self.stats.setdefault(sid, {"calls": 0, "failed": 0, "queries": [],
                                             "items_per_call": [], "items_chars_per_call": []})
            st["calls"] += 1
            st["failed"] += err is not None
            st["queries"].append(q)
            st["items_per_call"].append(len(items))
            st["items_chars_per_call"].append(entry["items_chars"])
        return code, ({"error": err} if err else
                      {"text": text, "n_items": len(items), "items_chars": entry["items_chars"]})

    def pop_stats(self, sid):
        """This question's calls, or a zero record (the agent never searched, or the
        plugin could not send its session id; see unattributed())."""
        with self.lock:
            return self.stats.pop(sid, None) or {"calls": 0, "failed": 0, "queries": [],
                                                 "items_per_call": [],
                                                 "items_chars_per_call": []}

    def unattributed(self):
        with self.lock:
            st = self.stats.pop(None, None)
        return st["calls"] if st else 0


_MATCHED = None   # one endpoint per process, shared by every <sys>-e1m condition


def matched_setup(cond, args, out_dir):
    """Start (once) the endpoint, point the plugin at it, and check the plugin is
    installed and enabled. Stops the run otherwise: with no tool, every answer would be a
    floor answer marked ok."""
    global _MATCHED
    if _MATCHED is None:
        _MATCHED = MatchedRecall(args, out_dir)
        # The agent runs as `openclaw agent --local`, a child of this process: it inherits
        # this, as the Supermemory plugin inherits SUPERMEMORY_BASE_URL.
        os.environ["MC_MATCHED_RECALL_URL"] = _MATCHED.url
        with urllib.request.urlopen(_MATCHED.url + "/health", timeout=10) as r:
            if not json.load(r).get("ok"):
                raise SystemExit(f"!! matched-tool endpoint {_MATCHED.url} did not answer")
    cfg = json.loads((Path.home() / ".openclaw" / "openclaw.json").read_text())
    entry = (cfg.get("plugins", {}).get("entries", {}) or {}).get(MATCHED_PLUGIN) or {}
    if entry.get("enabled") is not True:
        raise SystemExit(f"!! {MATCHED_PLUGIN} is not installed/enabled on this host "
                         f"(plugins.entries reads {entry or 'nothing'}). Install it once:\n"
                         f"   openclaw plugins install {MATCHED_PLUGIN_DIR} --link\n"
                         f"   then re-run (the harness enables it per condition).")
    print(f"[e1m] {cond}: tool {MATCHED_TOOL} served at {_MATCHED.url} "
          f"(calls -> {_MATCHED.log_dir / (cond + '.jsonl')})")
    return _MATCHED


def matched_prepare_instance(cond, spec, rec, i, args, reuse):
    """Make instance i's store ready and return (ctx, ingest_seconds, sessions_ingested).
    Reused stores (Supermemory tag, MemOS cube, Hindsight bank) are read as they are; Mem0
    and MemGPT reset and ingest the way their other cells do. Writes no OpenClaw config:
    the native plugins stay disabled, the harness serves the recall."""
    kind = spec["ingest"]
    key = inst_key(cond, i, args.run_tag)
    token_proxy_tag(rec.get("uid") or key, f"ingest:{cond}")
    ning, isec = len(rec["sessions"]), None
    if reuse:
        ns = reuse[1]
        print(f"[{cond}/{rec['source']}] reusing store {ns} for {rec['uid']}")
    else:
        t = time.time()
        if kind == "direct":
            ns = args.mem_user_id
            if not args.no_mem_reset:
                mem_reset(args.mem_base_url, ns)
            ning = ingest_direct(rec, args.mem_base_url, ns, timeout=args.mem_ingest_timeout)
        elif kind == "me":
            ns = args.matched_me_workspace
            if not args.no_mem_reset:
                me_reset(ns)
            ning = ingest_memengine(rec, ns)
        elif kind == "sm":
            ns = key
            if not args.no_mem_reset:
                supermemory_reset(args.sm_base_url, args.sm_api_key, ns)
            ning, _ = ingest_supermemory(rec, args.sm_base_url, args.sm_api_key, ns)
            supermemory_wait_ready(args.sm_base_url, args.sm_api_key, tag=ns)
        elif kind == "memos":
            ns = key
            ning = ingest_memos(rec, args.memos_base_url, ns)
        elif kind == "hs":
            ns = f"bank-{key}"
            if not hs_daemon_up(args.hs_base_url):
                raise SystemExit(f"!! hindsight daemon down at {args.hs_base_url}; stopping. "
                                 f"Restart it, then re-run with --resume.")
            ning = ingest_hindsight(rec, ns, args.hs_base_url)
            hindsight_wait_ready(args.hs_base_url, ns, timeout=args.hs_consolidation_timeout)
        else:
            raise SystemExit(f"{cond}: matched tool has no ingest for backend {kind!r}")
        isec = round(time.time() - t, 1)
        print(f"[{cond}/{rec['source']}] ingested {ning} sessions for {rec['uid']} in {isec}s")
    token_proxy_tag(rec.get("uid") or key, f"post-ingest:{cond}")
    ctx = {"cond": cond, "i": i, "uid": rec["uid"], "run_tag": args.run_tag,
           "kind": kind, "ns": ns}
    return ctx, isec, ning


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", default="baseline-fullcontext,baseline-nohistory")
    ap.add_argument("--sample", default=str(SAMPLE))
    ap.add_argument("--max-qa", type=int, default=3, help="max QA per instance (pilot cap)")
    ap.add_argument("--all-qa", action="store_true", help="run ALL QA per instance (ignore --max-qa)")
    ap.add_argument("--no-judge", action="store_true",
                    help="skip the LLM judge during the run (compute EM/F1 only); judge later with --rejudge")
    ap.add_argument("--save-transcripts", dest="save_transcripts", action="store_true", default=True,
                    help="save each agent call's full stdout + session jsonl under "
                         "results/transcripts/<cond>/ (default ON — every run is audited; "
                         "also required for E1 token-field verification). Redundant now but "
                         "kept so existing scripts still work.")
    ap.add_argument("--no-save-transcripts", dest="save_transcripts", action="store_false",
                    help="disable transcript saving (not recommended; you lose the E1 session "
                         "jsonl needed to verify token accounting)")
    ap.add_argument("--summary-name", default="summary.md",
                    help="filename for the aggregated summary (e.g. result_all.md)")
    ap.add_argument("--agent", default="mc-eval",
                    help="OpenClaw agent id to run on (use the clean eval agent)")
    ap.add_argument("--agent-model", default="deepseek/deepseek-v4-pro")
    ap.add_argument("--framework", default="openclaw",
                    choices=["openclaw", "hermes", "jiuwen"],
                    help="agent framework that answers each prompt (the E0 seam). "
                         "openclaw is native; hermes/jiuwen need HERMES_CMD/JIUWEN_CMD "
                         "env command templates (see frameworks.py). Memory recall is "
                         "harness-side HTTP either way, so E0 is framework-agnostic.")
    ap.add_argument("--judge-model", default=None,
                    help="override judge model (else each provider's default)")
    ap.add_argument("--judge-provider", default="anthropic",
                    choices=["anthropic", "deepseek", "openai", "chatgpt", "openrouter"],
                    help="judge backend: anthropic / deepseek / openai(chatgpt) / openrouter. "
                         "Keys: ANTHROPIC_API_KEY / DEEPSEEK_API_KEY / OPENAI_API_KEY / OPENROUTER_API_KEY. "
                         "openrouter judge model via --judge-model or OR_JUDGE_MODEL (default deepseek/deepseek-chat)")
    ap.add_argument("--rejudge", action="store_true",
                    help="re-score saved results/*.jsonl with the judge; run NO agents")
    ap.add_argument("--only-missing", action="store_true",
                    help="with --rejudge: judge only rows with no usable verdict (judge error, "
                         "unparsed reply, or the pre-6-Dec parser's made-up False on a cut-off "
                         "reply); keep every other verdict. Use after a full --rejudge pass "
                         "with the same judge")
    ap.add_argument("--workers", type=int, default=32,
                    help="parallel agent/judge calls. Baselines: all QA run concurrently. "
                         "Memory conditions: per-instance reset+ingest stay sequential "
                         "(backend-state-safe), but each instance's QA run concurrently. "
                         "Bounded by DeepSeek rate limits, not local CPU.")
    ap.add_argument("--char-budget", type=int, default=120_000,
                    help="full-context history char cap (the paper's setting). A prompt whose "
                         "multi-byte text still exceeds the Linux single-argument limit (128 KB "
                         "of bytes) is trimmed further at the same end and marked truncated.")
    ap.add_argument("--mem-base-url", default="http://127.0.0.1:8420",
                    help="memory server URL for per-instance reset (mem0)")
    ap.add_argument("--mem-user-id", default="openclaw",
                    help="memory user_id (must match the plugin config)")
    ap.add_argument("--mem-pool-urls", default="",
                    help="comma-separated mem0 server URLs for instance-parallel mem0 "
                         "(condition has isolate=user). Each URL = one parallel worker, one "
                         "instance at a time per server. Start the pool with "
                         "memserver/run_mem0_pool.sh N; set --workers to N.")
    ap.add_argument("--qa-workers", type=int, default=4,
                    help="for instance-parallel mem0 (isolate=user): parallel QA WITHIN an "
                         "instance after ingest (recall is read-only). Total concurrency = "
                         "pool servers x qa-workers, so keep it modest for DeepSeek limits.")
    ap.add_argument("--mem-recall-limit", type=int, default=5,
                    help="direct-recall: top-k memories to retrieve (matches plugin recallLimit)")
    ap.add_argument("--mem-recall-threshold", type=float, default=0.4,
                    help="direct-recall: keep memories with score >= this (matches plugin)")
    ap.add_argument("--mem-ingest-timeout", type=int, default=600,
                    help="mem0 per-session ingest timeout (s); raise for large membench sessions "
                         "whose extraction exceeds the default (was 180 -> timed out)")
    ap.add_argument("--hs-consolidation-timeout", type=int, default=1800,
                    help="hindsight: max seconds to wait for a bank's async consolidation before "
                         "QA. Large documents (membench ~2500 memories) need much more than the "
                         "900s default; raise to guarantee full consolidation (at the cost of a "
                         "long serial wait per big instance).")
    ap.add_argument("--no-mem-reset", action="store_true",
                    help="skip per-instance memory reset (allows cross-instance leakage)")
    ap.add_argument("--mem0-split-chars", type=int, default=30000,
                    help="Mem0 direct ingest: split sessions longer than this into pieces of "
                         "this size (0 = one add() per session, the pre-22-Nov behaviour)")
    ap.add_argument("--no-mem0-guard", action="store_true",
                    help="turn off the Mem0 guard: after each instance's ingest, "
                         "and again after its questions, search a sample of the stored memories "
                         "by their exact text and restart a local server that misses one. Only "
                         "to reproduce runs from before 13 Dec 2026.")
    ap.add_argument("--mem0-guard-sample", type=int, default=20,
                    help="Mem0 guard: memories checked per instance (spread over the store)")
    ap.add_argument("--hs-recall-max-tokens", type=int, default=1024,
                    help="single-turn Hindsight recall token limit (multi-turn tool default)")
    ap.add_argument("--hs-base-url", default="http://127.0.0.1:9100",
                    help="hindsight daemon URL for direct ingestion (use 127.0.0.1, not localhost)")
    ap.add_argument("--hs-pool-urls", default="",
                    help="comma-separated hindsight daemon URLs for instance-parallel hindsight "
                         "(isolate=bank). Each URL = one parallel worker. Start with "
                         "memserver/run_hindsight_pool.sh N; set --workers to N.")
    ap.add_argument("--me-workspace",
                    default=os.path.expanduser("~/.openclaw/mc-eval-workspace"),
                    help="workspace dir for memory-engine (must match the mc-eval agent)")
    ap.add_argument("--sm-base-url", default="http://127.0.0.1:8787",
                    help="self-hosted supermemory API URL")
    ap.add_argument("--sm-api-key", default="local-dev-token",
                    help="supermemory bearer token (SUPERMEMORY_API_KEY)")
    ap.add_argument("--sm-recall-threshold", type=float, default=0.3,
                    help="supermemory direct-recall: keep /v3/search results with score >= this")
    ap.add_argument("--memos-base-url", default="http://127.0.0.1:8001",
                    help="self-hosted MemOS server URL for instance-parallel memos "
                         "(isolate=cube). Direct ingest/recall to /product/add and "
                         "/product/search; one server, per-instance mem_cube_id.")
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--out", default=str(HERE / "results"))
    ap.add_argument("--resume", action="store_true",
                    help="keep existing ok rows in results/<cond>.jsonl and only (re)run the "
                         "missing/failed QA — lets you continue a crashed/partial run without redoing it")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--run-tag", default=None,
                    help="suffix for this run's session ids and backend namespaces "
                         "(default: random, printed at start). Recorded on every row.")
    ap.add_argument("--no-tool-lockdown", action="store_true",
                    help="ABLATION ONLY: give the answering agent OpenClaw's full default toolset "
                         "(shell, files, web, other sessions), as before the lockdown. Rows are "
                         "marked tool_lockdown=false; never use for main-table cells.")
    ap.add_argument("--allow-concurrent", action="store_true",
                    help="start even if another harness process holds ~/.mc-harness.lock. "
                         "Only safe when the runs share no OpenClaw config, agent or backend.")
    ap.add_argument("--reuse-stores", default="",
                    help="comma-separated OpenClaw E1 row files (e.g. results/rev1-e1/"
                         "hindsight-e1.jsonl). For those backends (hindsight, memos, "
                         "supermemory), every instance queries the store that run filled, in "
                         "E0 and E1, instead of resetting and ingesting; instances without a "
                         "store are skipped. Rows record ingest_seconds=null.")
    ap.add_argument("--thinking", choices=["off", "minimal", "low", "medium", "high"],
                    default=None,
                    help="OpenClaw thinking level for every agent call (openclaw agent --thinking). "
                         "Unset = OpenClaw's per-model default, which gave DeepSeek V4 Flash "
                         "'high' in every cell of the paper. Pass --thinking high for any other "
                         "backbone so all backbones answer at the same level.")
    ap.add_argument("--no-think-token", action="store_true",
                    help="don't start Gemma 4 QA messages with its <|think|> thinking switch "
                         "(only to reproduce the pre-2-Dec Gemma cells; see GEMMA4_THINK_TOKEN)")
    ap.add_argument("--matched-port", type=int, default=0,
                    help="<sys>-e1m (E16): local port of the endpoint behind mc-matched-recall's "
                         "search_memory tool (0 = any free port; the agent gets the URL through "
                         "MC_MATCHED_RECALL_URL)")
    ap.add_argument("--matched-me-workspace",
                    default=os.path.expanduser("~/.openclaw/mc-e1m-me-store"),
                    help="memgpt-e1m (E16): directory of the memory-engine store the harness "
                         "searches (reset and re-ingested per instance; not an agent workspace)")
    args = ap.parse_args()
    global HS_RECALL_MAX_TOKENS, MEM0_SPLIT_CHARS, OPENCLAW_THINKING, THINK_PREFIX
    global MEM0_GUARD, MEM0_GUARD_SAMPLE, MEM0_GUARD_LOG
    HS_RECALL_MAX_TOKENS = args.hs_recall_max_tokens
    MEM0_SPLIT_CHARS = args.mem0_split_chars
    MEM0_GUARD = not args.no_mem0_guard
    MEM0_GUARD_SAMPLE = max(1, args.mem0_guard_sample)
    OPENCLAW_THINKING = args.thinking
    if args.thinking and args.framework != "openclaw":
        raise SystemExit("--thinking is wired for --framework openclaw only")
    if (args.thinking and args.thinking != "off" and not args.no_think_token
            and (args.agent_model or "").lower().rsplit("/", 1)[-1].startswith("gemma-4")):
        THINK_PREFIX = GEMMA4_THINK_TOKEN
        print(f"[thinking] {args.agent_model} at {args.thinking}: QA messages start with "
              f"{GEMMA4_THINK_TOKEN} (Gemma 4's thinking switch)", flush=True)
    if args.reuse_stores:
        load_reuse_stores([p.strip() for p in args.reuse_stores.split(",") if p.strip()])
    if not args.run_tag:
        args.run_tag = "r" + secrets.token_hex(3)
    if not re.fullmatch(r"[A-Za-z0-9]+", args.run_tag):
        # it ends up in session file names and backend namespaces (supermemory rewrites
        # hyphens in tags), so keep it to one plain token
        raise SystemExit(f"--run-tag must be alphanumeric, got {args.run_tag!r}")

    # Fail now, not once per question. A missing provider key produces an AGENT-FAIL on
    # every QA while the run proceeds normally to the end -- hundreds of rows of zeros
    # that look like a memory system with nothing to say. The key is the one prerequisite
    # whose absence is invisible in the output, so check it before spending anything.
    # --rejudge re-scores rows that already exist and makes no agent call at all, so the
    # answering model's key is irrelevant there; requiring it would block re-judging a
    # completed run whose backbone key has since been rotated.
    if not args.dry_run and not args.rejudge:
        prov = (args.agent_model or "").split("/")[0].lower()
        need = {"openrouter": "OPENROUTER_API_KEY", "deepseek": "DEEPSEEK_API_KEY",
                "anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}.get(prov)
        if need and not os.environ.get(need):
            raise SystemExit(
                f"!! {need} is not set, but --agent-model is {args.agent_model!r}.\n"
                f"   Every question would come back AGENT-FAIL and the run would finish\n"
                f"   looking clean. Load it first:   set -a; . ./.env; set +a")

    # The supermemory OpenClaw plugin reads SUPERMEMORY_BASE_URL from its process
    # env at load to point the self-hosted server (its config path only carries the
    # containerTag). openclaw agent subprocesses inherit os.environ, so seed it from
    # --sm-base-url here — otherwise the plugin silently falls back to the cloud API
    # and every E1 recall returns an unrelated corpus / nothing (f1≈0).
    if args.sm_base_url:
        os.environ["SUPERMEMORY_BASE_URL"] = args.sm_base_url

    # Hermes E1: each QA writes its token usage to HERMES_USAGE_DIR/<sid>.usage.json
    # (run_hermes picks this up). Per-QA files avoid the concurrency race a single
    # shared usage path would have; the trace parser reads them afterwards.
    if args.framework == "hermes":
        os.environ.setdefault("HERMES_USAGE_DIR", str(Path(args.out) / "hermes_usage"))

    jcfg = build_judge_cfg(args)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    MEM0_GUARD_LOG = out_dir / "mem0_guard.jsonl"

    if args.only_missing and not args.rejudge:
        raise SystemExit("!! --only-missing only applies with --rejudge")
    if args.rejudge:
        rejudge_all(out_dir, jcfg, args.summary_name, workers=args.workers,
                    only_missing=args.only_missing)
        return

    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    for c in conditions:
        if c not in CONDITIONS:
            raise SystemExit(f"unknown condition: {c} (have {list(CONDITIONS)})")
        if CONDITIONS[c].get("matched_tool") and args.framework != "openclaw":
            raise SystemExit(f"{c}: the matched tool (E16) is an OpenClaw plugin; use "
                             f"--framework openclaw")

    records = [json.loads(l) for l in open(args.sample)]

    qa_of = lambda r: r["qa"] if args.all_qa else r["qa"][:args.max_qa]

    # --- dry-run: render prompts only; no API, no parallelism ---
    if args.dry_run:
        for cond in conditions:
            spec = CONDITIONS[cond]
            for rec in records:
                for qa in qa_of(rec):
                    msg, truncated = build_qa_message(rec, qa, spec["mode"], args.char_budget,
                                                      agentic=spec.get("agentic", False))
                    print(f"\n--- {cond} | {rec['source']} | {qa['qa_id']} (trunc={truncated}) ---")
                    print(msg[:600] + ("…" if len(msg) > 600 else ""))
        return

    check_openrouter_key(args)
    acquire_host_lock(args, conditions)
    print(f"[parallel] workers={args.workers}  conditions={conditions}  run_tag={args.run_tag}")
    for cond in conditions:
        spec = CONDITIONS[cond]
        # direct-recall isolate modes AND direct_recall workspace (memgpt-e0) do
        # recall in the harness (no plugin) => plain agent. E1 (native_tools) and the
        # legacy agentic memgpt keep the real plugin enabled so the agent calls it.
        harness_recall = spec.get("isolate") in ("user", "bank", "tag", "cube") or spec.get("direct_recall")
        active_plugin = None if harness_recall else spec["plugin"]
        # Which agent answers the QA. E1 non-workspace conditions need a tool-ENABLING
        # agent (the default mc-eval is tool-averse for clean E0); the workspace path
        # (memgpt-e1/probe-e1) builds its own e1 worker agents instead.
        answer_agent = args.agent
        if (spec.get("regime") == "e1" and spec.get("isolate") != "workspace"
                and args.framework == "openclaw"):
            answer_agent = ensure_e1_agent(args.agent, args.agent_model)
        if args.framework == "openclaw":
            ensure_memory_plugins(active_plugin)  # baseline / direct-recall => all memory plugins off
            if spec.get("isolate") != "workspace":   # workspace slots are locked where they're built
                set_agent_tool_policy([answer_agent], active_plugin, off=args.no_tool_lockdown)
            if spec.get("native_tools") and active_plugin:
                set_native_tool_mode(active_plugin)   # E1: tool-driven recall, hooks off
                if active_plugin == "memory-mem0":
                    set_mem0_plugin_target(args)
                if active_plugin == "hindsight-openclaw":
                    check_hindsight_wiring(args)
            if spec.get("matched_tool"):
                matched = matched_setup(cond, args, out_dir)   # E16: start the tool's endpoint
        else:
            # Non-OpenClaw: E0 memory recall is harness-side HTTP direct-recall. For E1
            # we use the framework's NATIVE provider (HERMES_E1_PROVIDER); the ones not
            # in HERMES_E1_READY yet still require OpenClaw.
            hermes_e1_ok = (args.framework == "hermes"
                            and spec.get("regime") == "e1"
                            and spec.get("ingest") in HERMES_E1_READY)
            if (spec.get("regime") == "e1" or spec.get("native_tools")) and not hermes_e1_ok:
                raise SystemExit(f"{cond}: E1/native-tool not portable to --framework "
                                 f"{args.framework} yet (Hermes E1 wired for: "
                                 f"{sorted(HERMES_E1_READY)}). Use --framework openclaw, or an "
                                 f"E0 condition.")
            if args.framework == "hermes":
                use_hermes_eval_home()
                provider = ""
                if spec.get("regime") == "e1":
                    provider = HERMES_E1_PROVIDER[spec["ingest"]]
                    # point the provider at its backend so it is available to the probe;
                    # the per-instance namespace is set again before each instance
                    if spec["ingest"] == "sm":
                        set_hermes_supermemory(args, "mc_lockdown_probe")
                    elif spec["ingest"] == "direct":
                        set_hermes_mem0(args, args.mem_user_id)
                    elif spec["ingest"] == "hs":
                        set_hermes_hindsight(args, "mc-lockdown-probe")
                    elif spec["ingest"] == "memos":
                        set_hermes_memos(args, "mc-lockdown-probe")
                    elif spec["ingest"] == "me":
                        probe_ws = Path(HERMES_EVAL_HOME) / "memgpt-ws" / "probe"
                        probe_ws.mkdir(parents=True, exist_ok=True)
                        os.environ["MC_MEMGPT_WORKSPACE"] = str(probe_ws)
                args._hermes_offered = hermes_lockdown(spec, provider)
            if spec.get("isolate") == "workspace" and args.framework != "hermes":
                raise SystemExit(f"{cond}: workspace isolation uses OpenClaw worker agents; not "
                                 f"portable to --framework {args.framework} yet.")
        cond_fp = out_dir / f"{cond}.jsonl"
        # --resume: keep already-ok rows, rewrite the file with just those, then
        # append fresh rows for the missing/failed QA (skip the ok qa_ids below).
        done_ok = set()
        if args.resume and cond_fp.exists():
            rows_in = [json.loads(l) for l in cond_fp.open()]
            # Rows answered from an incompletely ingested store are re-run too: the
            # summary has long said "re-run these (filter .ingest_incomplete)", but
            # --resume kept them as done (eq-e0 Mem0, 22 Nov: 106 such rows).
            # Rows written before 5 Dec whose answer is OpenClaw's timeout reply were kept as ok;
            # they are failed calls, so they are asked again too.
            keep = [r for r in rows_in if r.get("ok", True) and not r.get("ingest_incomplete")
                    and not is_openclaw_timeout_reply(r.get("prediction"))]
            n_inc = sum(1 for r in rows_in if r.get("ok", True) and r.get("ingest_incomplete"))
            n_tmo = sum(1 for r in rows_in if r.get("ok", True) and not r.get("ingest_incomplete")
                        and is_openclaw_timeout_reply(r.get("prediction")))
            if n_inc:
                print(f"[resume] {cond}: dropping {n_inc} rows answered from an incomplete "
                      f"ingest; their instances are ingested again")
            if n_tmo:
                print(f"[resume] {cond}: asking {n_tmo} questions again whose answer was "
                      f"OpenClaw's timeout reply")
            # keyed by (instance, qa_id): MemoryAgentBench reuses qa_ids across instances
            # for DIFFERENT questions (eventqa_65536_no0 in Accurate_Retrieval__10 and __11;
            # 100 such ids in sample.jsonl, 2 in sample_e1_rev1), so a qa_id-only key let a
            # resumed run skip the second instance's question once the first was done.
            done_ok = {(r.get("uid"), r["qa_id"]) for r in keep}
            with cond_fp.open("w") as f:
                for r in keep:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            fout = cond_fp.open("a")
            print(f"[resume] {cond}: keeping {len(done_ok)} ok rows, (re)running the rest")
        else:
            # write incrementally so a mid-run crash keeps completed rows
            fout = cond_fp.open("w")
        write_lock = threading.Lock()
        counter = {"n": 0}
        skipped_incomplete = []

        def write_row(row, res):
            with write_lock:
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                fout.flush()
                counter["n"] += 1
                flag = "" if res["ok"] else " [AGENT-FAIL]"
                print(f"[{cond}/{row['source']}] {row['qa_id']}: judge={row['judge_correct']} "
                      f"em={row['em']:.0f} f1={row['f1']:.2f}{flag}  ({counter['n']} done)")

        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            if spec.get("isolate") in ("user", "bank"):
                # instance-parallel direct-recall memory (mem0 / hindsight): a POOL
                # of servers/daemons; one instance at a time per server (write-safe
                # INGEST via slot queue), instances across servers run in parallel.
                # Recall is direct (search/recall + inject), agent is plugin-free,
                # and an instance's QA run concurrently (--qa-workers; reads are safe).
                import queue as _queue
                if spec["isolate"] == "user":      # mem0: per-server constant user_id, reset per instance
                    urls = [u.strip() for u in args.mem_pool_urls.split(",") if u.strip()] or [args.mem_base_url]
                    def key_for(i):    return args.mem_user_id
                    def do_reset(url, key):  (not args.no_mem_reset) and mem_reset(url, key)
                    def do_ingest(rec, url, key): return ingest_direct(rec, url, key, timeout=args.mem_ingest_timeout)
                    def do_wait(url, key):   pass    # mem0 ingest is synchronous
                    def do_recall(url, key, q):   return mem0_search(url, q, key,
                                                      args.mem_recall_limit, args.mem_recall_threshold,
                                                      strict=True)
                else:                              # hindsight: fresh bankId per instance (auto-isolated)
                    urls = [u.strip() for u in args.hs_pool_urls.split(",") if u.strip()] or [args.hs_base_url]
                    def key_for(i):    return inst_key(cond, i, args.run_tag)
                    def do_reset(url, key):  pass
                    def do_ingest(rec, url, key): return ingest_hindsight(rec, key, url)
                    def do_wait(url, key):   hindsight_wait_ready(url, key, timeout=args.hs_consolidation_timeout)  # block on async consolidation
                    def do_recall(url, key, q):   return hindsight_recall(url, key, q, strict=True)
                slotq = _queue.Queue()
                for u in urls:
                    slotq.put(u)
                print(f"[isolate={spec['isolate']}] pool ({len(urls)}): {urls}")

                def run_instance_dr(i, rec):
                    pending = [(j, qa) for j, qa in enumerate(qa_of(rec))
                               if (rec["uid"], qa["qa_id"]) not in done_ok]
                    if not pending or MEM0_GUARD_STOP.is_set():   # guard stopped the run
                        return
                    try:
                        reuse = reuse_store(spec, rec)
                    except KeyError:
                        print(f"  [reuse] {rec['uid']}: no store in --reuse-stores; skipped (no rows)")
                        return
                    url = slotq.get()           # one instance at a time per server
                    key = reuse[1] if reuse else key_for(i)
                    try:
                    # Metering: attribute the backend's own extraction calls to this
                    # instance. do_instance_ingest tags too, but it is only ONE of five
                    # ingest paths -- this one and the three below were untagged, so a
                    # whole probe landed under a single stale tag with no per-instance
                    # breakdown. Every path that ingests must tag.
                        token_proxy_tag(rec.get("uid") or f"i{i}", f"ingest:{cond}")
                        if reuse:
                            ning, isec = len(rec["sessions"]), None
                            print(f"[{cond}/{rec['source']}] reusing store {key} for {rec['uid']}")
                        else:
                            do_reset(url, key)
                            t = time.time()
                            ning = do_ingest(rec, url, key)
                            do_wait(url, key)   # hindsight: wait out async consolidation (recall 500s otherwise);
                                                # counted into ingest_seconds since it's part of ingest cost
                            isec = round(time.time() - t, 1)
                            print(f"[{cond}/{rec['source']}] ingested {ning} sessions for "
                                  f"{rec['uid']} in {isec}s ({url})")
                        token_proxy_tag(rec.get("uid") or f"i{i}", f"post-ingest:{cond}")
                        guarded = spec["isolate"] == "user" and not reuse
                        guard = None
                        if guarded:                 # Mem0 guard
                            try:
                                guard = mem0_guard(url, key, cond, rec["uid"])
                            except Mem0GuardFailed as e:
                                skipped_incomplete.append(rec["uid"])
                                print(f"  [skip] {rec['uid']}: Mem0 guard: {e}; no rows written, "
                                      f"re-run with --resume to retry it")
                                return
                            except SystemExit:
                                MEM0_GUARD_STOP.set()
                                raise

                        def one_qa(jqa):
                            j, qa = jqa
                            mems, msg, rerr = None, None, None
                            try:
                                mems = do_recall(url, key, qa["question"])   # read-only -> concurrent-safe
                                msg = build_mem_inject_message(qa, mems)
                            except RecallFailed as e:
                                rerr = e
                            row, res = process_qa(cond, spec, rec, qa, f"mc-{cond}-i{i}-q{j}",
                                                  args, jcfg, isec, out_dir, message=msg, injected=mems,
                                                  sessions_ingested=ning, recall_error=rerr)
                            if guard:
                                row["mem0_guard"] = guard
                            write_row(row, res)

                        qw = max(1, min(args.qa_workers, len(pending)))
                        if qw == 1:
                            for p in pending:
                                one_qa(p)
                        else:
                            with ThreadPoolExecutor(max_workers=qw) as qex:
                                list(qex.map(one_qa, pending))
                        if guarded:
                            try:
                                mem0_guard(url, key, cond, rec["uid"], stage="post-qa")
                            except SystemExit:
                                MEM0_GUARD_STOP.set()
                                raise
                    finally:
                        slotq.put(url)

                futs = [ex.submit(run_instance_dr, i, rec) for i, rec in enumerate(records)]
                for fut in as_completed(futs):
                    fut.result()   # surface exceptions; rows already written in one_qa
            elif spec.get("isolate") == "tag":
                # instance-parallel supermemory: ONE Docker server, per-instance
                # containerTag. No slot queue — Postgres handles concurrent tagged
                # writes, so instances run in parallel (up to --workers); QA within
                # an instance run concurrently too (--qa-workers). Recall is direct
                # (/v3/search filtered by tag, top-k inject), agent is plugin-free.
                base, key = args.sm_base_url, args.sm_api_key
                print(f"[isolate=tag] supermemory {base} (per-instance containerTag)")

                def run_instance_tag(i, rec):
                    pending = [(j, qa) for j, qa in enumerate(qa_of(rec))
                               if (rec["uid"], qa["qa_id"]) not in done_ok]
                    if not pending:
                        return
                    try:
                        reuse = reuse_store(spec, rec)
                    except KeyError:
                        print(f"  [reuse] {rec['uid']}: no store in --reuse-stores; skipped (no rows)")
                        return
                    tag = reuse[1] if reuse else inst_key(cond, i, args.run_tag)
                    # Metering: attribute the backend's own extraction calls to this
                    # instance. do_instance_ingest tags too, but it is only ONE of five
                    # ingest paths -- this one and the three below were untagged, so a
                    # whole probe landed under a single stale tag with no per-instance
                    # breakdown. Every path that ingests must tag.
                    token_proxy_tag(rec.get("uid") or f"i{i}", f"ingest:{cond}")
                    if reuse:
                        ning, isec = len(rec["sessions"]), None
                        print(f"[{cond}/{rec['source']}] reusing store (tag {tag}) for {rec['uid']}")
                    else:
                        if not args.no_mem_reset:
                            supermemory_reset(base, key, tag)   # fresh tag (clean on resume)
                        t = time.time()
                        ning, _ = ingest_supermemory(rec, base, key, tag)
                        isec = round(time.time() - t, 1)
                        print(f"[{cond}/{rec['source']}] ingested {ning} sessions for "
                              f"{rec['uid']} in {isec}s (tag {tag})")
                    token_proxy_tag(rec.get("uid") or f"i{i}", f"post-ingest:{cond}")

                    def one_qa(jqa):
                        j, qa = jqa
                        mems, msg, rerr = None, None, None
                        try:
                            mems = supermemory_search(base, key, qa["question"], tag,
                                                      args.mem_recall_limit, args.sm_recall_threshold,
                                                      strict=True)
                            msg = build_mem_inject_message(qa, mems)
                        except RecallFailed as e:
                            rerr = e
                        row, res = process_qa(cond, spec, rec, qa, f"mc-{cond}-i{i}-q{j}",
                                              args, jcfg, isec, out_dir, message=msg, injected=mems,
                                              sessions_ingested=ning, recall_error=rerr)
                        write_row(row, res)

                    qw = max(1, min(args.qa_workers, len(pending)))
                    if qw == 1:
                        for p in pending:
                            one_qa(p)
                    else:
                        with ThreadPoolExecutor(max_workers=qw) as qex:
                            list(qex.map(one_qa, pending))

                futs = [ex.submit(run_instance_tag, i, rec) for i, rec in enumerate(records)]
                for fut in as_completed(futs):
                    fut.result()
            elif spec.get("isolate") == "cube":
                # instance-parallel memos: ONE MemOS server, per-instance
                # mem_cube_id (fresh => auto-isolated, no reset, like hindsight's
                # bank). No slot queue — Neo4j+Qdrant handle concurrent per-cube
                # writes, so instances run in parallel (up to --workers); QA within
                # an instance run concurrently too (--qa-workers). Recall is direct
                # (/product/search for the cube, top-k inject), agent is plugin-free.
                base = args.memos_base_url
                print(f"[isolate=cube] memos {base} (per-instance mem_cube_id)")

                def run_instance_cube(i, rec):
                    pending = [(j, qa) for j, qa in enumerate(qa_of(rec))
                               if (rec["uid"], qa["qa_id"]) not in done_ok]
                    if not pending:
                        return
                    try:
                        reuse = reuse_store(spec, rec)
                    except KeyError:
                        print(f"  [reuse] {rec['uid']}: no store in --reuse-stores; skipped (no rows)")
                        return
                    # fresh cube = isolated (no reset API needed)
                    cube = reuse[1] if reuse else inst_key(cond, i, args.run_tag)
                    # Metering: attribute the backend's own extraction calls to this
                    # instance. do_instance_ingest tags too, but it is only ONE of five
                    # ingest paths -- this one and the three below were untagged, so a
                    # whole probe landed under a single stale tag with no per-instance
                    # breakdown. Every path that ingests must tag.
                    token_proxy_tag(rec.get("uid") or f"i{i}", f"ingest:{cond}")
                    if reuse:
                        ning, isec = len(rec["sessions"]), None
                        print(f"[{cond}/{rec['source']}] reusing store (cube {cube}) for {rec['uid']}")
                    else:
                        t = time.time()
                        ning = ingest_memos(rec, base, cube)
                        isec = round(time.time() - t, 1)
                        print(f"[{cond}/{rec['source']}] ingested {ning} sessions for "
                              f"{rec['uid']} in {isec}s (cube {cube})")
                    token_proxy_tag(rec.get("uid") or f"i{i}", f"post-ingest:{cond}")

                    def one_qa(jqa):
                        j, qa = jqa
                        mems, msg, rerr = None, None, None
                        try:
                            mems = memos_search(base, cube, qa["question"], limit=args.mem_recall_limit,
                                                strict=True)
                            msg = build_mem_inject_message(qa, mems)
                        except RecallFailed as e:
                            rerr = e
                        row, res = process_qa(cond, spec, rec, qa, f"mc-{cond}-i{i}-q{j}",
                                              args, jcfg, isec, out_dir, message=msg, injected=mems,
                                              sessions_ingested=ning, recall_error=rerr)
                        write_row(row, res)

                    qw = max(1, min(args.qa_workers, len(pending)))
                    if qw == 1:
                        for p in pending:
                            one_qa(p)
                    else:
                        with ThreadPoolExecutor(max_workers=qw) as qex:
                            list(qex.map(one_qa, pending))

                futs = [ex.submit(run_instance_cube, i, rec) for i, rec in enumerate(records)]
                for fut in as_completed(futs):
                    fut.result()
            elif spec.get("isolate") == "workspace":
                # workspace-isolated memory (memgpt): each instance gets its own
                # worker agent+workspace, so INSTANCES run in parallel (QA sequential
                # within). Kills the 1-QA-per-instance sequential bottleneck.
                import queue as _queue
                n_slots = min(args.workers, len(records))
                if args.framework == "hermes":
                    # Hermes has no worker agents: a slot is just a workspace directory,
                    # passed as agent "ws:<dir>"; frameworks.run_hermes exports it as
                    # MC_MEMGPT_WORKSPACE for that call, where mc_memgpt's bridge runs
                    # memory-engine's tools on it. QA stay sequential within an instance,
                    # as on OpenClaw: memory-engine's search rewrites access stats.
                    slots = []
                    for k in range(n_slots):
                        d = Path(HERMES_EVAL_HOME) / "memgpt-ws" / f"w{k}"
                        d.mkdir(parents=True, exist_ok=True)
                        slots.append((f"ws:{d}", str(d)))
                else:
                    slots = ensure_worker_agents(args.agent, n_slots, args.agent_model,
                                                 e1=(spec.get("regime") == "e1"))
                if args.framework == "openclaw":
                    set_agent_tool_policy([aid for aid, _ in slots], active_plugin,
                                          off=args.no_tool_lockdown)
                slotq = _queue.Queue()
                for s in slots:
                    slotq.put(s)

                def run_instance_isolated(i, rec):
                    pending = [(j, qa) for j, qa in enumerate(qa_of(rec))
                               if (rec["uid"], qa["qa_id"]) not in done_ok]
                    if not pending:   # --resume: instance already complete
                        return []
                    agent_k, ws_k = slotq.get()   # one slot per concurrent instance
                    out = []
                    try:
                    # Metering: attribute the backend's own extraction calls to this
                    # instance. do_instance_ingest tags too, but it is only ONE of five
                    # ingest paths -- this one and the three below were untagged, so a
                    # whole probe landed under a single stale tag with no per-instance
                    # breakdown. Every path that ingests must tag.
                        token_proxy_tag(rec.get("uid") or f"i{i}", f"ingest:{cond}")
                        if not args.no_mem_reset:
                            me_reset(ws_k)
                        t = time.time()
                        ning = ingest_memengine(rec, ws_k)
                        isec = round(time.time() - t, 1)
                        print(f"[{cond}/{rec['source']}] ingested {ning} sessions for "
                              f"{rec['uid']} in {isec}s ({agent_k})")
                        token_proxy_tag(rec.get("uid") or f"i{i}", f"post-ingest:{cond}")
                        for j, qa in pending:
                            # E0 (direct_recall): harness issues one keyword recall
                            # over the workspace archival + injects, plugin-free —
                            # clean single-turn. Else (agentic): the agent drives
                            # memory-engine's tools itself.
                            msg = mems = None
                            if spec.get("direct_recall"):
                                mems = memengine_search(ws_k, qa["question"],
                                                        args.mem_recall_limit)
                                msg = build_mem_inject_message(qa, mems)
                            out.append(process_qa(cond, spec, rec, qa,
                                                  f"mc-{cond}-i{i}-q{j}", args, jcfg,
                                                  isec, out_dir, agent=agent_k, message=msg,
                                                  sessions_ingested=ning, injected=mems))
                    finally:
                        slotq.put((agent_k, ws_k))
                    return out

                futs = [ex.submit(run_instance_isolated, i, rec)
                        for i, rec in enumerate(records)]
                for fut in as_completed(futs):
                    for row, res in fut.result():
                        write_row(row, res)
            elif spec.get("matched_tool"):
                # E16 matched tool: instances ONE AT A TIME (the endpoint serves one
                # instance), the instance's QA concurrently. The agent's search_memory calls
                # come back to `matched`, which runs this backend's single-turn recall.
                for i, rec in enumerate(records):
                    pending = [(j, qa) for j, qa in enumerate(qa_of(rec))
                               if (rec["uid"], qa["qa_id"]) not in done_ok]
                    if not pending:   # --resume: instance already complete
                        continue
                    try:
                        reuse = reuse_store(spec, rec)
                    except KeyError:
                        print(f"  [reuse] {rec['uid']}: no store in --reuse-stores; skipped (no rows)")
                        continue
                    ctx, ingest_seconds, ning = matched_prepare_instance(cond, spec, rec, i,
                                                                         args, reuse)
                    if ning is not None and ning < len(rec["sessions"]):
                        skipped_incomplete.append(rec["uid"])
                        print(f"  [skip] {rec['uid']}: ingested {ning}/{len(rec['sessions'])} "
                              f"sessions; no rows written, re-run with --resume to retry it")
                        continue
                    guarded = spec["ingest"] == "direct" and not reuse
                    guard = None
                    if guarded:                     # Mem0 guard
                        try:
                            guard = mem0_guard(args.mem_base_url, ctx["ns"], cond, rec["uid"])
                        except Mem0GuardFailed as e:
                            skipped_incomplete.append(rec["uid"])
                            print(f"  [skip] {rec['uid']}: Mem0 guard: {e}; no rows written, "
                                  f"re-run with --resume to retry it")
                            continue
                    matched.activate(ctx)
                    try:
                        futs = [ex.submit(process_qa, cond, spec, rec, qa,
                                          f"mc-{cond}-i{i}-q{j}", args, jcfg, ingest_seconds,
                                          out_dir, answer_agent, None, ning)
                                for j, qa in pending]
                        for fut in as_completed(futs):
                            row, res = fut.result()
                            row["matched_recall"] = matched.pop_stats(row.get("session_id"))
                            if guard:
                                row["mem0_guard"] = guard
                            write_row(row, res)
                    finally:
                        matched.deactivate()
                    if guarded:
                        mem0_guard(args.mem_base_url, ctx["ns"], cond, rec["uid"], stage="post-qa")
                n_un = matched.unattributed()
                if n_un:
                    print(f"  [warn] {cond}: {n_un} search_memory calls came without a session id "
                          f"(served for the current instance, not filed under a row); the rows' "
                          f"trace still counts them")
            elif spec["ingest"]:
                # memory condition: reset+ingest mutate the shared backend store and
                # the plugin's recall config, so instances run ONE AT A TIME; only the
                # QA within an instance run concurrently.
                for i, rec in enumerate(records):
                    pending = [(j, qa) for j, qa in enumerate(qa_of(rec))
                               if (rec["uid"], qa["qa_id"]) not in done_ok]
                    if not pending:   # --resume: instance already complete
                        continue
                    sid = inst_key(cond, i, args.run_tag)
                    try:
                        reuse = reuse_store(spec, rec)
                    except KeyError:
                        print(f"  [reuse] {rec['uid']}: no store in --reuse-stores; skipped (no rows)")
                        continue
                    if reuse:
                        sid = reuse[0]
                    bank = f"bank-{sid}"
                    ingest_seconds, ning = do_instance_ingest(cond, spec, rec, sid, bank, args,
                                                              reused=bool(reuse))
                    if ning is not None and ning < len(rec["sessions"]):
                        # Answering from a partly empty store would write ok rows that
                        # --resume then keeps forever. Write nothing; --resume retries
                        # the whole instance (fresh namespace) on the next run.
                        skipped_incomplete.append(rec["uid"])
                        print(f"  [skip] {rec['uid']}: ingested {ning}/{len(rec['sessions'])} "
                              f"sessions; no rows written, re-run with --resume to retry it")
                        continue
                    guarded = spec["ingest"] == "direct" and not reuse
                    guard = None
                    if guarded:                     # Mem0 guard
                        try:
                            guard = mem0_guard(args.mem_base_url, args.mem_user_id, cond, rec["uid"])
                        except Mem0GuardFailed as e:
                            skipped_incomplete.append(rec["uid"])
                            print(f"  [skip] {rec['uid']}: Mem0 guard: {e}; no rows written, "
                                  f"re-run with --resume to retry it")
                            continue
                    futs = [ex.submit(process_qa, cond, spec, rec, qa, f"mc-{cond}-i{i}-q{j}",
                                      args, jcfg, ingest_seconds, out_dir, answer_agent,
                                      None, ning)
                            for j, qa in pending]
                    for fut in as_completed(futs):
                        row, res = fut.result()
                        if guard:
                            row["mem0_guard"] = guard
                        write_row(row, res)
                    if guarded:
                        mem0_guard(args.mem_base_url, args.mem_user_id, cond, rec["uid"],
                                   stage="post-qa")
            else:
                # baseline: no plugin, no shared state — every QA across every
                # instance is independent, so submit them all at once.
                futs, n_no_ev = [], 0
                for i, rec in enumerate(records):
                    for j, qa in enumerate(qa_of(rec)):
                        if (rec["uid"], qa["qa_id"]) in done_ok:   # --resume: skip already-ok QA
                            continue
                        inj = None
                        if spec["mode"] == "oracle":
                            inj = oracle_evidence(rec, qa)
                            if not inj:              # nothing to inject: not an oracle row
                                n_no_ev += 1
                                continue
                        futs.append(ex.submit(process_qa, cond, spec, rec, qa,
                                              f"mc-{cond}-i{i}-q{j}", args, jcfg, None, out_dir,
                                              injected=inj))
                if n_no_ev:
                    print(f"[{cond}] skipped {n_no_ev} QA with no resolvable evidence "
                          f"(MemoryAgentBench / AMA-Bench carry none)")
                for fut in as_completed(futs):
                    write_row(*fut.result())

        fout.close()
        print(f"-> {out_dir / f'{cond}.jsonl'} ({counter['n']} rows)")
        mem0_guard_report(cond)
        if skipped_incomplete:
            print(f"!! {cond}: {len(skipped_incomplete)} instance(s) skipped for incomplete ingest "
                  f"(no rows written): {skipped_incomplete[:8]}"
                  f"{' …' if len(skipped_incomplete) > 8 else ''}. Re-run the same command with "
                  f"--resume to retry them.")

    write_summary(out_dir, args.summary_name)


def _needs_verdict(r):
    """True if the row has no usable verdict: judge_correct missing or None (judge error,
    reply not parsed), or a verdict the old parser (before 6 Dec) made up: it scored a reply
    without a complete JSON object (e.g. cut off by max_tokens) as False and stored the raw
    reply as the reason, so that reason starts with { or ``` -- a "reason" field never does."""
    if r.get("judge_correct") is None:
        return True
    reason = (r.get("judge_reason") or "").lstrip()
    return r["judge_correct"] is False and reason.startswith(("{", "```"))


def rejudge_all(out_dir, jcfg, summary_name="summary.md", workers=32, only_missing=False):
    """Re-score saved rows with the judge — no agent calls. Uses each row's
    stored question/gold/prediction/abstention. Judge calls run concurrently
    (`workers`). Rewrites files + summary.

    only_missing: judge only the rows with no usable verdict (_needs_verdict: a judge
    error, a reply that did not parse, or the old parser's made-up False); rows that have
    a verdict keep it, and a file with nothing missing is not rewritten. Meant for a
    second pass over a folder that a full pass with the SAME judge has already gone
    through: it does not check which judge gave the verdicts it keeps."""
    files = [fp for fp in sorted(out_dir.glob("*.jsonl"))
             if fp.name not in ("all.jsonl", "mem0_guard.jsonl")]   # not conditions
    for fp in files:
        rows = [json.loads(l) for l in fp.open()]
        todo = [r for r in rows if _needs_verdict(r)] if only_missing else rows
        if not todo:
            print(f"[rejudge] {fp.name}: nothing missing ({len(rows)} rows kept)", flush=True)
            continue

        def judge_row(r):
            v = run_judge(r["question"], r.get("gold", []), r.get("prediction", ""),
                          r.get("abstention", False), jcfg, r.get("metadata", {}).get("choices"))
            r["judge_correct"] = v.get("correct")
            r["judge_reason"] = v.get("reason")
            return v.get("correct") is not None

        with ThreadPoolExecutor(max_workers=workers) as ex:
            changed = sum(ex.map(judge_row, todo))
        # write a temp file and swap it in: a kill mid-write leaves the old file whole
        tmp = fp.with_name(fp.name + ".rejudge.tmp")
        with tmp.open("w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(tmp, fp)
        kept = f", {len(rows) - len(todo)} kept" if only_missing else ""
        print(f"[rejudge] {fp.name}: {changed}/{len(todo)} scored ({len(rows)} rows{kept})",
              flush=True)
    write_summary(out_dir, summary_name)


def write_summary(out_dir, summary_name="summary.md"):
    """Rebuild summary.md from EVERY <condition>.jsonl on disk, so all conditions
    ever run persist (not just this invocation). Reports three metrics per
    condition x benchmark: judge accuracy, mean token-F1, mean answer latency."""
    out_dir = Path(out_dir)
    # agg[cond][src] -> running totals
    agg = defaultdict(lambda: defaultdict(lambda: {"n": 0, "judge": 0, "f1": 0.0,
                                                   "em": 0.0, "lat": 0.0, "fail": 0,
                                                   "ingest": 0.0, "ingest_n": 0,
                                                   "incomplete": 0}))
    for fp in sorted(out_dir.glob("*.jsonl")):
        if fp.name == "mem0_guard.jsonl":           # the Mem0 guard's log, not a condition
            continue
        cond = fp.stem
        for line in fp.open():
            r = json.loads(line)
            a = agg[cond][r["source"]]
            a["n"] += 1
            a["judge"] += 1 if r.get("judge_correct") else 0
            a["f1"] += r.get("f1", 0.0)
            a["em"] += r.get("em", 0.0)
            a["lat"] += r.get("latency", 0.0)
            a["fail"] += 0 if r.get("ok", True) else 1
            if r.get("ingest_seconds") is not None:
                a["ingest"] += r["ingest_seconds"]
                a["ingest_n"] += 1
            if r.get("ingest_incomplete"):
                a["incomplete"] += 1

    conditions = sorted(agg)
    sources = sorted({s for c in agg.values() for s in c})

    def table(title, cell_fn, overall_fn):
        out = [f"## {title}\n", "| condition | " + " | ".join(sources) + " | overall |",
               "|" + "---|" * (len(sources) + 2)]
        for cond in conditions:
            cells, tot = [], []
            for s in sources:
                a = agg[cond].get(s)
                if not a or a["n"] == 0:
                    cells.append("–")
                else:
                    cells.append(cell_fn(a)); tot.append(a)
            ov = overall_fn(tot) if tot else "–"
            out.append(f"| {cond} | " + " | ".join(cells) + f" | {ov} |")
        return "\n".join(out) + "\n"

    def sumkeys(rows, *keys):
        return {k: sum(r[k] for r in rows) for k in keys}

    # Overall = UNWEIGHTED mean over benchmarks, not over questions. Sample sizes were
    # already balanced across benchmarks by the stratified sampling; averaging over
    # questions would reintroduce the size imbalance that sampling removed (a 1,509-QA
    # benchmark would outweigh a 500-QA one). Reported per-benchmark values remain the
    # primary unit of analysis. `n` in the overall cell is the total question count.
    def unweighted(key):
        def f(rows):
            per = [r[key] / r["n"] for r in rows if r["n"]]
            return (sum(per) / len(per)) if per else None
        return f

    acc = table("Judge accuracy (LLM judge, correctness)",
                lambda a: f"{a['judge']/a['n']:.0%} (n={a['n']})",
                lambda rs: (f"{unweighted('judge')(rs):.0%} "
                            f"(n={sum(r['n'] for r in rs)}, {len(rs)} bench)"))
    f1t = table("Mean token-F1",
                lambda a: f"{a['f1']/a['n']:.2f}",
                lambda rs: f"{unweighted('f1')(rs):.2f}")
    latt = table("Mean answer latency (s)",
                 lambda a: f"{a['lat']/a['n']:.1f}",
                 lambda rs: f"{unweighted('lat')(rs):.1f}")

    # ingestion timing (memory conditions only)
    ing_lines = ["## Mean ingest time per instance (s)\n"]
    any_ing = False
    for cond in conditions:
        per = [f"{s}={agg[cond][s]['ingest']/agg[cond][s]['ingest_n']:.1f}"
               for s in sources if agg[cond].get(s) and agg[cond][s]["ingest_n"]]
        if per:
            any_ing = True
            ing_lines.append(f"- **{cond}**: " + ", ".join(per))
    ing = ("\n".join(ing_lines) + "\n") if any_ing else ""

    fails = sum(a["fail"] for c in agg.values() for a in c.values())
    # partial-ingest QA (an instance's session timed out / 500'd -> incomplete memory).
    # These rows are still ok=true, so they'd otherwise be trusted silently.
    inc_lines = []
    for cond in conditions:
        n_inc = sum(agg[cond][s]["incomplete"] for s in sources if agg[cond].get(s))
        if n_inc:
            per = [f"{s}={agg[cond][s]['incomplete']}" for s in sources
                   if agg[cond].get(s) and agg[cond][s]["incomplete"]]
            inc_lines.append(f"- **{cond}**: {n_inc} QA on partially-ingested instances ("
                             + ", ".join(per) + ") — re-run these (filter `.ingest_incomplete`)")
    inc = ("## ⚠️ Partial-ingest QA (incomplete memory)\n\n" + "\n".join(inc_lines) + "\n\n") if inc_lines else ""
    e1 = e1_trace_table(out_dir)
    md = ("# Eval summary\n\nConditions on disk: " + ", ".join(conditions) +
          f"\n\nAgent-call failures: {fails}\n\n" + inc + acc + "\n" + f1t + "\n" + latt + "\n" + ing + e1)
    (out_dir / summary_name).write_text(md)
    print("\n" + md)
    print(f"-> {out_dir / summary_name}")


def e1_trace_table(out_dir):
    """E1-only rollup from each row's `trace` block: mean turns, agent-issued
    retrievals, tool-call success rate, and the token split (cache-miss/hit/out) —
    the raw material for E4/E4b, and the tool_call_success_rate < 90% validity
    gate. Returns '' if no condition carries traces (pure-E0 runs)."""
    out_dir = Path(out_dir)
    rows = defaultdict(lambda: {"n": 0, "turns": 0, "ret": 0, "ret_n": 0, "tc": 0,
                                "tcs": 0, "miss": 0, "hit": 0, "out": 0, "nousage": 0,
                                "lct": 0})
    for fp in sorted(out_dir.glob("*.jsonl")):
        for line in fp.open():
            r = json.loads(line)
            t = r.get("trace")
            if not t:
                continue
            a = rows[fp.stem]
            a["n"] += 1
            # `or 0` guards: Hermes traces (from --usage-file) leave fields it can't
            # provide (retrieval_call_count, tool_call_*) as None, which would break +=.
            a["turns"] += t.get("n_turns") or 0
            a["ret"] += t.get("retrieval_call_count") or 0
            a["tc"] += t.get("tool_call_count") or 0
            a["tcs"] += t.get("tool_call_success_count") or 0
            a["miss"] += t.get("tokens_in_cache_miss") or 0
            a["hit"] += t.get("tokens_in_cache_hit") or 0
            a["out"] += t.get("tokens_out") or 0
            a["nousage"] += 0 if t.get("usage_found") else 1
            a["lct"] += 1 if t.get("long_context_tier_triggered") else 0
            # Count rows that actually CARRY a retrieval figure. Hermes traces come from
            # its usage file, which reports tokens but no tool calls, so the field is
            # absent -- and summing `or 0` over absent fields would print a confident
            # "0.0 retrievals" for a condition that demonstrably retrieved.
            if t.get("retrieval_call_count") is not None:
                a["ret_n"] += 1
    if not rows:
        return ""
    lines = ["## E1 agent-loop trace (per-QA means; feeds E4/E4b)\n",
             "| condition | n | turns | retrievals | tool-success | tok_miss | tok_hit | tok_out | long-ctx | no-usage |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for cond in sorted(rows):
        a = rows[cond]
        n = a["n"] or 1
        succ = f"{a['tcs']/a['tc']:.0%}" if a["tc"] else "–"
        # "–" where no row reported the field, so a runtime that does not expose tool
        # calls is not silently credited with zero retrievals.
        ret = f"{a['ret']/a['ret_n']:.1f}" if a["ret_n"] else "–"
        lines.append(
            f"| {cond} | {a['n']} | {a['turns']/n:.1f} | {ret} | {succ} "
            f"| {a['miss']//n} | {a['hit']//n} | {a['out']//n} | {a['lct']} | {a['nousage']} |")
    note = ("\n> `tool-success` < 90% => exclude from main results (validity gate). "
            "`no-usage` > 0 => token fields unverified for those rows (check e1_trace *_KEYS "
            "vs a real session jsonl). `long-ctx` counts QA that tripped the GPT-5.5 >272K tier. "
            "`retrievals`/`tool-success` show `–` when the runtime does not expose tool-call "
            "events (Hermes reports tokens but not tool calls); that is missing data, not zero "
            "retrievals — read the token columns to see whether recall reached the context.\n")
    return "\n".join(lines) + "\n" + note


if __name__ == "__main__":
    # Die quietly on EPIPE (e.g. `harness.py --dry-run ... | head`) like a normal
    # Unix CLI, instead of dumping a BrokenPipeError traceback.
    import signal
    if hasattr(signal, "SIGPIPE"):
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    main()
