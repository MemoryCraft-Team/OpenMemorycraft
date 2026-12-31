#!/usr/bin/env python3
"""Framework invocation adapters — the seam that makes E0 cross-framework.

E0 is framework-agnostic on the MEMORY side: the harness does recall+inject over
HTTP and only the final "answer this prompt" call goes through the agent framework.
So adding a framework to the E0 comparison needs exactly ONE thing: a function that
takes a prompt + model and returns the assistant's text.

Each adapter returns the same dict shape `run_openclaw` does, so `process_qa` is
agnostic:
    {"ok": bool, "reply": str|None, "latency": float, "raw": str|None, "stdout": str}

OpenClaw is implemented in harness.py (run_openclaw). Hermes and OpenJiuwen are not
in this repo yet, so their adapters are driven by a command TEMPLATE you supply via
env — no code edit needed:

    # the prompt is piped to the command's STDIN (avoids the -m arg-length limit);
    # {model} / {session} / {timeout} are substituted in the command string.
    export HERMES_CMD='hermes run --model {model} --json'
    export JIUWEN_CMD='jiuwen agent --model {model} --session {session}'

If a framework needs richer handling than a stdin+stdout CLI (custom reply parsing,
HTTP API, native-memory/compaction/self-improvement switches for E1), replace the
corresponding run_* function below with a real implementation.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import tempfile
import time


def extract_reply_generic(stdout):
    """Pull the assistant's visible text out of arbitrary framework output. Tries
    the common JSON shapes first (OpenClaw payloads/meta, OpenAI choices, plain
    reply/text/content), then falls back to treating stdout as raw text."""
    if not stdout:
        return None
    idx = stdout.find("{")
    if idx != -1:
        blob = stdout[idx:]
        obj = None
        try:
            obj = json.loads(blob)
        except Exception:
            try:
                obj = json.JSONDecoder().raw_decode(blob)[0]
            except Exception:
                obj = None
        if isinstance(obj, dict):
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
            choices = obj.get("choices")
            if isinstance(choices, list) and choices:
                msg = (choices[0] or {}).get("message") or {}
                if isinstance(msg.get("content"), str) and msg["content"].strip():
                    return msg["content"].strip()
            for key in ("reply", "text", "message", "content", "output", "result", "response"):
                v = obj.get(key)
                if isinstance(v, str) and v.strip():
                    return v.strip()
    # no usable JSON — assume the CLI printed the answer as plain text
    txt = stdout.strip()
    return txt or None


def _run_cli(cmd_argv, message, timeout):
    """Run a framework CLI with `message` piped to stdin; parse stdout to a reply.
    Mirrors run_openclaw's failure handling so one bad call never aborts the pool."""
    if "\x00" in message:            # some MemoryAgentBench docs carry stray NULs
        message = message.replace("\x00", "")
    t0 = time.time()
    try:
        p = subprocess.run(cmd_argv, input=message, capture_output=True,
                           text=True, timeout=timeout + 60)
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"timeout after {timeout + 60}s",
                "latency": time.time() - t0, "raw": None, "stdout": ""}
    except Exception as e:
        return {"ok": False, "error": f"subprocess error: {e}",
                "latency": time.time() - t0, "raw": None, "stdout": ""}
    dt = time.time() - t0
    if p.returncode != 0:
        return {"ok": False, "error": p.stderr.strip()[-500:] or "nonzero exit",
                "latency": dt, "raw": p.stdout[-500:], "stdout": p.stdout}
    reply = extract_reply_generic(p.stdout)
    return {"ok": reply is not None, "reply": reply, "latency": dt,
            "raw": None if reply is not None else p.stdout[-800:], "stdout": p.stdout}


def _template_adapter(env_var, framework):
    """Build a run_<framework>(message, model, session_id, timeout, agent=None)
    from an env command template. Raises with instructions if the template is
    unset, so a misconfigured framework fails loudly instead of silently."""
    def run(message, model, session_id, timeout, agent=None):
        tmpl = os.environ.get(env_var)
        if not tmpl:
            raise SystemExit(
                f"{framework} invocation is not configured. Set {env_var} to the CLI "
                f"command that answers a prompt (the prompt is piped to STDIN), using "
                f"{{model}}/{{session}}/{{timeout}} placeholders, e.g.\n"
                f"  export {env_var}='{framework} run --model {{model}} --json'\n"
                f"or implement run_{framework}() in eval/frameworks.py for anything "
                f"more than a stdin/stdout CLI.")
        cmd = tmpl.format(model=model, session=session_id, timeout=timeout)
        return _run_cli(shlex.split(cmd), message, timeout)
    return run


def run_hermes(message, model, session_id, timeout, agent=None):
    """Hermes adapter: single-shot `hermes -z <prompt> -m <model> --provider <p>`.

    Works for BOTH regimes. E0 is memory-side framework-agnostic — the harness has
    already done recall and baked the memory into `message`; Hermes just answers it
    with zero tools (-t context_engine). E1 sets HERMES_TOOLSETS=memory so the agent
    drives recall via the provider's tools, and HERMES_USAGE_DIR for token accounting.
    The harness points HERMES_HOME at a dedicated eval home (setup_hermes_eval.sh), so
    the user's ~/.hermes (notes, session log) never enters an eval prompt.

    Hermes takes the prompt as the `-z` ARGUMENT (the CLI has no stdin/file input), so
    very large full-context prompts rely on the harness's char_budget keeping them
    under the OS single-arg limit — same constraint OpenClaw's `-m` already lives with.
    Top-level `-z` prints ONLY the final response to stdout (no banner), so we parse
    the plain text via extract_reply_generic.

    Prereqs (Hermes-side, NOT the harness): `hermes` on PATH (or set HERMES_BIN to its
    full path, e.g. ~/.local/bin/hermes); the provider key in ~/.hermes/.env (e.g.
    OPENROUTER_API_KEY); and HERMES_PROVIDER set (e.g. "openrouter") so the key is
    attached. Set HERMES_MODEL if Hermes wants a model-id different from the harness's
    `openrouter/...` string. `agent`/`session_id` are unused: `-z` is a fresh one-shot.
    """
    if message and "\x00" in message:            # some docs carry stray NULs
        message = message.replace("\x00", "")
    hermes_bin = os.environ.get("HERMES_BIN", "hermes")
    mdl = os.environ.get("HERMES_MODEL", model)
    # Hermes's programmatic one-shot is the TOP-LEVEL `-z PROMPT` (NOT `chat -q`): it
    # prints ONLY the final response to stdout, clean to parse. `--provider` pins the
    # inference provider (e.g. openrouter) so the key in ~/.hermes/.env is actually
    # attached — without it Hermes 401s ("Missing Authentication header").
    cmd = [hermes_bin, "-z", message, "-m", mdl]
    provider = os.environ.get("HERMES_PROVIDER")
    if provider:
        cmd += ["--provider", provider]
    # ALWAYS pass -t. Without it `hermes -z` does NOT run tool-less: it loads the config's
    # CLI toolset (terminal, read/write/search files, execute_code, session_search, the
    # built-in memory notes, ...: 16 tools, measured with hermes_probe.py), which is how
    # the paper's single-turn Hermes runs were exposed. "context_engine" resolves to zero
    # tools; the harness sets "memory" for E1 (Hermes exposes a memory provider's tools
    # only through that toolset) after hermes_lockdown() has read back what is offered.
    toolsets = os.environ.get("HERMES_TOOLSETS") or "context_engine"
    cmd += ["-t", toolsets]
    # E1 cost accounting: Hermes dumps per-run token usage as JSON. QA run concurrently
    # (qa-workers), so derive a UNIQUE path per call from session_id — a single shared
    # HERMES_USAGE_FILE env would race across threads. HERMES_USAGE_DIR (set by the
    # harness for --framework hermes) turns it on; each QA writes <session_id>.usage.json
    # there for the trace parser to read afterwards. E0 leaves it unset (no trace).
    # E0 gets a throwaway usage file: it is also how a failed run is detected (below).
    usage_dir = os.environ.get("HERMES_USAGE_DIR")
    usage_path, usage_tmp = None, False
    if usage_dir:
        try:
            os.makedirs(usage_dir, exist_ok=True)
        except Exception:
            pass
        usage_path = os.path.join(usage_dir, f"{session_id}.usage.json")
    elif os.environ.get("HERMES_USAGE_FILE"):
        usage_path = os.environ["HERMES_USAGE_FILE"]
    else:
        fd, usage_path = tempfile.mkstemp(prefix="hermes-", suffix=".usage.json")
        os.close(fd)
        os.unlink(usage_path)            # Hermes writes it; a leftover empty file would mislead
        usage_tmp = True
    cmd += ["--usage-file", usage_path]
    # Workspace slot (memgpt on Hermes): the harness passes agent "ws:<dir>"; the mc_memgpt
    # provider runs memory-engine's tools on MC_MEMGPT_WORKSPACE. Per call, not process-wide,
    # because instances run in parallel across slots.
    env = None
    if agent and str(agent).startswith("ws:"):
        env = dict(os.environ, MC_MEMGPT_WORKSPACE=str(agent)[3:])
    t0 = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout + 60, env=env)
    except subprocess.TimeoutExpired:
        _hermes_run_failed(usage_path, usage_tmp)          # cleanup of the E0 temp file
        return {"ok": False, "error": f"timeout after {timeout + 60}s",
                "latency": time.time() - t0, "raw": None, "stdout": ""}
    except FileNotFoundError:
        raise SystemExit(
            f"hermes binary not found ('{hermes_bin}'). Install Hermes and put it on "
            f"PATH, or set HERMES_BIN to its full path (e.g. ~/.local/bin/hermes).")
    except Exception as e:
        return {"ok": False, "error": f"subprocess error: {e}",
                "latency": time.time() - t0, "raw": None, "stdout": ""}
    dt = time.time() - t0
    failed = _hermes_run_failed(usage_path, usage_tmp)
    if p.returncode != 0:
        return {"ok": False, "error": (p.stderr.strip()[-500:] or "nonzero exit"),
                "latency": dt, "raw": p.stdout[-500:], "stdout": p.stdout}
    reply = extract_reply_generic(p.stdout)
    # `hermes -z` exits 0 and prints the provider's error as if it were the answer
    # ("HTTP 401: User not found." with a revoked key); the usage file says failed=true.
    if failed or (reply and _HERMES_ERR_RE.match(reply)):
        return {"ok": False, "error": f"hermes run failed: {(reply or p.stderr.strip())[:300]}",
                "latency": dt, "raw": p.stdout[-500:], "stdout": p.stdout}
    return {"ok": reply is not None, "reply": reply, "latency": dt,
            "raw": None if reply is not None else p.stdout[-800:], "stdout": p.stdout}


_HERMES_ERR_RE = re.compile(r"^HTTP [45]\d\d: ")


def _hermes_run_failed(usage_path, remove):
    """True if Hermes's usage dump marks the run failed. Missing/unreadable file -> False
    (older Hermes builds, or a crash that the return code already reports)."""
    if not usage_path:
        return False
    try:
        with open(usage_path) as f:
            return bool(json.load(f).get("failed"))
    except Exception:
        return False
    finally:
        if remove:
            try:
                os.unlink(usage_path)
            except OSError:
                pass


run_jiuwen = _template_adapter("JIUWEN_CMD", "jiuwen")
