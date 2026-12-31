"""MemoryCraft E1 provider: openclaw-memory-engine (the MemGPT-style system) on Hermes.

memory-engine exists only as an OpenClaw plugin. Instead of re-implementing its tools,
this provider starts bridge.mjs (same directory), which loads memory-engine's own
index.js and runs the tool objects it registers, so Hermes searches with exactly the code
OpenClaw runs, over the same per-instance archival files. Offered tools = whatever
memory-engine registers minus MC_MEMGPT_DENY, the same five backup/admin tools the
OpenClaw lockdown withholds (eval/harness.py PLUGIN_TOOL_DENY).

Kept equal to the OpenClaw side:
  * no prefetch / auto-capture (memory-engine's message:received hook never fires for
    `openclaw agent` runs; the E6 workspaces hold only harness-ingested records);
  * OPENAI_API_KEY is removed from the bridge's environment: memory-engine embeds only
    when it is set, the OpenClaw runs had none ("0 embedded"), so search is keyword-based
    on both frameworks.

Workspace: env MC_MEMGPT_WORKSPACE (frameworks.run_hermes sets it per call from the
harness's workspace slot), else $HERMES_HOME/mc_memgpt.json {"workspace": ...}.
memory-engine: env MC_MEMGPT_INDEX, else the 5.3.0 install under ~/.openclaw/npm/projects.
Node: env MC_NODE, else `node` on PATH, else ~/.local/node/bin/node.
"""
from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import threading
from pathlib import Path

from agent.memory_provider import MemoryProvider

ME_VERSION = "5.3.0"
DENY = ("memory_export", "memory_import", "memory_migrate", "memory_dashboard", "memory_quality")
_BRIDGE = Path(__file__).resolve().with_name("bridge.mjs")


def _hermes_home() -> Path:
    try:
        from hermes_constants import get_hermes_home
        return Path(get_hermes_home())
    except Exception:
        return Path(os.environ.get("HERMES_HOME", Path.home() / ".hermes"))


def _workspace() -> str | None:
    ws = os.environ.get("MC_MEMGPT_WORKSPACE")
    if ws:
        return ws
    p = _hermes_home() / "mc_memgpt.json"
    if p.exists():
        try:
            return json.loads(p.read_text()).get("workspace")
        except Exception:
            return None
    return None


def _index() -> str | None:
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


def _node() -> str | None:
    for c in (os.environ.get("MC_NODE"), shutil.which("node"),
              os.path.expanduser("~/.local/node/bin/node")):
        if c and os.path.exists(c):
            return c
    return None


class McMemgptProvider(MemoryProvider):
    def __init__(self):
        self._proc = None
        self._tools = None
        self._lock = threading.Lock()
        self._n = 0
        self._err = None

    @property
    def name(self) -> str:
        return "mc_memgpt"

    def is_available(self) -> bool:
        return bool(_node() and _index() and _BRIDGE.exists())

    def initialize(self, session_id: str, **kwargs) -> None:
        self._start()

    def _start(self):
        if self._proc is not None and self._proc.poll() is None:
            return
        ws, index, node = _workspace(), _index(), _node()
        if not (ws and index and node):
            self._err = (f"mc_memgpt not configured (workspace={ws!r}, "
                         f"memory-engine index={index!r}, node={node!r})")
            self._tools = []
            return
        env = {k: v for k, v in os.environ.items() if k != "OPENAI_API_KEY"}
        env.update({"OPENCLAW_WORKSPACE": ws, "MC_MEMGPT_INDEX": index,
                    "MC_MEMGPT_DENY": ",".join(DENY)})
        log = open(_hermes_home() / "mc_memgpt.bridge.log", "a")
        self._proc = subprocess.Popen([node, str(_BRIDGE)], stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE, stderr=log, text=True,
                                      bufsize=1, env=env)
        first = self._proc.stdout.readline()
        try:
            head = json.loads(first)
        except Exception:
            head = {"fatal": f"bridge said: {first[:300]!r}"}
        if "tools" not in head:
            self._err = head.get("fatal") or "bridge failed to start"
            self._tools = []
            return
        self._tools = head["tools"]

    def system_prompt_block(self) -> str:
        return ""

    def prefetch(self, query, *, session_id=""):
        return ""

    def queue_prefetch(self, query, *, session_id=""):
        return None

    def sync_turn(self, user_content, assistant_content, *, session_id=""):
        return None

    def get_tool_schemas(self):
        if self._tools is None:
            self._start()
        return [{"name": t["name"], "description": t["description"],
                 "parameters": t["parameters"]} for t in (self._tools or [])]

    def handle_tool_call(self, tool_name, args, **kwargs) -> str:
        if self._err:
            return json.dumps({"error": self._err})
        with self._lock:
            self._start()
            if self._proc is None or self._proc.poll() is not None:
                return json.dumps({"error": "memory-engine bridge is not running"})
            self._n += 1
            self._proc.stdin.write(json.dumps({"id": self._n, "name": tool_name,
                                               "args": args or {}}) + "\n")
            self._proc.stdin.flush()
            line = self._proc.stdout.readline()
        try:
            res = json.loads(line)
        except Exception:
            return json.dumps({"error": f"bad bridge reply: {line[:200]!r}"})
        if res.get("error"):
            return json.dumps({"error": res["error"]})
        if res.get("isError"):
            return json.dumps({"error": res.get("text", "")})
        return res.get("text", "")

    def shutdown(self) -> None:
        if self._proc is not None:
            try:
                self._proc.stdin.close()
                self._proc.wait(timeout=5)
            except Exception:
                self._proc.kill()
            self._proc = None


def register(ctx) -> None:
    ctx.register_memory_provider(McMemgptProvider())
