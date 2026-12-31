#!/usr/bin/env python3
"""What would `hermes -z ... -t <toolsets>` hand the model? Build the agent exactly the way
Hermes's one-shot mode does (hermes_cli/oneshot.py::_run_agent) and report it, WITHOUT
calling the model. This is the Hermes counterpart of the OpenClaw lockdown read-back: the
harness runs it before a Hermes condition and stops if anything beyond the allowed tools
is offered.

Run it with Hermes's own interpreter (the harness does this for you):

    HERMES_HOME=~/.hermes-mc ~/.hermes/hermes-agent/venv/bin/python hermes_probe.py -t memory

Prints one JSON object:
  tools          sorted tool names the model would be offered
  toolsets       the toolset list the agent was built with
  memory_store   True if Hermes's built-in notes (MEMORY.md / USER.md) are loaded; their
                 text then goes into every system prompt, which is how the paper's runs
                 carried one question's notes into the next
  memory_text    characters of built-in notes that would be injected
  provider       active external memory provider, if any
  hermes_home    the HERMES_HOME in effect
Why it exists: without `-t`, `hermes -z` loads the config's default CLI toolset (terminal,
files, web, session_search, memory, ...), not "no tools" as eval/frameworks.py assumed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-t", "--toolsets", default=None,
                    help="comma-separated toolsets, as passed to `hermes -z -t`; omit for "
                         "the config default")
    ap.add_argument("--model", default=os.environ.get("HERMES_MODEL", "deepseek/deepseek-v4-flash"))
    ap.add_argument("--provider", default=os.environ.get("HERMES_PROVIDER", "openrouter"))
    ap.add_argument("--list-toolsets", action="store_true",
                    help="also print every toolset name and the tools it resolves to")
    ap.add_argument("--configure", metavar="PROVIDER", default=None,
                    help="first write memory.{memory_enabled,user_profile_enabled}=false and "
                         "memory.provider=PROVIDER ('' = none) into $HERMES_HOME/config.yaml")
    args = ap.parse_args()

    agent_dir = os.environ.get("HERMES_AGENT_DIR", os.path.expanduser("~/.hermes/hermes-agent"))
    if agent_dir not in sys.path:
        sys.path.insert(0, agent_dir)

    from hermes_cli.config import load_config, save_config
    from hermes_cli.oneshot import _normalize_toolsets, _validate_explicit_toolsets
    from hermes_cli.runtime_provider import resolve_runtime_provider
    from hermes_cli.tools_config import _get_platform_tools
    from hermes_constants import get_hermes_home
    from run_agent import AIAgent

    out = {"hermes_home": str(get_hermes_home())}
    if args.list_toolsets:
        from toolsets import TOOLSETS, resolve_toolset
        out["all_toolsets"] = {n: sorted(resolve_toolset(n)) for n in sorted(TOOLSETS)}

    if args.configure is not None:
        # Built-in notes OFF in every condition: with them on, each prompt carries the
        # MEMORY.md/USER.md that earlier questions wrote (seen in all 3,060 sessions of the
        # paper's Hermes runs). Provider tools do not need them: Hermes exposes a provider's
        # tools whenever the `memory` toolset is requested (memory_provider_tools_enabled).
        cfg = load_config()
        mem = cfg.setdefault("memory", {})
        mem.update({"memory_enabled": False, "user_profile_enabled": False,
                    "provider": args.configure})
        save_config(cfg)
    cfg = load_config()
    _, err = _validate_explicit_toolsets(args.toolsets)
    if err:
        out["error"] = err.strip()
        print(json.dumps(out))
        sys.exit(2)
    toolsets = _normalize_toolsets(args.toolsets)
    if toolsets is None:                       # same fallback as oneshot: config's CLI set
        toolsets = sorted(_get_platform_tools(cfg, "cli"))
    runtime = resolve_runtime_provider(requested=args.provider, target_model=args.model)
    agent = AIAgent(api_key=runtime.get("api_key"), base_url=runtime.get("base_url"),
                    provider=runtime.get("provider"),
                    requested_provider=runtime.get("requested_provider"),
                    api_mode=runtime.get("api_mode"), model=args.model,
                    enabled_toolsets=toolsets, quiet_mode=True, platform="cli",
                    session_db=None)
    store = getattr(agent, "_memory_store", None)
    notes = 0
    if store is not None:
        for attr in ("memory_entries", "user_entries"):
            notes += sum(len(e) for e in (getattr(store, attr, None) or []))
    mm = getattr(agent, "_memory_manager", None)
    provider_tools = []
    if mm is not None:
        try:
            provider_tools = sorted({(s.get("function") or s).get("name")
                                     for s in mm.get_all_tool_schemas()} - {None})
        except Exception as e:
            out["provider_tools_error"] = str(e)
    cfg_mem = (load_config().get("memory") or {})
    out.update({
        "toolsets": toolsets,
        "tools": sorted(t["function"]["name"] for t in (agent.tools or [])
                        if isinstance(t, dict) and t.get("function")),
        "memory_store": store is not None,
        "memory_text": notes,
        "memory_config": {k: cfg_mem.get(k) for k in
                          ("memory_enabled", "user_profile_enabled", "provider")},
        "provider": [getattr(p, "name", type(p).__name__) for p in (mm.providers if mm else [])],
        "provider_tools": provider_tools,
    })
    print(json.dumps(out))
    sys.stdout.flush()
    os._exit(0)                                # skip provider/agent finalizers, like oneshot


if __name__ == "__main__":
    main()
