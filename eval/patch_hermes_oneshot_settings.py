#!/usr/bin/env python3
"""Make `hermes -z` (one-shot mode) read the reasoning effort and the provider routing from config.yaml.

Hermes's interactive CLI, gateway, TUI and cron all build their agent with the reasoning setting
(`agent.reasoning_effort`, resolved by hermes_constants.resolve_reasoning_config) and the OpenRouter
provider routing (`provider_routing.only / ignore / order / sort / ...`) of the config. The one-shot
path (hermes_cli/oneshot.py, the path the harness uses: frameworks.run_hermes) passes neither, so every
one-shot call goes out with Hermes's default: `reasoning: {enabled: true, effort: "medium"}` for a
reasoning model on OpenRouter, and no provider preference. Read in Hermes 0fa5e41 on 26 Dec 2026; every
Hermes session of the paper recorded `"reasoning_config": null`, while the OpenClaw cells of the same
models ran at thinking "high" with the provider pinned.

This patch adds the two settings to the one-shot constructor call, taken from the same config keys the
interactive CLI reads. With neither key set it passes nothing, so an unconfigured run is unchanged.

Idempotent; keeps a backup on first run.

  python patch_hermes_oneshot_settings.py            # patch
  python patch_hermes_oneshot_settings.py --check    # report status only
  python patch_hermes_oneshot_settings.py --revert   # restore the backup
"""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

MARK = "# --- MemoryCraft patch: one-shot reads reasoning and provider routing ---"

ANCHOR = """            fallback_model=_fb or None,
"""

REPLACEMENT = """            fallback_model=_fb or None,
            {mark}
            **_memorycraft_oneshot_settings(cfg, effective_model),
""".format(mark=MARK)

HELPER = '''

{mark}
def _memorycraft_oneshot_settings(cfg, model):
    """Constructor arguments the interactive CLI passes and one-shot mode left out: the reasoning
    setting (agent.reasoning_effort / agent.reasoning_overrides) and the OpenRouter provider routing
    (provider_routing.*). Nothing is returned for a key that is not set, so the constructor's own
    defaults apply and an unconfigured run is unchanged."""
    out = {{}}
    try:
        from hermes_constants import resolve_reasoning_config
        rc = resolve_reasoning_config(cfg, model)
        if rc is not None:
            out["reasoning_config"] = rc
    except Exception:
        pass
    pr = (cfg or {{}}).get("provider_routing") if isinstance(cfg, dict) else None
    if isinstance(pr, dict):
        for key, arg in (("only", "providers_allowed"), ("ignore", "providers_ignored"),
                         ("order", "providers_order"), ("sort", "provider_sort"),
                         ("data_collection", "provider_data_collection")):
            if pr.get(key):
                out[arg] = pr.get(key)
        if pr.get("require_parameters"):
            out["provider_require_parameters"] = True
    return out
'''.format(mark=MARK)


def plugin_path():
    home = os.environ.get("HERMES_SRC") or os.path.join(os.environ.get("HERMES_HOME_INSTALL", os.path.expanduser("~/.hermes")), "hermes-agent")
    return Path(home) / "hermes_cli" / "oneshot.py"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--revert", action="store_true")
    ap.add_argument("--file", default="", help="the oneshot.py to patch (default: $HERMES_SRC or ~/.hermes/hermes-agent)")
    args = ap.parse_args()

    p = Path(args.file) if args.file else plugin_path()
    if not p.exists():
        raise SystemExit(f"hermes_cli/oneshot.py not found at {p} (set HERMES_SRC to the Hermes clone)")
    src = p.read_text()
    bak = p.with_suffix(".py.memorycraft-bak")

    if args.revert:
        if not bak.exists():
            raise SystemExit(f"no backup at {bak}")
        shutil.copy(bak, p)
        print(f"reverted {p} from backup")
        return

    if MARK in src:
        print(f"already patched: {p}")
        return
    if args.check:
        print(f"NOT patched: {p}")
        return
    if src.count(ANCHOR) != 1 or "cfg = load_config()" not in src or "model=effective_model" not in src:
        raise SystemExit(f"anchor not found exactly once in {p} (or the names cfg / effective_model changed): "
                         f"this Hermes build differs from 0fa5e41; read _run_agent and update this script")

    if not bak.exists():
        shutil.copy(p, bak)
    p.write_text(src.replace(ANCHOR, REPLACEMENT, 1).rstrip("\n") + "\n" + HELPER)
    print(f"patched {p}\nbackup at {bak}\none-shot now reads agent.reasoning_effort and provider_routing from config.yaml")


if __name__ == "__main__":
    main()
