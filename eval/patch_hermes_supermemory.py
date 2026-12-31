#!/usr/bin/env python3
"""Point Hermes's supermemory provider at /v3/search for self-hosted deployments.

The plugin's `search_memories` calls `client.search.memories(...)`, which posts to
`/v4/search` -- the *extracted-memories* index. A self-hosted supermemory server stores
the documents we ingest via `/v3/documents` but never runs the extraction pass, so /v4 is
empty and every recall returns nothing (the agent reports "zero memories stored" while
`/v3/search` on the same containerTag returns hundreds of documents). `search_mode` does
not change this: all three values are body fields on the same /v4 route.

This rewrites that one call to POST `/v3/search` directly, which is the route the harness
and the OpenClaw adapter already use, so all three read paths hit the same index.

Idempotent; keeps a .bak on first run.

  python patch_hermes_supermemory.py            # patch
  python patch_hermes_supermemory.py --check    # report status only
  python patch_hermes_supermemory.py --revert   # restore the .bak
"""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

MARK = "# --- MemoryCraft patch: self-hosted /v3/search ---"

ANCHOR = """        response = self._client.search.memories(**kwargs)"""

REPLACEMENT = '''        {mark}
        # /v4/search (what search.memories posts to) indexes EXTRACTED memories, which a
        # self-hosted server never populates; /v3/search indexes the ingested documents.
        import json as _json, urllib.request as _rq
        _body = _json.dumps({{"q": query, "containerTag": tag, "limit": limit,
                             "threshold": 0.3}}).encode()
        _req = _rq.Request(self._base_url.rstrip("/") + "/v3/search", data=_body,
                           headers={{"Authorization": f"Bearer {{self._api_key}}",
                                    "Content-Type": "application/json",
                                    "x-sm-source": "hermes"}}, method="POST")
        with _rq.urlopen(_req, timeout=self._timeout + 3) as _r:
            _data = _json.load(_r)
        return [{{"id": _it.get("id", ""),
                 "memory": _it.get("content") or _it.get("memory") or "",
                 "similarity": _it.get("similarity"),
                 "updated_at": _it.get("updated_at") or _it.get("updatedAt"),
                 "metadata": _it.get("metadata")}}
                for _it in (_data.get("results") or [])
                if (_it.get("content") or _it.get("memory"))]
        # --- unreachable below: original cloud path kept for reference ---
        response = self._client.search.memories(**kwargs)'''.format(mark=MARK)

# `self._api_key` is set in the plugin's __init__; `self._base_url` too. Both exist.


def plugin_path():
    home = os.environ.get("HERMES_HOME", os.path.expanduser("~/.hermes"))
    return Path(home) / "hermes-agent" / "plugins" / "memory" / "supermemory" / "__init__.py"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--revert", action="store_true")
    args = ap.parse_args()

    p = plugin_path()
    if not p.exists():
        raise SystemExit(f"supermemory provider not found at {p}\n"
                         f"(install Hermes and run `hermes config set memory.provider supermemory`)")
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
    if ANCHOR not in src:
        raise SystemExit(f"anchor not found in {p} — the plugin version changed; "
                         f"inspect `search_memories` and update ANCHOR in this script")

    if not bak.exists():
        shutil.copy(p, bak)
    p.write_text(src.replace(ANCHOR, REPLACEMENT, 1))
    print(f"patched {p}\nbackup at {bak}\nrecall now reads /v3/search on the configured base_url")


if __name__ == "__main__":
    main()
