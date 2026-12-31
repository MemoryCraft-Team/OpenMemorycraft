#!/usr/bin/env bash
# Install openclaw-memory-engine (the MemGPT-style system, conditions memgpt / memgpt-e1)
# and make its agent tools visible to OpenClaw.
#
#   bash setup_memgpt_plugin.sh            # pinned version (ME_VERSION, default 5.3.0)
#
# Why the manifest patch: OpenClaw >= 2026.7 registers a plugin's agent tools only if the
# plugin's openclaw.plugin.json declares them under `contracts.tools`; otherwise every
# registerTool() is dropped with the diagnostic "plugin must declare contracts.tools before
# registering agent tools" (dist/registry-*.js) and the plugin still loads, so nothing
# looks wrong. memory-engine 5.3.0 predates that rule and declares nothing, so the first
# memgpt-e1 pilot on hostB (2026-11-20) offered the agent `session_status` only, no memory
# tool: 0 retrievals, F1 0. Our MemOS and Supermemory copies already declare theirs.
# The tool names are read from the installed index.js, so the declaration matches the
# version actually installed. E0 (`memgpt`) does not use the plugin's tools (the harness
# ingests and recalls the archival files directly), so it is unaffected.
set -euo pipefail

VER="${ME_VERSION:-5.3.0}"
PKG="@icex-labs/openclaw-memory-engine"

find_dir() {
  for d in "$HOME"/.openclaw/npm/projects/icex-labs-openclaw-memory-engine-*/node_modules/@icex-labs/openclaw-memory-engine; do
    [ -f "$d/package.json" ] || continue
    if python3 -c "import json,sys; sys.exit(json.load(open('$d/package.json'))['version'] != '$VER')"; then
      echo "$d"; return 0
    fi
  done
  return 1
}

if D=$(find_dir); then
  echo "1) $PKG@$VER already installed: $D"
else
  echo "1) Installing $PKG@$VER…"
  openclaw plugins install "$PKG@$VER"
  D=$(find_dir) || { echo "!! installed, but no $PKG@$VER under ~/.openclaw/npm/projects"; exit 1; }
fi

echo "2) Declaring its tools in openclaw.plugin.json (contracts.tools)…"
python3 - "$D" <<'PY'
import json, pathlib, re, shutil, sys
d = pathlib.Path(sys.argv[1])
names = sorted(set(re.findall(r'name:\s*"([a-z][a-z0-9_]*)"', (d / "index.js").read_text())))
if "archival_search" not in names or len(names) < 10:
    sys.exit(f"!! could not read the tool names from {d}/index.js (got {names})")
mf = d / "openclaw.plugin.json"
orig = d / "openclaw.plugin.json.orig"
if not orig.exists():
    shutil.copy(mf, orig)                      # keep upstream's manifest next to ours
m = json.loads(orig.read_text())
m["contracts"] = {"tools": names}
mf.write_text(json.dumps(m, indent=2) + "\n")
print(f"   {len(names)} tools declared: {' '.join(names)}")
PY

echo "3) Enabling memory-engine…"
openclaw plugins enable memory-engine >/dev/null
echo "Done. The harness puts it in the memory slot and sets each worker agent's tool"
echo "policy per condition; verify with: COND=memgpt-e1 bash e1_smoke.sh"
