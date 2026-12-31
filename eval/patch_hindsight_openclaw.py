#!/usr/bin/env python3
"""Cap the recall budget OpenClaw's Hindsight agent can ask for at 4,096 tokens (equal agent
limits for every system, since 22 Nov).

OpenClaw's E1 Hindsight tool `agent_knowledge_recall` comes from
@vectorize-io/hindsight-agent-sdk 0.1.1, installed with the hindsight-openclaw plugin under
~/.openclaw/npm/projects. Its `max_tokens` parameter defaults to 1024 and has no maximum
(parseRecallMaxTokens returns any n >= 1): in the paper's run the agent raised it in 19% of
calls, up to 8,192. Hermes's `hindsight_recall` now takes the same parameter with a 4,096 cap
(mem_sys/hermes-plugins/mc_hindsight). This edits the installed SDK so both frameworks'
agents get default 1,024, max 4,096, and the same description. Two exact string
replacements in dist/index.js; the original is kept as index.js.mc-orig.

    python patch_hindsight_openclaw.py            # show each install's state (no change)
    python patch_hindsight_openclaw.py --apply    # patch (idempotent)
    python patch_hindsight_openclaw.py --undo     # restore index.js.mc-orig

A reinstall of the plugin (npm) overwrites the patch: run --apply again afterwards. The
check after --apply loads the patched module with node and reads the tool's schema back.
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys

CAP = 4096
SDK_GLOB = "~/.openclaw/npm/projects/*/node_modules/@vectorize-io/hindsight-agent-sdk"
SDK_VERSION = "0.1.1"
MARK = "/* mc-cap: MemoryCraft equal agent limits, eval/patch_hindsight_openclaw.py */"

EDITS = [
    ("""    if (!Number.isFinite(n) || n < 1)
        return DEFAULT_RECALL_MAX_TOKENS;
    return n;
}""",
     f"""    if (!Number.isFinite(n) || n < 1)
        return DEFAULT_RECALL_MAX_TOKENS;
    return Math.min(n, {CAP}); {MARK}
}}"""),
    ('description: "Token budget for recall results (default 1024).",',
     f'description: "Token budget for recall results (default 1024, max {CAP}).",'),
]

CHECK_JS = r"""
import { pathToFileURL } from "node:url";
const m = await import(pathToFileURL(process.argv[1]).href);
const tools = m.createKnowledgeTools({ apiUrl: "http://127.0.0.1:9", bankId: "mc-check" });
const t = tools.find((x) => x.name === "agent_knowledge_recall");
process.stdout.write(JSON.stringify(t.parameters.properties.max_tokens));
"""


def node_bin():
    for c in (os.environ.get("MC_NODE"), shutil.which("node"),
              os.path.expanduser("~/.local/node/bin/node")):
        if c and os.path.exists(c):
            return c
    return None


def state(js):
    s = open(js).read()
    done = sum(1 for _, new in EDITS if new in s)
    todo = sum(1 for old, _ in EDITS if old in s)
    if done == len(EDITS) and not todo:
        return "patched", s
    if todo == len(EDITS) and not done:
        return "original", s
    return f"unknown ({done} edits present, {todo} originals found: a different SDK build?)", s


def check(js):
    node = node_bin()
    if not node:
        return "no node found to check with (set MC_NODE)"
    p = subprocess.run([node, "--input-type=module", "-e", CHECK_JS, js],
                       capture_output=True, text=True, timeout=60)
    if p.returncode:
        return f"node could not load it: {p.stderr[-300:]}"
    prop = json.loads(p.stdout)
    return "ok: " + prop.get("description", "?")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--apply", action="store_true")
    g.add_argument("--undo", action="store_true")
    a = ap.parse_args()

    dirs = sorted(glob.glob(os.path.expanduser(SDK_GLOB)))
    if not dirs:
        print(f"no hindsight-agent-sdk under {SDK_GLOB}: is hindsight-openclaw installed here?")
        sys.exit(1)
    bad = 0
    for d in dirs:
        ver = json.load(open(os.path.join(d, "package.json"))).get("version")
        js = os.path.join(d, "dist", "index.js")
        orig = js + ".mc-orig"
        st, text = state(js)
        print(f"{d}\n  version {ver}, {st}")
        if ver != SDK_VERSION:
            print(f"  !! expected {SDK_VERSION}; not touching it")
            bad += 1
            continue
        if a.undo:
            if not os.path.exists(orig):
                print("  nothing to undo (no index.js.mc-orig)")
                continue
            shutil.copy2(orig, js)
            os.remove(orig)
            print(f"  restored; now {state(js)[0]}")
        elif a.apply:
            if st == "patched":
                print("  already patched; " + check(js))
                continue
            if st != "original":
                bad += 1
                continue
            if not os.path.exists(orig):
                shutil.copy2(js, orig)
            for old, new in EDITS:
                text = text.replace(old, new, 1)
            with open(js, "w") as f:
                f.write(text)
            res = check(js)
            print(f"  patched (original kept as {os.path.basename(orig)}); {res}")
            if not res.startswith("ok"):
                shutil.copy2(orig, js)
                print("  !! check failed: restored the original")
                bad += 1
        elif st == "patched":
            print("  " + check(js))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
