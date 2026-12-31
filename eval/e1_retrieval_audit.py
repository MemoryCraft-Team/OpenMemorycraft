#!/usr/bin/env python3
"""What did each E1 retrieval call actually return? (read-only, run on the box)

E0 pins top-k at 5 in the harness. E1 hands retrieval to the agent through each
plugin's tool, and every one of those tools takes an agent-chosen result count
(mem0 `limit` up to 20, supermemory `limit` unbounded, memos `top_k`). So the two
regimes can differ in per-call breadth as well as in who issues the call. This
reads the saved session copies and reports, per condition:

  - the result count the agent requested per call (limit / top_k; "default" if unset)
  - the result count the tool returned ("Found N relevant memories" when printed)
  - the size of each tool result (chars, ~tokens at 4 chars/token) -- the realised
    injected payload the paper needs and the trace never recorded

  python e1_retrieval_audit.py results/e1-openclaw-deepseek-deepseek-v4-flash \
      --conds mem0-e1 supermemory-e1 memos-e1
"""
import argparse
import collections
import glob
import json
import os
import re
import statistics

from e1_trace import RETRIEVAL_TOOL_NAMES, _is_tool_call, _is_tool_result, _tool_name

FOUND = re.compile(r"Found\s+(\d+)\s+(?:relevant\s+)?memor", re.I)


def _text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(c.get("text", "")) for c in content if isinstance(c, dict))
    return ""


def _args(obj):
    a = obj.get("arguments", obj.get("input", obj.get("args")))
    if isinstance(a, str):
        try:
            a = json.loads(a)
        except Exception:
            a = {}
    return a if isinstance(a, dict) else {}


def walk(obj, calls, results):
    if isinstance(obj, dict):
        if _is_tool_result(obj):
            name = obj.get("toolName") or _tool_name(obj) or ""
            results.append((name, _text(obj.get("content"))))
        elif _is_tool_call(obj):
            name = _tool_name(obj) or ""
            if name in RETRIEVAL_TOOL_NAMES:
                a = _args(obj)
                k = a.get("limit", a.get("top_k", a.get("topK")))
                calls.append((name, k))
        for v in obj.values():
            walk(v, calls, results)
    elif isinstance(obj, list):
        for v in obj:
            walk(v, calls, results)


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="results dir whose transcripts/openclaw/<cond>/sessions/ hold the copies")
    ap.add_argument("--conds", nargs="+", default=["mem0-e1", "supermemory-e1", "memos-e1"])
    args = ap.parse_args()

    for cond in args.conds:
        files = glob.glob(os.path.join(args.root, "**", "transcripts", "openclaw", cond,
                                       "sessions", "*.jsonl"), recursive=True)
        req = collections.Counter()
        found, chars, per_q_calls = [], [], []
        for fp in files:
            calls, results = [], []
            for line in open(fp, errors="replace"):
                try:
                    walk(json.loads(line), calls, results)
                except Exception:
                    continue
            per_q_calls.append(len(calls))
            for _, k in calls:
                req["default" if k is None else str(k)] += 1
            for name, txt in results:
                if name and name not in RETRIEVAL_TOOL_NAMES:
                    continue
                chars.append(len(txt))
                m = FOUND.search(txt)
                if m:
                    found.append(int(m.group(1)))
        print(f"\n== {cond}: {len(files)} session copies, {sum(per_q_calls)} retrieval calls ==")
        if not files:
            print("   no session copies found under this root")
            continue
        print("   requested per call:", dict(req.most_common()))
        if found:
            print(f"   returned per call : median={statistics.median(found)}  "
                  f"p90={pct(found, .9)}  max={max(found)}  (n={len(found)})")
        if chars:
            print(f"   result size/call  : median={statistics.median(chars):.0f} chars "
                  f"(~{statistics.median(chars)/4:.0f} tok)  p90={pct(chars, .9)} chars")
        print(f"   calls per question: median={statistics.median(per_q_calls)}  "
              f"p90={pct(per_q_calls, .9)}")


if __name__ == "__main__":
    main()
