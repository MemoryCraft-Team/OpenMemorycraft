#!/usr/bin/env python3
"""What did each E0 (harness-issued) recall actually inject? (read-only, run on the box)

Earlier E0 rows carry no record of the injected memories, but the
saved session copies under <root>/transcripts/<framework>/<cond>/sessions/ hold the exact
prompt, and the direct-recall prompt wraps the memories in one fixed block
(build_mem_inject_message):

    === MEMORIES ===
    - <memory 1>
    - <memory 2>
    === END MEMORIES ===

This reads that block back and reports, per condition (and per benchmark when --sample is
given), items per call and characters per call (~tokens at 4 chars/token) -- the E0 half
of the protocol-constants table; e1_retrieval_audit.py is the E1 half. A prompt with no
block means the recall returned nothing above threshold, and counts as 0 items.

  python e0_injected_audit.py results/e0-openclaw-deepseek-deepseek-v4-flash \
      --conds mem0 supermemory memos hindsight memgpt-e0 --sample sample.jsonl

Later rows record the same numbers directly (injected_items,
injected_chars), so this is only needed for the existing E0 runs.
"""
import argparse
import collections
import glob
import json
import os
import re
import statistics

BLOCK = re.compile(r"=== MEMORIES ===\n(.*?)\n=== END MEMORIES ===", re.S)
QUESTION = re.compile(r"\nQuestion: (.*)\Z", re.S)


def first_user_text(fp):
    for line in open(fp, errors="replace"):
        try:
            o = json.loads(line)
        except Exception:
            continue
        m = o.get("message") if isinstance(o.get("message"), dict) else o
        if m.get("role") != "user":
            continue
        c = m.get("content")
        if isinstance(c, list):
            c = "\n".join(str(x.get("text", "")) for x in c if isinstance(x, dict))
        return c if isinstance(c, str) else None
    return None


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="results dir whose transcripts/<fw>/<cond>/sessions/ hold the copies")
    ap.add_argument("--framework", default="openclaw")
    ap.add_argument("--conds", nargs="+", default=["mem0", "supermemory", "memos", "hindsight", "memgpt-e0"])
    ap.add_argument("--sample", default=None, help="sample jsonl, to split by benchmark (matched on question text)")
    args = ap.parse_args()

    src_of = {}
    if args.sample:
        for line in open(args.sample):
            r = json.loads(line)
            for q in r["qa"]:
                src_of.setdefault(q["question"].strip(), r["source"])

    for cond in args.conds:
        files = glob.glob(os.path.join(args.root, "transcripts", args.framework, cond, "sessions", "*.jsonl"))
        items = collections.defaultdict(list)
        chars = collections.defaultdict(list)
        unread = 0
        for fp in files:
            txt = first_user_text(fp)
            if txt is None:
                unread += 1
                continue
            m = BLOCK.search(txt)
            lines = [l for l in m.group(1).split("\n") if l.startswith("- ")] if m else []
            q = QUESTION.search(txt)
            src = src_of.get(q.group(1).strip(), "?") if (q and src_of) else "all"
            for key in {src, "ALL"}:
                items[key].append(len(lines))
                chars[key].append(sum(len(l) - 2 for l in lines))
        print(f"\n== {cond}: {len(files)} session copies ({unread} without a user message) ==")
        if not files:
            print("   no session copies found under this root")
            continue
        for key in sorted(items, key=lambda k: (k == "ALL", k)):
            it, ch = items[key], chars[key]
            empty = sum(1 for x in it if x == 0)
            print(f"   {key:18s} n={len(it):5d}  items/call median={statistics.median(it):g} "
                  f"max={max(it)}  chars/call median={statistics.median(ch):.0f} "
                  f"(~{statistics.median(ch)/4:.0f} tok) p90={pct(ch, .9)}  empty={empty}")


if __name__ == "__main__":
    main()
