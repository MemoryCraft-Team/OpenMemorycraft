#!/usr/bin/env python3
"""Pick a tiny, deterministic evaluation sample: N instances per benchmark.

Reads data_prep/unified/<source>.jsonl and writes eval/sample.jsonl (all
sources concatenated). When possible, the N picks span different question_types
so the pilot isn't all one category.

Usage:
  python sample.py            # 2 per benchmark (default)
  python sample.py --n 5
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
UNIFIED = ROOT / "data_prep" / "unified"
OUT = Path(__file__).resolve().parent / "sample.jsonl"

SOURCES = ["locomo", "longmemeval", "memoryagentbench", "ama_bench", "membench"]


def pick(records, n):
    """Deterministic spread across question_types, then by uid."""
    by_type = defaultdict(list)
    for r in records:
        qt = r["qa"][0]["question_type"] if r["qa"] else "none"
        by_type[qt].append(r)
    for k in by_type:
        by_type[k].sort(key=lambda r: r["uid"])
    chosen, types = [], sorted(by_type)
    i = 0
    while len(chosen) < n and any(by_type[t] for t in types):
        t = types[i % len(types)]
        if by_type[t]:
            chosen.append(by_type[t].pop(0))
        i += 1
    return chosen[:n]


def resolve_count(spec, total_avail):
    """spec: 'all', a float fraction (0<f<=1), or an int count."""
    if spec == "all":
        return total_avail
    f = float(spec)
    if 0 < f <= 1 and "." in str(spec):
        return max(1, round(total_avail * f))
    return int(f)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", default="2",
                    help="default per-benchmark size: int count, float fraction, or 'all'")
    ap.add_argument("--spec", default="",
                    help="per-benchmark sample size override (int count, float fraction, or 'all'), "
                         "e.g. 'membench=500,locomo=all,longmemeval=all'")
    ap.add_argument("--largest", default="",
                    help="comma list of benchmarks to pick the LARGEST instances (by total "
                         "session chars) instead of spreading across question types, e.g. 'membench'")
    args = ap.parse_args()

    overrides = {}
    for part in filter(None, (p.strip() for p in args.spec.split(","))):
        k, v = part.split("=", 1)
        overrides[k.strip()] = v.strip()
    largest = set(filter(None, (p.strip() for p in args.largest.split(","))))

    total = 0
    with OUT.open("w") as out:
        for src in SOURCES:
            fp = UNIFIED / f"{src}.jsonl"
            if not fp.exists():
                print(f"-- skip {src}: {fp} missing")
                continue
            recs = [json.loads(l) for l in fp.open()]
            n = resolve_count(overrides.get(src, args.n), len(recs))
            if src in largest:  # take the biggest-by-content instances
                recs.sort(key=lambda r: sum(len(t["content"]) for s in r["sessions"]
                                            for t in s["turns"]), reverse=True)
                chosen = recs[:n]
            else:
                chosen = pick(recs, n)
            for r in chosen:
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
            total += len(chosen)
            print(f"[{src}] picked {len(chosen)}/{len(recs)}")
    print(f"\nWrote {total} instances -> {OUT}")


if __name__ == "__main__":
    main()
