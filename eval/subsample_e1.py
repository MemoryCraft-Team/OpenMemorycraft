#!/usr/bin/env python3
"""Build a smaller sample for E1 (multi-turn agent loop).

E1 runs instances SEQUENTIALLY (the plugin memory slot is global), so its wall-clock
and cost are driven by the INSTANCE count (each instance's ingest is on the critical
path) as much as by the QA count. So we cap BOTH:
  - instances per source  (bounds the serial-ingest time)
  - QA per kept instance   (bounds the answer phase)
stratified by question_type where possible, fixed seed. Every kept qa_id is a subset
of the E0 sample, so E1-E0 is computed on the intersection (sample alignment).

  python subsample_e1.py --in sample.jsonl --out sample_e1.jsonl \
      --max-instances 40 --max-qa 20 --seed 42
"""
from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent


def compose(recs):
    inst = collections.Counter()
    qa = collections.Counter()
    for r in recs:
        inst[r["source"]] += 1
        qa[r["source"]] += len(r["qa"])
    return inst, qa


def thin_qa(qa_list, k, rng):
    """Keep k QA, stratified by question_type, preserving original order."""
    if len(qa_list) <= k:
        return qa_list
    by_type = collections.defaultdict(list)
    for i, q in enumerate(qa_list):
        by_type[q.get("question_type") or "?"].append(i)
    # proportional per-type allocation, at least 1 per present type
    keep = set()
    types = list(by_type)
    for t in types:
        share = max(1, round(k * len(by_type[t]) / len(qa_list)))
        keep.update(rng.sample(by_type[t], min(share, len(by_type[t]))))
    # trim/pad to exactly k
    keep = list(keep)
    if len(keep) > k:
        keep = rng.sample(keep, k)
    return [q for i, q in enumerate(qa_list) if i in set(keep)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default=str(HERE / "sample.jsonl"))
    ap.add_argument("--out", dest="out", default=str(HERE / "sample_e1.jsonl"))
    ap.add_argument("--max-instances", type=int, default=40,
                    help="cap instances per source (bounds serial-ingest time)")
    ap.add_argument("--max-qa", type=int, default=20, help="cap QA per kept instance")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    recs = [json.loads(l) for l in open(args.inp) if l.strip()]
    bi, bq = compose(recs)
    rng = random.Random(args.seed)

    by_src = collections.defaultdict(list)
    for r in recs:
        by_src[r["source"]].append(r)

    out = []
    for src in sorted(by_src):
        pool = by_src[src]
        # pick instances (seeded); keep all if under the cap
        chosen = pool if len(pool) <= args.max_instances else rng.sample(pool, args.max_instances)
        for r in chosen:
            r = dict(r)
            r["qa"] = thin_qa(r["qa"], args.max_qa, rng)
            out.append(r)

    ai, aq = compose(out)
    print(f"{'source':18s} {'inst(before→after)':>22s} {'QA(before→after)':>20s}")
    for s in sorted(bi):
        print(f"{s:18s} {bi[s]:>8d} → {ai[s]:<9d} {bq[s]:>9d} → {aq[s]:<9d}")
    print(f"{'TOTAL':18s} {sum(bi.values()):>8d} → {sum(ai.values()):<9d} "
          f"{sum(bq.values()):>9d} → {sum(aq.values()):<9d}")

    with open(args.out, "w") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nwrote {args.out}  (max_instances={args.max_instances}, max_qa={args.max_qa}, seed={args.seed})")
    print("All 4 E1 systems (mem0-e1/hindsight-e1/supermemory-e1/memos-e1) use this file; "
          "E1-E0 is computed on these qa_ids' intersection with the full E0 rows.")


if __name__ == "__main__":
    main()
