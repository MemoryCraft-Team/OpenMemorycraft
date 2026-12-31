#!/usr/bin/env python3
"""Down-sample LoCoMo QA in the evaluation sample (time budget), leaving every
other benchmark untouched.

Why LoCoMo only: it has just 10 instances but ~1986 QA (30% of all QA), so the
QA-answering wall-clock is dominated by it. Instances (the real small-N limit)
are all kept; we only thin the QA per instance, STRATIFIED by question_type so
no category is lost, with a fixed seed so the subset is reproducible and can be
applied identically across every condition (sample alignment).

  python subsample_locomo.py --in sample.full.jsonl --out sample.jsonl --frac 0.5 --seed 42

Default: read sample.full.jsonl (the preserved full copy), write sample.jsonl.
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
        s = r["source"]
        inst[s] += 1
        qa[s] += len(r["qa"])
    return inst, qa


def subsample_locomo(recs, frac, seed):
    """Keep round(frac * n) QA of EACH question_type within EACH locomo instance
    (at least 1 per present type), preserving original QA order."""
    rng = random.Random(seed)
    for r in recs:
        if r["source"] != "locomo":
            continue
        by_type = collections.defaultdict(list)
        for i, q in enumerate(r["qa"]):
            by_type[q.get("question_type") or "?"].append(i)
        keep = set()
        for qtype, idxs in by_type.items():
            k = max(1, round(frac * len(idxs)))
            keep.update(rng.sample(idxs, k))
        r["qa"] = [q for i, q in enumerate(r["qa"]) if i in keep]
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default=str(HERE / "sample.full.jsonl"))
    ap.add_argument("--out", dest="out", default=str(HERE / "sample.jsonl"))
    ap.add_argument("--frac", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    recs = [json.loads(l) for l in open(args.inp) if l.strip()]
    bi, bq = compose(recs)
    recs = subsample_locomo(recs, args.frac, args.seed)
    ai, aq = compose(recs)

    print(f"{'source':18s} {'inst':>6s} {'QA(before)':>11s} {'QA(after)':>10s}")
    for s in sorted(bi):
        print(f"{s:18s} {ai[s]:>6d} {bq[s]:>11d} {aq[s]:>10d}"
              + ("   <- LoCoMo thinned" if s == "locomo" else ""))
    print(f"{'TOTAL':18s} {sum(ai.values()):>6d} {sum(bq.values()):>11d} {sum(aq.values()):>10d}")

    with open(args.out, "w") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nwrote {args.out}  (frac={args.frac}, seed={args.seed}, stratified by question_type)")


if __name__ == "__main__":
    main()
