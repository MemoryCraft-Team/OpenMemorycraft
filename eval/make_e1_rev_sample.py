#!/usr/bin/env python3
"""Build the aligned E1 sample: the first E1 sample plus a top-up.

The first E1 sample (subsample_e1.py: <=40 instances per source, <=20 QA each) leaves
LongMemEval and MemBench at n=40 per cell, because each of their instances carries one
question. This keeps every instance of that sample with exactly its QA (so existing rows
stay valid under --resume and nothing already run is re-run), and adds new instances
for the sources named in --topup until each reaches its target instance count.

  python make_e1_rev_sample.py --base sample_e1.jsonl \
      --topup longmemeval=120 membench=120 --out sample_e1_rev1.jsonl \
      --check-rows ~/mc-gather/results/e1-openclaw-deepseek-deepseek-v4-flash

  --base        the first E1 sample file (what the first E1 rows were run on)
  --topup       SOURCE=N: bring SOURCE to N instances in total. New instances come from
                --in minus the base, stratified by question_type, seeded; their QA are
                thinned to --max-qa the same way subsample_e1.py does.
  --check-rows  optional: a results dir with the first *-e1.jsonl rows; reports, per
                condition, how many of its qa_ids the new sample covers. Every row
                analysed before should be covered (the superset property).

Output records keep the input order: base records first, in their base order, then the
top-up by source. Each record gets "e1_sample": "base" | "topup".
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
from pathlib import Path

from subsample_e1 import compose, thin_qa

HERE = Path(__file__).resolve().parent


def stratified_instances(pool, k, rng):
    """k instances from pool, allocated across the first QA's question_type in proportion
    to the pool (largest remainder), seeded."""
    if k >= len(pool):
        return list(pool)
    by_type = collections.defaultdict(list)
    for r in pool:
        by_type[(r["qa"][0].get("question_type") if r["qa"] else None) or "?"].append(r)
    quota = {t: k * len(v) / len(pool) for t, v in by_type.items()}
    alloc = {t: int(q) for t, q in quota.items()}
    for t in sorted(quota, key=lambda t: quota[t] - alloc[t], reverse=True)[:k - sum(alloc.values())]:
        alloc[t] += 1
    chosen = []
    for t in sorted(by_type):
        chosen += rng.sample(by_type[t], alloc[t])
    keep = {id(r) for r in chosen}
    return [r for r in pool if id(r) in keep]      # pool order, not sample order


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default=str(HERE / "sample.jsonl"),
                    help="the E0 sample the base was drawn from")
    ap.add_argument("--base", default=str(HERE / "sample_e1.jsonl"))
    ap.add_argument("--topup", nargs="*", default=[], metavar="SOURCE=N")
    ap.add_argument("--max-qa", type=int, default=20, help="QA cap per top-up instance")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(HERE / "sample_e1_rev1.jsonl"))
    ap.add_argument("--check-rows", default=None)
    args = ap.parse_args()

    full = [json.loads(l) for l in open(args.inp) if l.strip()]
    base = [json.loads(l) for l in open(args.base) if l.strip()]
    by_uid = {r["uid"]: r for r in full}

    # base records must still exist in --in with the same QA, or the paper's rows would
    # silently stop lining up with the sample
    for r in base:
        src = by_uid.get(r["uid"])
        if src is None:
            raise SystemExit(f"!! base instance {r['uid']} is not in {args.inp}")
        missing = {q["qa_id"] for q in r["qa"]} - {q["qa_id"] for q in src["qa"]}
        if missing:
            raise SystemExit(f"!! base instance {r['uid']}: qa_ids not in {args.inp}: "
                             f"{sorted(missing)[:5]}")

    targets = {}
    for t in args.topup:
        src, _, n = t.partition("=")
        if not n.isdigit():
            raise SystemExit(f"--topup wants SOURCE=N, got {t!r}")
        targets[src] = int(n)

    rng = random.Random(args.seed)
    base_uids = {r["uid"] for r in base}
    base_inst, _ = compose(base)
    out = [dict(r, e1_sample="base") for r in base]
    for src in sorted(targets):
        have = base_inst.get(src, 0)
        need = targets[src] - have
        pool = [r for r in full if r["source"] == src and r["uid"] not in base_uids]
        if need <= 0:
            print(f"[{src}] base already has {have} >= {targets[src]} instances; no top-up")
            continue
        if need > len(pool):
            print(f"[{src}] WARNING: asked for {need} new instances, only {len(pool)} left; "
                  f"taking all")
        for r in stratified_instances(pool, need, rng):
            out.append(dict(r, qa=thin_qa(r["qa"], args.max_qa, rng), e1_sample="topup"))

    bi, bq = compose(base)
    ai, aq = compose(out)
    print(f"\n{'source':18s} {'instances base→new':>20s} {'QA base→new':>16s}")
    for s in sorted(set(bi) | set(ai)):
        print(f"{s:18s} {bi.get(s, 0):>9d} → {ai.get(s, 0):<9d} {bq.get(s, 0):>6d} → {aq.get(s, 0):<6d}")
    print(f"{'TOTAL':18s} {sum(bi.values()):>9d} → {sum(ai.values()):<9d} "
          f"{sum(bq.values()):>6d} → {sum(aq.values()):<6d}")
    new_qa = sum(len(r["qa"]) for r in out if r["e1_sample"] == "topup")
    print(f"new QA to run per E1 condition: {new_qa}")

    with open(args.out, "w") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    md5 = hashlib.md5(Path(args.out).read_bytes()).hexdigest()
    print(f"\nwrote {args.out}  md5={md5}  (seed={args.seed}, max_qa={args.max_qa})")
    print("Copy this exact file to every host and compare md5sum before running.")

    if args.check_rows:
        sample_qids = {q["qa_id"] for r in out for q in r["qa"]}
        print(f"\nsuperset check against {args.check_rows}:")
        for fp in sorted(Path(args.check_rows).glob("*-e1.jsonl")):
            qids = {json.loads(l)["qa_id"] for l in open(fp) if l.strip()}
            miss = qids - sample_qids
            note = "" if not miss else f"   ({len(miss)} rows outside the sample, e.g. {sorted(miss)[:3]})"
            print(f"  {fp.stem:16s} {len(qids) - len(miss):5d}/{len(qids):<5d} covered{note}")


if __name__ == "__main__":
    main()
