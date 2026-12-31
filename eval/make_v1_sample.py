#!/usr/bin/env python3
"""Rebuild the v1 evaluation file (the aligned 1,209 questions, 308 histories) from the published sample.

    python make_v1_sample.py [--sample sample.jsonl] [--questions question_set_v1.json] [--out sample_e1_rev1.jsonl]

`sample.jsonl` is the published sample (1,811 histories); `question_set_v1.json` lists the questions of the v1 set
in file order. The output is the file every released run used; its MD5 is printed and should be
386925e7c5516f80aede1ff51b639e5f.
"""
import argparse, hashlib, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPECTED_MD5 = "386925e7c5516f80aede1ff51b639e5f"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default=str(HERE / "sample.jsonl"))
    ap.add_argument("--questions", default=str(HERE / "question_set_v1.json"))
    ap.add_argument("--out", default=str(HERE / "sample_e1_rev1.jsonl"))
    a = ap.parse_args()
    qs = json.load(open(a.questions, encoding="utf-8"))["questions"]
    order, keep, tag = [], {}, {}
    for q in qs:
        if q["uid"] not in keep:
            order.append(q["uid"]); keep[q["uid"]] = set(); tag[q["uid"]] = q.get("e1_sample", "base")
        keep[q["uid"]].add(q["qa_id"])
    inst = {}
    with open(a.sample, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if r["uid"] in keep:
                    inst[r["uid"]] = r
    missing = [u for u in order if u not in inst]
    if missing:
        raise SystemExit(f"{len(missing)} histories of the v1 set are not in {a.sample} (first: {missing[0]})")
    n = 0
    with open(a.out, "w", encoding="utf-8") as f:
        for u in order:
            r = inst[u]
            qa = [q for q in r["qa"] if q["qa_id"] in keep[u]]
            if len(qa) != len(keep[u]):
                raise SystemExit(f"{u}: {len(keep[u]) - len(qa)} questions of the v1 set are not in the sample")
            n += len(qa)
            f.write(json.dumps(dict(r, qa=qa, e1_sample=tag[u]), ensure_ascii=False) + "\n")
    md5 = hashlib.md5(open(a.out, "rb").read()).hexdigest()
    print(f"{a.out}: {len(order)} histories, {n} questions, md5 {md5}"
          + ("  (matches the file the runs used)" if md5 == EXPECTED_MD5 else f"  (expected {EXPECTED_MD5}: the sample differs from the one the runs used)"))


if __name__ == "__main__":
    main()
