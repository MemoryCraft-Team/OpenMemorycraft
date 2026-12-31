"""A5: the first runs of the main cells (July 2026) against the cells after all fixes, on the questions both answered,
judge accuracy, paired cluster bootstrap over histories. From the bundle (mc-gather = July runs)."""
import json, os, random, collections
A = os.environ.get("MC_BUNDLE_EXTRACT", os.path.dirname(os.path.abspath(__file__))); E = f"{A}/hostA/rev1/e12"; R1 = f"{A}/hostA/rev1"; J = f"{A}/july/mc-gather/results"
def fopen(p):                                  # plain file, or its .gz (the released results are compressed)
    import gzip
    return open(p, encoding="utf-8") if os.path.exists(p) else gzip.open(p + ".gz", "rt", encoding="utf-8")
def rows(p): return {(r["uid"], r["qa_id"]): r for r in (json.loads(l) for l in fopen(p) if l.strip())}
KEYS = sorted(rows(f"{E}/eq-e0/mem0.jsonl")); SRC = {k: r["source"] for k, r in rows(f"{E}/eq-e0/mem0.jsonl").items()}
ok = lambda r: bool(r) and r.get("ok") and r.get("judge_correct") is not None
c = lambda r: 1.0 if r["judge_correct"] else 0.0
random.seed(0)
def cmp(pa, pb, src=None):
    Ra, Rb = rows(pa), rows(pb)
    per = collections.defaultdict(lambda: [0.0, 0.0, 0])
    for k in KEYS:
        if src and SRC[k] != src: continue
        if ok(Ra.get(k)) and ok(Rb.get(k)):
            v = per[k[0]]; v[0] += c(Ra[k]); v[1] += c(Rb[k]); v[2] += 1
    us = sorted(per); n = sum(per[u][2] for u in us)
    a = 100 * sum(per[u][0] for u in us) / n; b = 100 * sum(per[u][1] for u in us) / n
    bs = []
    for _ in range(4000):
        s = m = 0
        for u in (random.choice(us) for _ in us): s += per[u][1] - per[u][0]; m += per[u][2]
        bs.append(100 * s / m)
    bs.sort(); return f"{a:5.1f} -> {b:5.1f}  {b-a:+5.1f} [{bs[100]:+.1f}, {bs[3899]:+.1f}]  n={n}"
OC0, OC1 = f"{J}/e0-openclaw-deepseek-deepseek-v4-flash", f"{J}/e1-openclaw-deepseek-deepseek-v4-flash"
PAIRS = [
 ("no history (tools open -> memory-free, no tools)", f"{OC0}/baseline-nohistory.jsonl", f"{E}/rev1-e0/baseline-nohistory.jsonl"),
 ("full context", f"{OC0}/baseline-fullcontext.jsonl", f"{E}/rev1-e0/baseline-fullcontext.jsonl"),
 ("Mem0 single (ranking inverted, whole sessions -> fixed)", f"{OC0}/mem0.jsonl", f"{E}/eq-e0/mem0.jsonl"),
 ("Mem0 multi (hidden auto-recall, inverted ranking -> clean, guarded)", f"{OC1}/mem0-e1.jsonl", f"{R1}/e1guard/mem0-e1.jsonl"),
 ("Supermemory single", f"{OC0}/supermemory.jsonl", f"{E}/eq-e0/supermemory.jsonl"),
 ("Supermemory multi", f"{OC1}/supermemory-e1.jsonl", f"{E}/eq-e1/supermemory-e1.jsonl"),
 ("MemOS single", f"{OC0}/memos.jsonl", f"{E}/eq-e0/memos.jsonl"),
 ("MemOS multi", f"{OC1}/memos-e1.jsonl", f"{E}/rev1-e1/memos-e1.jsonl"),
 ("Hindsight single (budget 4,096 -> 1,024 tokens)", f"{OC0}/hindsight.jsonl", f"{E}/eq-e0/hindsight.jsonl"),
 ("MemGPT single (stand-in search -> its own search)", f"{OC0}/memgpt-e0.jsonl", f"{E}/eq-e0/memgpt-e0.jsonl"),
]
for name, a, b in PAIRS:
    print(f"{name}\n     all     {cmp(a, b)}")
    for s in ("locomo", "memoryagentbench") if ("Mem0" in name or "no history" in name) else ():
        print(f"     {s:8s}{cmp(a, b, s)}")
# regime effect for Mem0 on LoCoMo in the first runs
print("Mem0 LoCoMo regime effect, first runs:", cmp(f"{OC0}/mem0.jsonl", f"{OC1}/mem0-e1.jsonl", "locomo"))
print("Mem0 LoCoMo regime effect, clean    :", cmp(f"{E}/eq-e0/mem0.jsonl", f"{R1}/e1guard/mem0-e1.jsonl", "locomo"))
print("Mem0 MAB multi vs its floor, first runs:", cmp(f"{OC0}/baseline-nohistory.jsonl", f"{OC1}/mem0-e1.jsonl", "memoryagentbench"))
print("Mem0 MAB multi vs its floor, clean    :", cmp(f"{E}/rev1-e0/baseline-nohistory.jsonl", f"{R1}/e1guard/mem0-e1.jsonl", "memoryagentbench"))
