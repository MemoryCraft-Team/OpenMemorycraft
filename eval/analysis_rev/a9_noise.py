"""Run-to-run spread and the tie threshold, from the E9 repeats (replaces tab:full-spread and the 2.4-point rule).

E9: 3 full repeats (ingest, retrieval, answering, judging) of four cells -- Mem0 and MemOS, single- and multi-turn --
on a fixed 197-question subset of the aligned 1,209 (LoCoMo 80, MemoryAgentBench 61, AMA-Bench 48, LongMemEval 4,
MemBench 4). Mem0's repeats are the guarded ones (the unguarded November repeats are shown for comparison only:
their multi-turn run 1 was hit by the Mem0 server fault).

Two things are reported:
  1. the spread of the subset score across repeats, per cell (what the pages show);
  2. the spread propagated to the 1,209-question sample. Run-to-run variance is estimated per history (the
     variance across repeats of the number of correct answers in that history, so questions that move together
     because they share an ingest stay together), summed per benchmark, pooled over the four cells, and scaled
     by the number of questions each benchmark has in the 1,209 sample. Both aggregations are given:
     question-weighted, and the unweighted mean over the five benchmarks.
Threshold: twice the propagated SD of one score (an earlier rule), and 2*sqrt(2) times it for a
difference between two independent runs.

  MC_BUNDLE_EXTRACT=<root> python3 a9_noise.py > a9_noise.out      (also writes a9_noise.json)
<root>/hostA/rev1/e9guard/r{1,2,3}/{mem0,mem0-e1}.jsonl, <root>/hostB/results/eq-var-r{1,2,3}/openclaw/{memos,memos-e1}.jsonl,
<root>/hostA/results/eq-var-r{1,2,3}/openclaw/{mem0,mem0-e1}.jsonl (November, optional), <root>/hostA/rev1/e12/eq-e0/mem0.jsonl."""
import json, os, collections, statistics as st
A = os.environ.get("MC_BUNDLE_EXTRACT", os.path.dirname(os.path.abspath(__file__)))
BENCH = ["locomo", "longmemeval", "membench", "memoryagentbench", "ama_bench"]
def fopen(p):                                  # plain file, or its .gz (the released results are compressed)
    import gzip
    return open(p, encoding="utf-8") if os.path.exists(p) else gzip.open(p + ".gz", "rt", encoding="utf-8")
def rows(p): return {(r["uid"], r["qa_id"]): r for r in (json.loads(l) for l in fopen(p) if l.strip())}
FULL = rows(f"{A}/hostA/rev1/e12/eq-e0/mem0.jsonl"); assert len(FULL) == 1209
N_FULL = collections.Counter(r["source"] for r in FULL.values())
CELLS = {"Mem0 single-turn (guarded)": [f"{A}/hostA/rev1/e9guard/r{i}/mem0.jsonl" for i in (1, 2, 3)],
         "Mem0 multi-turn (guarded)": [f"{A}/hostA/rev1/e9guard/r{i}/mem0-e1.jsonl" for i in (1, 2, 3)],
         "MemOS single-turn": [f"{A}/hostB/results/eq-var-r{i}/openclaw/memos.jsonl" for i in (1, 2, 3)],
         "MemOS multi-turn": [f"{A}/hostB/results/eq-var-r{i}/openclaw/memos-e1.jsonl" for i in (1, 2, 3)]}
NOV = {"Mem0 single-turn (November, no guard)": [f"{A}/hostA/results/eq-var-r{i}/openclaw/mem0.jsonl" for i in (1, 2, 3)],
       "Mem0 multi-turn (November, no guard)": [f"{A}/hostA/results/eq-var-r{i}/openclaw/mem0-e1.jsonl" for i in (1, 2, 3)]}
ok = lambda r: bool(r) and r.get("ok") and r.get("judge_correct") is not None
c = lambda r: 1.0 if r["judge_correct"] else 0.0

def load(paths):
    R = [rows(p) for p in paths]
    keys = sorted(k for k in set.intersection(*[set(x) for x in R]) if all(ok(x[k]) for x in R))   # judged in every repeat
    return R, keys
def weighted(R, keys): return 100 * sum(c(R[k]) for k in keys) / len(keys)
def unweighted(R, keys):
    per = collections.defaultdict(list)
    for k in keys: per[R[k]["source"]].append(c(R[k]))
    return 100 * st.mean(st.mean(v) for v in per.values())

OUT = {"cells": {}, "n_full": dict(N_FULL)}
print("== 1. spread of the 197-question subset score across 3 repeats")
print(f"{'cell':40}{'n':>5}  {'question-weighted':>28}{'SD':>6}   {'unweighted over benchmarks':>28}{'SD':>6}")
def report(name, paths):
    R, keys = load(paths)
    w = [weighted(x, keys) for x in R]; u = [unweighted(x, keys) for x in R]
    print(f"{name:40}{len(keys):5d}  {' / '.join('%.1f' % v for v in w):>28}{st.stdev(w):6.1f}   {' / '.join('%.1f' % v for v in u):>28}{st.stdev(u):6.1f}")
    return R, keys, w, u
VAR = collections.defaultdict(list)          # benchmark -> per-cell [sum over histories of var(correct count), n questions]
for name, paths in CELLS.items():
    R, keys, w, u = report(name, paths)
    byh = collections.defaultdict(list)
    for k in keys: byh[k[0]].append(k)
    perb = collections.defaultdict(lambda: [0.0, 0])
    for h, ks in byh.items():
        tot = [sum(c(x[k]) for k in ks) for x in R]
        b = R[0][ks[0]]["source"]; perb[b][0] += st.variance(tot); perb[b][1] += len(ks)
    for b in BENCH: VAR[b].append(perb[b])
    flips = sum(len({c(x[k]) for x in R}) > 1 for k in keys)
    OUT["cells"][name] = {"n": len(keys), "weighted": [round(v, 4) for v in w], "sd_weighted": round(st.stdev(w), 4), "unweighted": [round(v, 4) for v in u],
                          "sd_unweighted": round(st.stdev(u), 4), "questions_changing_verdict_pct": round(100 * flips / len(keys), 4),
                          "sd_from_history_variance": round(100 * (sum(v[0] for v in perb.values()) ** 0.5) / len(keys), 4)}
for name, paths in NOV.items():
    if all(os.path.exists(p) or os.path.exists(p + ".gz") for p in paths): report(name, paths)
sds = [v["sd_weighted"] for v in OUT["cells"].values()]
pooled = (sum(s * s for s in sds) / len(sds)) ** 0.5
print(f"\npooled SD of the subset score, four cells (root mean square): {pooled:.2f} points   (mean of the four SDs: {st.mean(sds):.2f})")
print("share of questions whose verdict changes between repeats: " + ", ".join(f"{n.split(' (')[0]} {v['questions_changing_verdict_pct']:.0f}%" for n, v in OUT["cells"].items()))
print("SD rebuilt from per-history variance (check on the method): " + ", ".join(f"{v['sd_from_history_variance']:.1f}" for v in OUT["cells"].values()) + "  vs direct " + ", ".join(f"{v['sd_weighted']:.1f}" for v in OUT["cells"].values()))

print("\n== 2. propagated to the aligned 1,209 questions")
print(f"{'benchmark':18}{'subset n':>9}{'1,209 n':>9}{'run-to-run variance per question (pooled)':>44}{'SD of the benchmark score on 1,209':>37}")
vq = {}
for b in BENCH:
    s = sum(v[0] for v in VAR[b]); n = sum(v[1] for v in VAR[b]); vq[b] = s / n      # variance of a history's correct count, per question
    print(f"{b:18}{VAR[b][0][1]:9d}{N_FULL[b]:9d}{vq[b]:44.3f}{100 * (vq[b] / N_FULL[b]) ** 0.5:37.2f}")
n = sum(N_FULL.values())
sd_w = 100 * (sum(N_FULL[b] * vq[b] for b in BENCH)) ** 0.5 / n
sd_u = 100 * (sum(vq[b] / N_FULL[b] for b in BENCH)) ** 0.5 / len(BENCH)
share = {b: (vq[b] / N_FULL[b]) / sum(vq[x] / N_FULL[x] for x in BENCH) for b in BENCH}
print(f"\nSD of one overall score on the 1,209 sample: question-weighted {sd_w:.2f}, unweighted over benchmarks {sd_u:.2f}")
print(f"  simple scaling of the pooled subset SD by sqrt(197/1209): {pooled * (197 / 1209) ** 0.5:.2f}")
print(f"  variance share under the unweighted mean: " + ", ".join(f"{b} {100 * share[b]:.0f}%" for b in BENCH))
print(f"threshold, twice the SD of one score (the earlier rule): question-weighted {2 * sd_w:.1f}, unweighted {2 * sd_u:.1f}")
print(f"threshold for a difference between two runs (2*sqrt(2)*SD):  question-weighted {2 * 2 ** .5 * sd_w:.1f}, unweighted {2 * 2 ** .5 * sd_u:.1f}")
print("note: LongMemEval and MemBench have 4 questions each in the subset, so their per-question variance rests on 16 question-cells; "
      "the unweighted figure is the less certain of the two.")
OUT.update({"pooled_sd_subset": round(pooled, 4), "per_question_variance": {b: round(vq[b], 4) for b in BENCH}, "sd_1209_weighted": round(sd_w, 4),
            "sd_1209_unweighted": round(sd_u, 4), "threshold_score_weighted": round(2 * sd_w, 4), "threshold_score_unweighted": round(2 * sd_u, 4),
            "threshold_diff_weighted": round(2 * 2 ** .5 * sd_w, 4), "threshold_diff_unweighted": round(2 * 2 ** .5 * sd_u, 4)})
json.dump(OUT, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "a9_noise.json"), "w"), indent=1)
