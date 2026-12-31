"""An independent deployment of the platform on a third stack: model size against the effect of the retrieval regime
(first seed; Qwen3.5-9B and Qwen3.5-27B; Letta, MemOS, OpenJiuwen's own memory layer; single call and tool use), on the
1,089 questions of the paper's sample that the deployment ran in both regimes (four benchmarks).

  MC_BUNDLE_EXTRACT=<root> python3 deployment_tool_stats.py > deployment_tool_stats.out    (also writes deployment_tool_stats.json)

Rows: <root>/independent_deployment/tool_use/<model>_s0/<system>[-tool].jsonl[.gz]. Each row has the paper's judge's verdict
(judge_correct) and the deployment's judge's (deployment_judge_correct, Phi-4). Scores are unweighted means over the four
benchmarks. Regime effect = tool use minus single call, with a 95% paired cluster bootstrap over histories (4,000
resamples); the size contrast is the difference between the two models' effects."""
import collections, gzip, json, os, random, statistics as st
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("MC_DEPLOYMENT_ROWS") or os.path.join(os.environ.get("MC_BUNDLE_EXTRACT", HERE), "independent_deployment")
BENCH = ["ama_bench", "locomo", "longmemeval", "memoryagentbench"]
MODELS = [("q35_9b", "Qwen3.5-9B"), ("q35_27b", "Qwen3.5-27B")]; SYS = ["memos", "letta", "openjiuwen"]
def load(m, c):
    p = f"{ROOT}/tool_use/{m}_s0/{c}.jsonl"
    f = open(p, encoding="utf-8") if os.path.exists(p) else gzip.open(p + ".gz", "rt", encoding="utf-8")
    return {(r["uid"], r["qa_id"]): r for r in (json.loads(l) for l in f if l.strip())}
D = {(m, c): load(m, c) for m, _ in MODELS for s in SYS for c in (s, s + "-tool")}
KEYS = sorted(next(iter(D.values()))); assert len(KEYS) == 1089 and all(set(v) == set(KEYS) for v in D.values())
SRC = {k: D[("q35_9b", "memos")][k]["source"] for k in KEYS}
unjudged = sum(1 for v in D.values() for r in v.values() if r["ok"] and r.get("judge_correct") is None)
def val(r, metric):
    if metric == "f1": return 100 * r["f1"]
    return 100.0 * bool(r["judge_correct"] if metric == "paper" else r["deployment_judge_correct"])      # a failed row counts as wrong
def score(rows_by_key, keys, metric):
    per = collections.defaultdict(list)
    for k in keys: per[SRC[k]].append(val(rows_by_key[k], metric))
    return st.mean(st.mean(per[b]) for b in BENCH)
HIST = collections.defaultdict(list)
for k in KEYS: HIST[k[0]].append(k)
BYB = collections.defaultdict(list)
for h in HIST: BYB[SRC[HIST[h][0]]].append(h)
def boot(fn, n=4000, seed=7):
    rnd = random.Random(seed); out = []
    for _ in range(n):
        keys = [k for b in BENCH for h in rnd.choices(BYB[b], k=len(BYB[b])) for k in HIST[h]]
        out.append(fn(keys))
    out.sort(); return [fn(KEYS), out[int(0.025 * n)], out[int(0.975 * n) - 1]]
OUT = {"n_questions": len(KEYS), "histories": len(HIST), "rows_without_verdict": unjudged, "cells": {}, "regime_effect": {}, "size_contrast": {}}
metrics = ["paper", "deployment", "f1"]; LAB = {"paper": "paper", "deployment": "deploy", "f1": "f1"}
print(f"questions {len(KEYS)}, histories {len(HIST)}, answered rows without a verdict of the paper's judge: {unjudged}")
print("columns: judge accuracy by the paper's judge, by the deployment's judge, token F1 (all unweighted over the four benchmarks)")
print(f"{'model':12s} {'system':11s} {'regime':7s} " + " ".join(f"{LAB[m]:>6s}" for m in metrics) + "  searches  >1 search  model calls  answered")
for m, mn in MODELS:
    for s in SYS:
        for c, reg in ((s, "single"), (s + "-tool", "tool")):
            rows = D[(m, c)]; n = len(rows)
            sr = [rows[k].get("n_searches") or 0 for k in KEYS]; lc = [rows[k].get("llm_calls") or 0 for k in KEYS]
            cell = {mt: round(score(rows, KEYS, mt), 4) for mt in metrics}
            cell.update(searches=round(st.mean(sr), 2), more_than_one=round(100 * sum(x > 1 for x in sr) / n, 1), no_search=round(100 * sum(x == 0 for x in sr) / n, 1),
                        model_calls=round(st.mean(lc), 2), answered=sum(1 for k in KEYS if rows[k]["ok"]), hit_limit=sum(1 for k in KEYS if rows[k].get("hit_limit")))
            OUT["cells"][f"{m}|{c}"] = cell
            print(f"{mn:12s} {s:11s} {reg:7s} " + " ".join(f"{cell[mt]:6.1f}" for mt in metrics) + f"  {cell['searches']:8.2f}  {cell['more_than_one']:8.1f}%  {cell['model_calls']:11.2f}  {cell['answered']:8d}")
print("\nregime effect (tool use minus single call), 95% paired bootstrap over histories; * = the interval excludes zero")
for mt in metrics:
    for m, mn in MODELS:
        for s in SYS:
            e = boot(lambda keys: score(D[(m, s + "-tool")], keys, mt) - score(D[(m, s)], keys, mt))
            OUT["regime_effect"][f"{mt}|{m}|{s}"] = [round(x, 4) for x in e]
            print(f"  {LAB[mt]:6s} {mn:12s} {s:11s} {e[0]:+6.1f} [{e[1]:+.1f}, {e[2]:+.1f}]{'' if e[1] <= 0 <= e[2] else '  *'}")
print("\nsize contrast: regime effect of the 27B model minus that of the 9B model")
for mt in metrics:
    for s in SYS:
        e = boot(lambda keys: (score(D[("q35_27b", s + "-tool")], keys, mt) - score(D[("q35_27b", s)], keys, mt)) - (score(D[("q35_9b", s + "-tool")], keys, mt) - score(D[("q35_9b", s)], keys, mt)))
        OUT["size_contrast"][f"{mt}|{s}"] = [round(x, 4) for x in e]
        print(f"  {LAB[mt]:6s} {s:11s} {e[0]:+6.1f} [{e[1]:+.1f}, {e[2]:+.1f}]{'' if e[1] <= 0 <= e[2] else '  *'}")
json.dump(OUT, open(f"{HERE}/deployment_tool_stats.json", "w"), indent=1)
