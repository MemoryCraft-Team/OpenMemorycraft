"""A10: the side checks that the paper, the supplement and the letter quote outside the main tables, each with the
SAME kind of interval as everything else: a paired bootstrap that resamples HISTORIES (4,000 resamples, 95%).

  1. oracle evidence against full context and no history (the evidence-labelled questions of the released suite)
  2. Mem0 with and without session dates at ingestion (LoCoMo)
  3. the two baselines under the newer release of the first framework against the main (older-release) ones
  4. the isolated fixes that the supplement's table of fixes and the letter list beside the paper's control table
     (the rows that a5_before_after.py does not compute)

Until 25 Dec these numbers were typed in from one-off computations, several of which resampled questions; the
intervals printed here replace them. "pooled" = over all questions compared; "unweighted" = mean of the per-benchmark
differences, histories resampled within each benchmark (as a1b_stats.py does for the paper's overall figures).

  export MC_BUNDLE_EXTRACT=<root of the results bundle>     # needs hostA/rev1/{e7,e22,e13b,...} and july/
  python3 a10_side_checks.py > a10_side_checks.out          (also writes a10_side_checks.json)"""
import collections, gzip, json, os
import numpy as np
A = os.environ.get("MC_BUNDLE_EXTRACT", os.path.dirname(os.path.abspath(__file__)))
H = "hostA" if os.path.isdir(f"{A}/hostA") else "hostA"
E, R1, RES, J = f"{A}/{H}/rev1/e12", f"{A}/{H}/rev1", f"{A}/{H}/results", f"{A}/july/mc-gather/results"
B = 4000
def fopen(p): return open(p, encoding="utf-8") if os.path.exists(p) else gzip.open(p + ".gz", "rt", encoding="utf-8")
_c = {}
def rows(p):
    if p not in _c: _c[p] = {(r["uid"], r["qa_id"]): r for r in (json.loads(l) for l in fopen(p) if l.strip())}
    return _c[p]
def have(*ps): return all(os.path.exists(p) or os.path.exists(p + ".gz") for p in ps)
answered = lambda r: bool(r) and r.get("ok")
judged = lambda r: answered(r) and r.get("judge_correct") is not None
VAL = {"judge": (judged, lambda r: 100.0 if r["judge_correct"] else 0.0), "f1": (answered, lambda r: 100.0 * (r.get("f1") or 0.0))}

def compare(pa, pb, keys=None, metric="judge", agg="pooled"):
    """mean(b) - mean(a) on the questions both have; {'a','b','d','lo','hi','n','histories'}. Histories are resampled."""
    Ra, Rb = rows(pa), rows(pb); good, v = VAL[metric]
    ks = [k for k in (keys if keys is not None else Ra) if good(Ra.get(k)) and good(Rb.get(k))]
    per = collections.defaultdict(lambda: [0.0, 0.0, 0]); ben = {}
    for k in ks:
        p = per[k[0]]; p[0] += v(Ra[k]); p[1] += v(Rb[k]); p[2] += 1; ben[k[0]] = Ra[k].get("source")
    us = sorted(per); a = np.array([per[u][0] for u in us]); b = np.array([per[u][1] for u in us]); n = np.array([per[u][2] for u in us])
    rs = np.random.RandomState(0)
    if agg == "pooled" or len(set(ben.values())) == 1:
        ma, mb = a.sum() / n.sum(), b.sum() / n.sum()
        ix = rs.randint(0, len(us), size=(B, len(us))); bs = (b - a)[ix].sum(1) / n[ix].sum(1)
    else:                                                           # unweighted over benchmarks
        groups = [np.array([i for i, u in enumerate(us) if ben[u] == g]) for g in sorted(set(ben.values()))]
        ma = float(np.mean([a[g].sum() / n[g].sum() for g in groups])); mb = float(np.mean([b[g].sum() / n[g].sum() for g in groups]))
        parts = []
        for g in groups:
            ix = g[rs.randint(0, len(g), size=(B, len(g)))]; parts.append((b - a)[ix].sum(1) / n[ix].sum(1))
        bs = np.mean(np.array(parts), axis=0)
    bs = np.sort(bs)
    return {"a": float(ma), "b": float(mb), "d": float(mb - ma), "lo": float(bs[int(.025 * B)]), "hi": float(bs[int(.975 * B) - 1]), "n": int(n.sum()), "histories": len(us)}
def show(label, r):
    print(f"  {label:66s} {r['a']:5.1f} -> {r['b']:5.1f}  {r['d']:+5.1f} [{r['lo']:+.1f}, {r['hi']:+.1f}]  n={r['n']} in {r['histories']} histories")
OUT = {}
def do(key, label, pa, pb, **kw):
    if not have(pa, pb): print(f"  {label:66s} (rows not in this copy of the results)"); return
    OUT[key] = compare(pa, pb, **kw); show(label, OUT[key])

ALIGNED = sorted(rows(f"{E}/eq-e0/mem0.jsonl")); SRC = {k: r["source"] for k, r in rows(f"{E}/eq-e0/mem0.jsonl").items()}
QT = {k: r.get("question_type") for k, r in rows(f"{E}/eq-e0/mem0.jsonl").items()}
of = lambda *b: [k for k in ALIGNED if SRC[k] in b]

print("1. Oracle evidence (the model is given only the gold evidence), judge accuracy")
O, FC, NH = f"{R1}/e7/oracle-evidence.jsonl", f"{E}/rev1-e0/baseline-fullcontext.jsonl", f"{E}/rev1-e0/baseline-nohistory.jsonl"
if have(O, FC, NH):
    KO = sorted(rows(O))
    do("oracle|fullctx|pooled", "oracle - full context, pooled over the questions", FC, O, keys=KO)
    do("oracle|fullctx|unweighted", "oracle - full context, unweighted over the three benchmarks", FC, O, keys=KO, agg="unweighted")
    do("oracle|nohist|pooled", "oracle - no history, pooled", NH, O, keys=KO)
    for b in sorted({rows(O)[k]["source"] for k in KO}):
        do(f"oracle|fullctx|{b}", f"oracle - full context, {b}", FC, O, keys=[k for k in KO if rows(O)[k]["source"] == b])

# of each system's wrong harness-issued answers (main configuration), the share the oracle condition answers correctly
EV = f"{A}/retrieval_evidence/single.jsonl.gz" if os.path.exists(f"{A}/retrieval_evidence/single.jsonl.gz") else os.path.join(os.path.dirname(os.path.abspath(__file__)), "retrieval_evidence", "single.jsonl.gz")
if have(O) and os.path.exists(EV):
    UNANS = {tuple(q["id"].split("|")): q["u"] for q in (json.loads(l) for l in gzip.open(EV, "rt"))}       # question has no answer in the history
    RO = rows(O); res = {}
    for label, keep in (("answerable questions with labelled evidence", lambda k: UNANS.get(k) is False), ("all questions with labelled evidence", lambda k: k in UNANS)):
        ks = [k for k in ALIGNED if keep(k) and judged(RO.get(k))]; sh = {}
        for s_ in ("hindsight", "supermemory", "memos", "memgpt", "mem0"):
            Rs = rows(f"{E}/eq-e0/{'memgpt-e0' if s_ == 'memgpt' else s_}.jsonl"); wrong = [k for k in ks if judged(Rs.get(k)) and not Rs[k]["judge_correct"]]
            sh[s_] = 100.0 * sum(bool(RO[k]["judge_correct"]) for k in wrong) / len(wrong)
        res[label] = {"n": len(ks), "share": sh}
        print(f"  oracle answers, of each system's wrong harness-issued answers ({label}, n={len(ks)}): " + ", ".join(f"{k} {v:.1f}%" for k, v in sh.items()))
    OUT["oracle|recovered_share"] = {k: {"n": v["n"], **{a: round(b, 4) for a, b in v["share"].items()}} for k, v in res.items()}
print("2. Mem0 with session dates at ingestion (LoCoMo), judge accuracy; a = without dates, b = with dates")
U, D = f"{R1}/e22/undated/mem0.jsonl", f"{R1}/e22/dated/mem0.jsonl"
if have(U, D):
    KD = sorted(rows(D)); TIME = [k for k in KD if (rows(D)[k].get("question_type") == "temporal")]
    do("dates|all", "all LoCoMo questions", U, D, keys=KD)
    do("dates|time", "time questions only", U, D, keys=TIME)
    if have(FC):
        g, v = VAL["judge"]; x = [v(rows(FC)[k]) for k in TIME if g(rows(FC).get(k))]
        OUT["dates|time|fullctx"] = {"score": sum(x) / len(x), "n": len(x)}; print(f"  full context on the same time questions: {sum(x)/len(x):.1f} (n={len(x)})")

print("3. Baselines under the newer release of the first framework, a = older release (the paper's baselines), b = newer")
for which in ("nohistory", "fullcontext"):
    a, b = f"{E}/rev1-e0/baseline-{which}.jsonl", f"{R1}/e13b/e13b-deepseek-v4-flash/baseline-{which}.jsonl"
    do(f"release|{which}|pooled", f"{which}, question-weighted over the 1,209", a, b, keys=ALIGNED)
    do(f"release|{which}|unweighted", f"{which}, unweighted over the five benchmarks", a, b, keys=ALIGNED, agg="unweighted")
for reg, a, b in (("harness-issued", f"{E}/eq-e0/mem0.jsonl", f"{R1}/e13c/e13c-deepseek-v4-flash/mem0.jsonl"),
                  ("agent-issued", f"{E}/eq-e1/mem0-e1.jsonl", f"{R1}/e13c/e13c-deepseek-v4-flash/mem0-e1.jsonl")):   # Mem0 as it stood on 9 Dec, before the store check
    do(f"release|mem0|{reg}|pooled", f"Mem0 {reg}, question-weighted", a, b, keys=ALIGNED)
    do(f"release|mem0|{reg}|unweighted", f"Mem0 {reg}, unweighted", a, b, keys=ALIGNED, agg="unweighted")
    do(f"release|mem0|{reg}|locomo", f"Mem0 {reg}, LoCoMo (the rerun's servers had the fault of the store check)", a, b, keys=of("locomo"))

print("3b. Mem0 once more under the newer release, this time with the store check (run of 30 Dec), a = the reported cell, b = this rerun")
print("    (accuracy only: other providers served the backbone on that day, so the rerun's token cost is not comparable)")
_here = os.path.dirname(os.path.abspath(__file__))
def _guarded(sub, f):                 # a judged working copy next to this script, if there is one; else the rows in the results
    w = os.path.join(_here, "e13g_mem0", sub, f); return w if os.path.exists(w) else f"{R1}/e13g/e13g-deepseek-v4-flash/{f}"
for reg, sub, f, a, first in (("harness-issued", "harness", "mem0.jsonl", f"{E}/eq-e0/mem0.jsonl", f"{R1}/e13c/e13c-deepseek-v4-flash/mem0.jsonl"),
                              ("agent-issued", "agent", "mem0-e1.jsonl", f"{R1}/e1guard/mem0-e1.jsonl", f"{R1}/e13c/e13c-deepseek-v4-flash/mem0-e1.jsonl")):
    b = _guarded(sub, f)
    if not have(a, b): print(f"  Mem0 {reg}: (rows not in this copy of the results)"); continue
    for metric, tag in (("judge", ""), ("f1", ", token F1")):
        if not any(VAL[metric][0](r) for r in rows(b).values()): print(f"  Mem0 {reg}{tag}: (the rerun's rows carry no verdict yet)"); continue
        k = f"release|mem0-guarded|{reg}" + ("" if metric == "judge" else "|f1")
        do(f"{k}|unweighted", f"Mem0 {reg}, unweighted{tag}", a, b, keys=ALIGNED, agg="unweighted", metric=metric)
        do(f"{k}|pooled", f"Mem0 {reg}, question-weighted{tag}", a, b, keys=ALIGNED, metric=metric)
        for bn in ("ama_bench", "memoryagentbench", "locomo", "longmemeval", "membench"):
            do(f"{k}|{bn}", f"Mem0 {reg}, {bn}{tag}", a, b, keys=of(bn), metric=metric)
        do(f"{k}|locomo-against-first-rerun", f"Mem0 {reg}, LoCoMo, a = the first rerun (no store check){tag}", first, b, keys=of("locomo"), metric=metric)
_gh, _ga = _guarded("harness", "mem0.jsonl"), _guarded("agent", "mem0-e1.jsonl")     # the regime effect inside this rerun (a = harness-issued, b = agent-issued), beside the reported cells'
if have(_gh, _ga) and all(any(VAL["judge"][0](r) for r in rows(p).values()) for p in (_gh, _ga)):
    for agg, lab in (("unweighted", "unweighted"), ("pooled", "question-weighted")):
        do(f"release|mem0-guarded|regime|{agg}", f"Mem0, agent-issued minus harness-issued inside this rerun, {lab}", _gh, _ga, keys=ALIGNED, agg=agg)
        do(f"release|mem0-guarded|regime-reported|{agg}", f"Mem0, the same for the reported cells, {lab}", f"{E}/eq-e0/mem0.jsonl", f"{R1}/e1guard/mem0-e1.jsonl", keys=ALIGNED, agg=agg)
    # the other four systems against Mem0 (main configuration, unweighted), with the reported Mem0 cell and with this rerun's in its place
    _others = {"harness-issued": {"hindsight": f"{E}/eq-e0/hindsight.jsonl", "supermemory": f"{E}/eq-e0/supermemory.jsonl", "memos": f"{E}/eq-e0/memos.jsonl", "memgpt": f"{E}/eq-e0/memgpt-e0.jsonl"},
               "agent-issued": {"hindsight": f"{E}/eq-e1/hindsight-e1.jsonl", "supermemory": f"{E}/eq-e1/supermemory-e1.jsonl", "memos": f"{E}/rev1-e1/memos-e1.jsonl", "memgpt": f"{E}/rev1-e1/memgpt-e1.jsonl"}}
    for reg, rep, rer in (("harness-issued", f"{E}/eq-e0/mem0.jsonl", _gh), ("agent-issued", f"{R1}/e1guard/mem0-e1.jsonl", _ga)):
        for o, po in _others[reg].items():
            do(f"release|mem0-guarded|pairs|{reg}|{o}-minus-mem0|reported", f"{o} minus Mem0, {reg}, reported Mem0 cell", rep, po, keys=ALIGNED, agg="unweighted")
            do(f"release|mem0-guarded|pairs|{reg}|{o}-minus-mem0|rerun", f"{o} minus Mem0, {reg}, this rerun's Mem0 cell", rer, po, keys=ALIGNED, agg="unweighted")

print("4. Isolated fixes (a = with the defect, b = after the fix), same questions")
JM = f"{J}/e1-openclaw-deepseek-deepseek-v4-flash/mem0-e1.jsonl"
do("fix|hidden-injection|locomo", "hidden injection: Mem0 agent-issued, LoCoMo", JM, f"{E}/rev1-e1/mem0-e1.jsonl", keys=of("locomo"))
do("fix|reversed-ranking|agent|locomo", "reversed ranking: Mem0 agent-issued, LoCoMo", f"{E}/rev1-e1/mem0-e1.jsonl", f"{E}/eq-e1/mem0-e1.jsonl", keys=of("locomo"))
M0, M1 = f"{E}/eq-e1m/mem0-e1m.jsonl", f"{R1}/e16guard/mem0-e1m.jsonl"
do("fix|lost-memories|matched|locomo", "lost memories: Mem0 matched tool, LoCoMo", M0, M1, keys=of("locomo"))
do("fix|lost-memories|matched|unweighted", "lost memories: Mem0 matched tool, unweighted overall", M0, M1, keys=ALIGNED, agg="unweighted")
do("fix|lost-memories|matched|pooled", "lost memories: Mem0 matched tool, question-weighted overall", M0, M1, keys=ALIGNED)
H0, H1 = f"{E}/eq-hermes/mem0-e1.jsonl", f"{R1}/hermesguard/mt/mem0-e1.jsonl"
do("fix|lost-memories|hermes-agent|mab", "lost memories: Mem0 agent-issued under Hermes, MemoryAgentBench", H0, H1, keys=of("memoryagentbench"))
do("fix|lost-memories|hermes-agent|unweighted", "lost memories: Mem0 agent-issued under Hermes, unweighted overall", H0, H1, keys=ALIGNED, agg="unweighted")
do("fix|lost-memories|hermes-agent|pooled", "lost memories: Mem0 agent-issued under Hermes, question-weighted", H0, H1, keys=ALIGNED)
G0, G1 = f"{E}/eq-e1/mem0-e1.jsonl", f"{R1}/e1guard/mem0-e1.jsonl"
do("fix|lost-memories|main-agent|unweighted", "lost memories: Mem0 agent-issued, main configuration, unweighted", G0, G1, keys=ALIGNED, agg="unweighted")
do("fix|lost-memories|main-agent|pooled", "lost memories: Mem0 agent-issued, main configuration, question-weighted", G0, G1, keys=ALIGNED)
HS0, HS1 = f"{E}/eq-hermes/mem0.jsonl", f"{R1}/hermesguard/st/mem0.jsonl"
do("fix|lost-memories|hermes-harness|unweighted", "lost memories: Mem0 harness-issued under Hermes, unweighted", HS0, HS1, keys=ALIGNED, agg="unweighted")
print("   long sessions not split at ingest (token F1: the run before the fix was never judged)")
do("fix|unsplit|harness|ama+mab|f1", "Mem0 harness-issued, AMA-Bench and MemoryAgentBench, token F1", f"{RES}/eq-e0/mem0.jsonl.unsplit", f"{E}/eq-e0/mem0.jsonl",
   keys=of("ama_bench", "memoryagentbench"), metric="f1")
do("fix|unsplit|harness|mab|f1", "Mem0 harness-issued, MemoryAgentBench, token F1", f"{RES}/eq-e0/mem0.jsonl.unsplit", f"{E}/eq-e0/mem0.jsonl", keys=of("memoryagentbench"), metric="f1")
json.dump({k: {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items()} for k, v in OUT.items()},
          open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "a10_side_checks.json"), "w"), indent=1)
