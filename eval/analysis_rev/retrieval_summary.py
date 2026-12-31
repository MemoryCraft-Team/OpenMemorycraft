"""Failure attribution from the per-question evidence record: was the evidence a question needs among what the memory
system returned, and was the answer right? (paper: the figure on question types and failure attribution; supplement.)

    MC_BUNDLE_EXTRACT=<root> python3 retrieval_summary.py   -> retrieval_summary_single.json, retrieval_summary_multi.json

Input: <root>/retrieval_evidence/{single,multi}.jsonl.gz and meta.json (or the same folder next to this script). One
line per question for the 440 questions with labelled evidence (LoCoMo, LongMemEval, MemBench); 389 have an answer
in the history, 51 do not and are left out of every rate. Per system and column the record holds whether the evidence
was returned (g), the judge's verdict (v), and for the agent-issued file the number of searches (nq); it holds no
benchmark text. The search results themselves come from the saved sessions, which are not part of the release.

"Evidence returned": for the three systems that store text verbatim (Supermemory, MemOS, MemGPT-engine), at least one
labelled evidence turn is in a returned item. Mem0 and Hindsight store rewritten facts, so a proxy is used: at least
half of the gold answer's content words appear in the returned facts.
Outcomes per answerable question: rr / rw = evidence returned, answer right / wrong; mw / mr = evidence missed, answer
wrong / right. miss_share = mw / (mw + rw): of the wrong answers, the share whose evidence was not returned."""
import collections, gzip, json, os
HERE = os.path.dirname(os.path.abspath(__file__))
A = os.environ.get("MC_BUNDLE_EXTRACT")
D = f"{A}/retrieval_evidence" if (A and os.path.isdir(f"{A}/retrieval_evidence")) else f"{HERE}/retrieval_evidence"
SYS = ["mem0", "sm", "memos", "hs", "memgpt"]; PROXY = ("hs", "mem0"); SRC = ["locomo", "longmemeval", "membench"]
NAME = {"mem0": "Mem0", "sm": "Supermemory", "memos": "MemOS", "hs": "Hindsight", "memgpt": "MemGPT"}
meta = json.load(open(f"{D}/meta.json")); NC = len(meta["columns"])
single = [json.loads(l) for l in gzip.open(f"{D}/single.jsonl.gz", "rt")]; multi = [json.loads(l) for l in gzip.open(f"{D}/multi.jsonl.gz", "rt")]
p = lambda a, b: round(100 * a / b, 4) if b else None      # four decimals: the tables round once
at = lambda x, ci: x[ci] if isinstance(x, list) else x
OUTCOME = {(1, 1): "rr", (1, 0): "rw", (0, 0): "mw", (0, 1): "mr"}
def bench_cell(tb, s):
    return {"n": tb["n"], "any": p(tb["rr"] + tb["rw"], tb["n"]), "all": None if s in PROXY else p(tb["allturns"], tb["n"]),
            "recall": None if s in PROXY else p(tb["recall"], tb["n"]), "cov": p(tb["cov"], tb["n"]), "right": p(tb["right"], tb["n"]),
            "rir": p(tb["rr"], tb["rr"] + tb["rw"]), "rim": p(tb["mr"], tb["mr"] + tb["mw"])}
def sys_cell(t, searches=False):
    o = {"n": t["n"], "rr": t["rr"], "rw": t["rw"], "mw": t["mw"], "mr": t["mr"], "retrieved": p(t["rr"] + t["rw"], t["n"]),
         "miss_share": p(t["mw"], t["mw"] + t["rw"]), "right": p(t["right"], t["n"]), "right_if_retrieved": p(t["rr"], t["rr"] + t["rw"]),
         "right_if_missed": p(t["mr"], t["mr"] + t["mw"])}
    if searches: o["searches"] = round(t["nq"] / t["n"], 2) if t["n"] else None
    return o

# ---------------- harness-issued: one search with the question
tally = collections.defaultdict(collections.Counter)
for q in single:
    for s in SYS:
        x = q["s"][s]
        for ci in range(NC):
            g, v = at(x["g"], ci), x["v"][ci]
            if g is None or v is None: continue
            o = "u" if q["u"] else OUTCOME[(g, v)]
            for b in ("all", q["src"]):
                t = tally[(s, ci, b)]; t[o] += 1
                if q["u"]: continue
                t["n"] += 1; t["right"] += v; t["cov"] += at(x["c"], ci) or 0
                if s not in PROXY and x.get("t"): t["recall"] += x["f"] / x["t"]; t["allturns"] += x["f"] == x["t"]
S = {"cols": meta["columns"], "names": NAME, "order": SYS, "proxy": list(PROXY), "n_total": len(single),
     "n_answerable": sum(1 for q in single if not q["u"]), "n_unanswerable": sum(1 for q in single if q["u"]),
     "per_src": {b: sum(1 for q in single if q["src"] == b) for b in SRC}, "replay_match_hs": meta["replay_match_hs"], "sys": {}, "bench": {}}
for s in SYS:
    S["sys"][s] = [sys_cell(tally[(s, ci, "all")]) for ci in range(NC)]
    S["bench"][s] = [{b: bench_cell(tally[(s, ci, b)], s) for b in SRC} for ci in range(NC)]
verb = [s for s in SYS if s not in PROXY]
S["verbatim_miss_share"] = [p(sum(S["sys"][s][ci]["mw"] for s in verb), sum(S["sys"][s][ci]["mw"] + S["sys"][s][ci]["rw"] for s in verb)) for ci in range(NC)]
ms = [x["miss_share"] for s in SYS for x in S["sys"][s] if x["miss_share"] is not None]
S["miss_lo"], S["miss_hi"] = min(ms), max(ms)
json.dump(S, open(f"{HERE}/retrieval_summary_single.json", "w"), indent=1)

# ---------------- agent-issued: the searches the agent chose to issue
tally, stally = collections.defaultdict(collections.Counter), collections.defaultdict(collections.Counter)
for q, m in zip(single, multi):
    assert q["i"] == m["i"]
    for s in SYS:
        x = m["s"][s]
        for ci in range(NC):
            g, v = x["g"][ci], x["v"][ci]
            if g is None or q["u"] or v is None: continue
            sg = at(q["s"][s]["g"], ci)
            for b in ("all", q["src"]):
                t = tally[(s, ci, b)]
                t[OUTCOME[(g, v)]] += 1; t["n"] += 1; t["right"] += v; t["nq"] += x["nq"][ci]; t["cov"] += x["c"][ci] or 0
                if s not in PROXY and x.get("t"): t["recall"] += x["f"][ci] / x["t"]; t["allturns"] += x["f"][ci] == x["t"]
                if sg is not None:                        # the same question and column under harness-issued retrieval
                    st = stally[(s, ci, b)]; st["n"] += 1; st["single"] += sg; st["multi"] += g
                    st["gain"] += (g and not sg); st["lost"] += (sg and not g)
M = {"sys": {}, "bench": {}, "cmp": {}}
for s in SYS:
    M["sys"][s] = [sys_cell(tally[(s, ci, "all")], searches=True) for ci in range(NC)]
    M["bench"][s] = [{b: bench_cell(tally[(s, ci, b)], s) for b in SRC} for ci in range(NC)]
    M["cmp"][s] = [(lambda st: {"n": st["n"], "single": p(st["single"], st["n"]), "multi": p(st["multi"], st["n"]), "gain": st["gain"], "lost": st["lost"]})(stally[(s, ci, "all")])
                   for ci in range(NC)]
M["vms"] = [p(sum(M["sys"][s][ci]["mw"] for s in verb), sum(M["sys"][s][ci]["mw"] + M["sys"][s][ci]["rw"] for s in verb)) for ci in range(NC)]
ms = [x["miss_share"] for s in SYS for x in M["sys"][s] if x["miss_share"] is not None]
M["miss_lo"], M["miss_hi"] = min(ms), max(ms); M["missing_sessions"] = meta["missing_sessions"]
json.dump(M, open(f"{HERE}/retrieval_summary_multi.json", "w"), indent=1)
for s in SYS:
    print(NAME[s].ljust(12), "harness-issued: evidence returned", " ".join(f"{x['retrieved']:5.1f}" for x in S["sys"][s]),
          "| agent-issued:", " ".join(f"{x['retrieved']:5.1f}" for x in M["sys"][s]), "| share of wrong answers with the evidence missed (agent-issued):",
          " ".join(f"{x['miss_share']:5.1f}" for x in M["sys"][s]))
