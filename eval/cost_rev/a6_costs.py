"""A6 inputs for the new fig:amort, from the results bundle (no host access needed).
Per cell on the aligned 1,209 questions (answered rows): judge accuracy (unweighted mean over the five
benchmarks), agent tokens per question by cache status (single-turn: read from the saved OpenClaw
session of each question with the harness's own parser e1_trace; multi-turn: the row's trace), and the
metered write-side cost per history (token proxy logs, billed dollars).
  python3 a6_costs.py  ->  a6_costs.json"""
import json, os, sys, collections, statistics as st, time, calendar
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import e1_trace
# Root holding the extracted bundle subtrees hostA/{results,rev1,logs}, hostB/{results,logs}, hostC/{results,logs}
# (from ~/MemoryCraft_results_final/<host>/{results,rev1,logs}.tar.zst; only rev1-e0, eq-e0, e13b-*, rev1/e12, rev1/e1guard, rev1/e13b are read).
A = os.environ.get("MC_BUNDLE_EXTRACT", os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.dirname(os.path.abspath(__file__))
E12 = f"{A}/hostA/rev1/e12"
BENCH = ["ama_bench", "locomo", "longmemeval", "membench", "memoryagentbench"]
def fopen(p):                                  # plain file, or its .gz (the released results are compressed)
    import gzip
    return open(p, encoding="utf-8") if os.path.exists(p) else gzip.open(p + ".gz", "rt", encoding="utf-8")
def rows(p): return {(r["uid"], r["qa_id"]): r for r in (json.loads(l) for l in fopen(p) if l.strip())}
KEYS = set(rows(f"{E12}/eq-e0/mem0.jsonl"))
assert len(KEYS) == 1209
SRC = {k: r["source"] for k, r in rows(f"{E12}/eq-e0/mem0.jsonl").items()}
INST = collections.Counter(k[0] for k in KEYS)            # questions per history in the sample
N_HIST = len(INST)

def acc_unweighted(J):
    per = {}
    for b in BENCH:
        ks = [k for k in KEYS if SRC[k] == b and k in J and J[k].get("ok") and J[k].get("judge_correct") is not None]
        per[b] = 100 * sum(bool(J[k]["judge_correct"]) for k in ks) / len(ks)
    return round(st.mean(per.values()), 4), {b: round(v, 4) for b, v in per.items()}

USAGE = f"{A}/usage_single_turn"          # per-question token usage of the single-turn cells (written here when the sessions are
                                          # available, read from here when they are not: the released results carry no transcripts)
def tok_from_sessions(run_rows_path, sess_dir, name):
    up = f"{USAGE}/{name}.jsonl"
    if not os.path.isdir(sess_dir):
        out = {}
        for l in fopen(up):
            u = json.loads(l); out[(u["uid"], u["qa_id"])] = (u["miss"], u["hit"], u["out"], 1)
        return out, json.load(open(f"{USAGE}/no_usage.json")).get(name, 0)
    R = rows(run_rows_path); out = {}; missing = 0
    for k in KEYS:
        r = R.get(k)
        if not r or not r.get("ok"): continue
        sp = f"{sess_dir}/{r.get('session_id')}.jsonl"
        if not os.path.exists(sp): missing += 1; continue
        tr = e1_trace.parse_agent_trace("", sp)
        if not tr.raw_usage: missing += 1; continue
        out[k] = (tr.tokens_in_cache_miss, tr.tokens_in_cache_hit, tr.tokens_out, 1)
    os.makedirs(USAGE, exist_ok=True)
    with open(up, "w") as f:
        for k in sorted(out): f.write(json.dumps({"uid": k[0], "qa_id": k[1], "miss": out[k][0], "hit": out[k][1], "out": out[k][2]}) + "\n")
    nu = json.load(open(f"{USAGE}/no_usage.json")) if os.path.exists(f"{USAGE}/no_usage.json") else {}
    nu[name] = missing; json.dump(nu, open(f"{USAGE}/no_usage.json", "w"), indent=1)
    return out, missing

def tok_from_trace(run_rows_path):
    R = rows(run_rows_path); out = {}; missing = 0
    for k in KEYS:
        r = R.get(k)
        if not r or not r.get("ok"): continue
        t = r.get("trace") or {}
        if not t.get("usage_found"): missing += 1; continue
        out[k] = (t.get("tokens_in_cache_miss") or 0, t.get("tokens_in_cache_hit") or 0, t.get("tokens_out") or 0, t.get("n_turns") or 0)
    return out, missing

def summarize(tok):
    n = len(tok)
    m = [sum(v[i] for v in tok.values()) / n for i in range(4)]
    perb = {}
    for b in BENCH:
        vs = [v for k, v in tok.items() if SRC[k] == b]
        perb[b] = [round(sum(v[i] for v in vs) / len(vs), 4) for i in range(3)]
    return {"n": n, "miss": round(m[0], 4), "hit": round(m[1], 4), "out": round(m[2], 4), "turns": round(m[3], 4),
            "hit_share": round(100 * m[1] / (m[0] + m[1]), 4), "per_bench": perb}

CELLS = {}
def add(name, regime, judge_path, tok, missing):
    a, per = acc_unweighted(rows(judge_path))
    CELLS[name] = {"regime": regime, "acc": a, "acc_bench": per, **summarize(tok), "no_usage": missing}
    print(f"{name:26s} acc {a:5.1f}  n {len(tok):4d}  miss {CELLS[name]['miss']:9.1f} hit {CELLS[name]['hit']:9.1f} out {CELLS[name]['out']:6.1f}  turns {CELLS[name]['turns']:.2f}  hit share {CELLS[name]['hit_share']:4.1f}%  no usage {missing}")

G, F1, F3 = f"{A}/hostA/results", f"{A}/hostB/results", f"{A}/hostC/results"
S = lambda base, out, cond: (f"{base}/{out}/{cond}.jsonl", f"{base}/{out}/transcripts/openclaw/{cond}/sessions")
for name, (rp, sd), jp in [
    ("nohistory (hostA)", S(G, "rev1-e0", "baseline-nohistory"), f"{E12}/rev1-e0/baseline-nohistory.jsonl"),
    ("fullctx (hostA, 5,661 run)", S(G, "rev1-e0", "baseline-fullcontext"), f"{E12}/rev1-e0/baseline-fullcontext.jsonl"),
    ("fullctx (hostC, 1,209 run)", S(F3, "e13b-deepseek-v4-flash", "baseline-fullcontext"), f"{A}/hostA/rev1/e13b/e13b-deepseek-v4-flash/baseline-fullcontext.jsonl"),
    ("mem0 single", S(G, "eq-e0", "mem0"), f"{E12}/eq-e0/mem0.jsonl"),
    ("supermemory single", S(F1, "eq-e0", "supermemory"), f"{E12}/eq-e0/supermemory.jsonl"),
    ("memos single", S(F1, "eq-e0", "memos"), f"{E12}/eq-e0/memos.jsonl"),
    ("memgpt single", S(F1, "eq-e0", "memgpt-e0"), f"{E12}/eq-e0/memgpt-e0.jsonl"),
    ("hindsight single", S(F3, "eq-e0", "hindsight"), f"{E12}/eq-e0/hindsight.jsonl")]:
    short = name.split(" (")[0].replace(" ", "_") + ("_" + name.split("(")[1].split(",")[0] if "fullctx" in name else "")   # e.g. mem0_single
    tok, miss = tok_from_sessions(rp, sd, short); add(name, "single", jp, tok, miss)
for name, p in [("mem0 multi (guarded)", f"{A}/hostA/rev1/e1guard/mem0-e1.jsonl"), ("supermemory multi", f"{E12}/eq-e1/supermemory-e1.jsonl"),
                ("memos multi", f"{E12}/rev1-e1/memos-e1.jsonl"), ("memgpt multi", f"{E12}/rev1-e1/memgpt-e1.jsonl"), ("hindsight multi", f"{E12}/eq-e1/hindsight-e1.jsonl")]:
    tok, miss = tok_from_trace(p); add(name, "multi", p, tok, miss)

# ---- write-side cost per history (billed dollars and tokens, extraction model deepseek-chat)
def proxy(path, phases, t0=None, t1=None):
    c = collections.defaultdict(lambda: [0.0, 0, 0, 0])
    for l in fopen(path):
        try: r = json.loads(l)
        except Exception: continue
        if r.get("phase") not in phases: continue
        if t0 and r["ts"] < t0: continue
        if t1 and r["ts"] > t1: continue
        a = c[r.get("tag")]; a[0] += (r.get("raw_usage") or {}).get("cost") or 0; a[1] += r.get("tokens_in") or 0; a[2] += r.get("tokens_out") or 0; a[3] += 1
    return c
ts = lambda s: calendar.timegm(time.strptime(s, "%Y-%m-%d %H:%M"))
hs = proxy(f"{A}/hostC/logs/ingest_tokens_hostC.jsonl", {"ingest:hindsight-e1", "post-ingest:hindsight-e1"})
m0 = proxy(f"{A}/hostA/logs/ingest_tokens_hostA.jsonl", {"ingest:mem0-e1", "post-ingest:mem0-e1"}, ts("2026-12-15 17:39"), ts("2026-12-16 05:00"))
m0b = proxy(f"{A}/hostA/logs/ingest_tokens_hostA.jsonl", {"ingest:mem0-e1m", "post-ingest:mem0-e1m"}, ts("2026-12-12 22:50"), ts("2026-12-13 08:00"))
ING = {}
for name, c in (("hindsight", hs), ("mem0 (guarded main run)", m0), ("mem0 (guarded E16 run)", m0b)):
    usd = sum(v[0] for v in c.values()); tin = sum(v[1] for v in c.values()); tout = sum(v[2] for v in c.values())
    inst = {t for t in c if t in INST}
    ING[name] = {"usd_total": round(usd, 2), "tokens_in": tin, "tokens_out": tout, "calls": sum(v[3] for v in c.values()), "instances_logged": len(c), "instances_in_sample": len(inst),
                 "usd_per_history": round(usd / N_HIST, 5)}
    print(f"ingest {name:26s} ${usd:8.2f}  in {tin/1e6:7.1f}M out {tout/1e6:5.1f}M  calls {ING[name]['calls']}  tags {len(c)} (in sample {len(inst)})  per history ${usd/N_HIST:.4f}")
json.dump({"cells": CELLS, "ingest": ING, "n_histories": N_HIST, "questions_per_history_sample": {b: round(st.mean(v for k, v in INST.items() if k.startswith(b)), 1) for b in BENCH}},
          open(f"{OUT}/a6_costs.json", "w"), indent=1)
print("histories", N_HIST)
