"""Trace numbers for the cost section: turns, searches, tokens by cache status and tool-call success for every
multi-turn cell (five systems x six columns, and gpt-5.6-luna under Hermes at the framework's default reasoning effort), from each row's trace; single-turn tokens come from a6_costs.json.
  MC_BUNDLE_EXTRACT=<root> python3 a6_trace_tables.py   -> a6_trace.json (and prints)"""
import gzip, json, os, statistics as st
A = os.environ.get("MC_BUNDLE_EXTRACT", os.path.dirname(os.path.abspath(__file__)))
H = "hostA" if os.path.isdir(f"{A}/hostA") else "hostA"; E, R1 = f"{A}/{H}/rev1/e12", f"{A}/{H}/rev1"
def rows(p):
    f = open(p, encoding="utf-8") if os.path.exists(p) else gzip.open(p + ".gz", "rt", encoding="utf-8")
    return [json.loads(l) for l in f if l.strip()]
KEYS = {(r["uid"], r["qa_id"]) for r in rows(f"{E}/eq-e0/mem0.jsonl")}
SYS = ["mem0", "supermemory", "memos", "hindsight", "memgpt"]
# The main backbone under Hermes exists twice (see a1b_stats.py): "hnov" = the November grid at the framework's default
# reasoning effort, "hds" = the cells run again at high (27-29 Dec). "hermes" is the reported one: the grid at high;
# MC_HERMES_DS=nov makes November's grid the reported one.
_HD = [d for d in os.environ.get("MC_DS_HIGH", "").split(os.pathsep) if d] or [f"{R1}/e17/eq-hermes-bb-deepseek-v4-flash-high{x}" for x in ("", "-rest", "-rest2")]
def _has(p): return os.path.exists(p) or os.path.exists(p + ".gz")
def hds_file(name):
    for d in _HD:
        if _has(f"{d}/{name}.jsonl"): return f"{d}/{name}.jsonl"
    return f"{_HD[0]}/{name}.jsonl"
HDS_NAMES = ["baseline-fullcontext", "baseline-nohistory", "memgpt-e0", "mem0", "hindsight", "supermemory", "memos"] + [f"{s}-e1" for s in SYS]
HDS_ALL = all(_has(hds_file(n)) for n in HDS_NAMES)
HERMES_DS = os.environ.get("MC_HERMES_DS") or "high"
assert HERMES_DS in ("nov", "high") and (HERMES_DS == "nov" or HDS_ALL)
def cell(col, s):
    if col == "hermes": col = "hds" if HERMES_DS == "high" else "hnov"
    if col == "oc":
        return {"mem0": f"{R1}/e1guard/mem0-e1.jsonl", "supermemory": f"{E}/eq-e1/supermemory-e1.jsonl", "hindsight": f"{E}/eq-e1/hindsight-e1.jsonl",
                "memos": f"{E}/rev1-e1/memos-e1.jsonl", "memgpt": f"{E}/rev1-e1/memgpt-e1.jsonl"}[s]
    if col == "hnov": return f"{R1}/hermesguard/mt/mem0-e1.jsonl" if s == "mem0" else f"{E}/eq-hermes/{s}-e1.jsonl"
    if col == "hluna": return f"{R1}/e17/eq-hermes-bb-gpt-5.6-luna-high/{s}-e1.jsonl"          # gpt-5.6-luna under Hermes, high reasoning effort
    if col == "hluna0": return f"{R1}/e17/eq-hermes-bb-gpt-5.6-luna/{s}-e1.jsonl"              # the same at the framework's default effort
    if col == "hds": return hds_file(f"{s}-e1")                                                 # main backbone under Hermes at high effort (run again, 27-28 Dec)
    m = {"luna": "gpt-5.6-luna", "qwen": "qwen3.8-27b", "gemma": "gemma-4-26b-a4b-it"}[col]
    return f"{E}/eq-bb-{m}/{s}-e1.jsonl"
OUT = {}
for col in ("oc", "hermes", "luna", "hluna", "hluna0", "qwen", "gemma", "hds") + (("hnov",) if HERMES_DS == "high" else ()):
    for s in SYS:
        if col == "hds" and not (os.path.exists(cell(col, s)) or os.path.exists(cell(col, s) + ".gz")): continue      # run again for some systems only
        R = [r for r in rows(cell(col, s)) if (r["uid"], r["qa_id"]) in KEYS and r.get("ok", True)]
        T = [r["trace"] for r in R if (r.get("trace") or {}).get("usage_found")]
        mean = lambda k: st.mean((t.get(k) or 0) for t in T)
        ts = [t["tool_call_success_rate"] for t in T if t.get("tool_call_success_rate") is not None]
        calls = sum((t.get("tool_call_count") or 0) for t in T); bad = sum((t.get("malformed_tool_call_count") or 0) for t in T)
        inj = [c for t in T for c in (t.get("injected_chars_per_call") or [])]
        OUT[f"{col}|{s}"] = dict(n=len(R), usage_rows=len(T), turns=round(mean("n_turns"), 4), searches=round(mean("retrieval_call_count"), 4),
                                 miss=round(mean("tokens_in_cache_miss")), hit=round(mean("tokens_in_cache_hit")), out=round(mean("tokens_out")),
                                 hit_share=round(100 * mean("tokens_in_cache_hit") / max(1, mean("tokens_in_cache_hit") + mean("tokens_in_cache_miss")), 4),
                                 tool_success=round(100 * st.mean(ts), 4) if ts else None, no_search=round(100 * sum(1 for t in T if not (t.get("retrieval_call_count") or 0)) / len(T), 4),
                                 write_q=round(100 * sum(1 for t in T if (t.get("write_call_count") or 0) > 0) / len(T), 4),   # questions in which the agent called a tool that writes (the system's own or the framework's)
                                 write_calls=sum((t.get("write_call_count") or 0) for t in T),
                                 turns_max=max((t.get("n_turns") or 0) for t in T),   # the loop has no turn cap; a question is bounded by its time limit
                                 chars_per_search_median=int(st.median(inj)) if inj else None)
        o = OUT[f"{col}|{s}"]
        print(f"{col:6s} {s:12s} n {o['n']} turns {o['turns']:.2f} searches {o['searches']:.2f} miss {o['miss']:>6} hit {o['hit']:>6} out {o['out']:>5} hit% {o['hit_share']:>5} tool ok {o['tool_success']} no-search {o['no_search']}% chars/search {o['chars_per_search_median']}")
json.dump(OUT, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "a6_trace.json"), "w"), indent=1)
