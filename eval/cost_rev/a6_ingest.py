"""Write-side (ingest) cost per history and per benchmark, for the two systems that call a model at ingest
(Hindsight, Mem0). Supermemory, MemOS and MemGPT make no model call at ingest (dead-port gate), so theirs is 0.

Source: the token-proxy logs in the results bundle; the extraction model is deepseek-chat.
  * Mem0: the complete guarded E16 pass over all 308 histories.
  * Hindsight: the proxy started on 19 Nov, after AMA-Bench, LoCoMo and part of the rest had been ingested, so
    176 of 308 histories are metered. The other 132 are estimated from their size (characters) at the metered
    cost per character of the same benchmark; LoCoMo uses LongMemEval's rate (both are dialogue sessions) and
    AMA-Bench the pooled rate. One MemBench history that cost $17.86 (retries) is kept at its billed cost but
    left out of the per-character rate.
Costs are given twice: billed dollars (the provider's `cost` field) and the tokens by cache status, so that any
price vector can be applied.

  MC_BUNDLE_EXTRACT=<root> python3 a6_ingest.py   ->  a6_ingest.json  (+ hs_ingest_est.json for plot_amort_rev.py)
<root> holds hostC/logs/ingest_tokens_hostC.jsonl, hostA/logs/ingest_tokens_hostA.jsonl and, optionally, sample_e1_rev1.jsonl
(without it the history sizes come from history_chars.json, in <root> or next to this script)."""
import json, os, collections, time, calendar
A = os.environ.get("MC_BUNDLE_EXTRACT", os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.dirname(os.path.abspath(__file__))
BENCH = ["ama_bench", "locomo", "longmemeval", "membench", "memoryagentbench"]
bench = lambda u: u.split("__")[0]
ts = lambda s: calendar.timegm(time.strptime(s, "%Y-%m-%d %H:%M"))
SPILL = "membench__first_low_Multi-hop_roles_t438"      # one history billed $17.86: kept, but not used for the rate

def fopen(p):                                  # plain file, or its .gz (the released logs are compressed)
    import gzip
    return open(p, encoding="utf-8") if os.path.exists(p) else gzip.open(p + ".gz", "rt", encoding="utf-8")

# size of each history in characters: from the sample when it is there, else from history_chars.json (released with the scripts)
HC = f"{OUT}/history_chars.json"
if os.path.exists(f"{A}/sample_e1_rev1.jsonl"):
    chars = {}
    for l in open(f"{A}/sample_e1_rev1.jsonl", encoding="utf-8"):
        s = json.loads(l); chars[s["uid"]] = sum(len(json.dumps(x, ensure_ascii=False)) for x in s["sessions"])
    json.dump(chars, open(HC, "w"), indent=0, sort_keys=True)
else:
    chars = json.load(open(f"{A}/history_chars.json" if os.path.exists(f"{A}/history_chars.json") else HC))
assert len(chars) == 308

def proxy(path, phases, t0=None, t1=None):
    """tag -> [billed $, uncached input tokens, cached input tokens, output tokens, calls]"""
    c = collections.defaultdict(lambda: [0.0, 0, 0, 0, 0])
    for l in fopen(path):
        try: r = json.loads(l)
        except Exception: continue
        if r.get("phase") not in phases: continue
        if t0 and r["ts"] < t0: continue
        if t1 and r["ts"] > t1: continue
        a = c[r.get("tag")]; hit = r.get("tokens_in_cache_hit") or 0
        a[0] += (r.get("raw_usage") or {}).get("cost") or 0; a[1] += (r.get("tokens_in") or 0) - hit; a[2] += hit
        a[3] += r.get("tokens_out") or 0; a[4] += 1
    return c

def add(vs):
    out = [0.0, 0, 0, 0, 0]
    for v in vs:
        for i in range(5): out[i] += v[i]
    return out

hs = proxy(f"{A}/hostC/logs/ingest_tokens_hostC.jsonl", {"ingest:hindsight-e1", "post-ingest:hindsight-e1"})
m0 = proxy(f"{A}/hostA/logs/ingest_tokens_hostA.jsonl", {"ingest:mem0-e1m", "post-ingest:mem0-e1m"}, ts("2026-12-12 22:50"), ts("2026-12-13 08:00"))

R = {"n_histories": len(chars), "chars_M": {b: round(sum(c for u, c in chars.items() if bench(u) == b) / 1e6, 3) for b in BENCH}}

# ---- Mem0: fully metered
R["mem0"] = {}
for b in BENCH + ["all"]:
    us = [u for u in chars if b == "all" or bench(u) == b]
    usd, miss, hit, out, calls = add(m0[u] for u in us if u in m0)
    R["mem0"][b] = {"n": len(us), "metered": sum(u in m0 for u in us), "usd": round(usd, 4), "tok_miss": miss, "tok_hit": hit, "tok_out": out,
                    "calls": calls, "usd_per_history": round(usd / len(us), 5)}

# ---- Hindsight: metered + size-based estimate
met = {b: [u for u in chars if bench(u) == b and u in hs and u != SPILL] for b in BENCH}
tot_m = {b: add(hs[u] for u in met[b]) for b in BENCH}
ch_m = {b: sum(chars[u] for u in met[b]) for b in BENCH}
pool = add(tot_m.values()); pool_ch = sum(ch_m.values())
def rate(b):
    """[$ , miss, hit, out] per character for benchmark b"""
    src = {"locomo": "longmemeval"}.get(b, b)
    if ch_m[src]: return [tot_m[src][i] / ch_m[src] for i in range(4)]
    return [pool[i] / pool_ch for i in range(4)]
R["hindsight"] = {}; est_old = {}
for b in BENCH:
    us = [u for u in chars if bench(u) == b]; un = [u for u in us if u not in met[b] and u != SPILL]
    ch_un = sum(chars[u] for u in un); r = rate(b)
    sp = hs[SPILL] if b == bench(SPILL) else [0.0, 0, 0, 0, 0]
    tot = [tot_m[b][i] + ch_un * r[i] + sp[i] for i in range(4)]
    R["hindsight"][b] = {"n": len(us), "metered": len(met[b]) + (1 if b == bench(SPILL) else 0), "usd_metered": round(tot_m[b][0] + sp[0], 2),
                         "usd_per_Mchar": round(r[0] * 1e6, 2), "rate_from": "own" if ch_m[b] else ("longmemeval" if b == "locomo" else "pooled"),
                         "chars_unmetered": ch_un, "usd": round(tot[0], 2), "tok_miss": round(tot[1]), "tok_hit": round(tot[2]), "tok_out": round(tot[3]),
                         "usd_per_history": round(tot[0] / len(us), 5)}
    est_old[b] = {"n": len(us), "metered": len(met[b]), "usd_metered": round(tot_m[b][0], 2), "usd_per_Mchar": round(r[0] * 1e6, 2) if ch_m[b] else None,
                  "chars_unmetered": ch_un}
allh = {k: sum(R["hindsight"][b][k] for b in BENCH) for k in ("n", "metered", "usd_metered", "usd", "tok_miss", "tok_hit", "tok_out")}
allh["usd_per_history"] = round(allh["usd"] / allh["n"], 5); R["hindsight"]["all"] = allh
json.dump(R, open(f"{OUT}/a6_ingest.json", "w"), indent=1)
json.dump({"est": est_old, "spill_usd": hs[SPILL][0]}, open(f"{OUT}/hs_ingest_est.json", "w"))

for s in ("mem0", "hindsight"):
    print(f"\n{s}: write cost per history, billed $")
    for b in BENCH + ["all"]:
        v = R[s][b]
        print(f"  {b:17s} n {v['n']:3d} metered {v['metered']:3d}  ${v['usd']:8.2f}  per history ${v['usd_per_history']:.4f}  tokens miss/hit/out {v['tok_miss']/1e6:7.1f}M {v['tok_hit']/1e6:6.1f}M {v['tok_out']/1e6:5.1f}M"
              + (f"  rate ${v['usd_per_Mchar']}/Mchar ({v['rate_from']})" if "rate_from" in v else ""))
