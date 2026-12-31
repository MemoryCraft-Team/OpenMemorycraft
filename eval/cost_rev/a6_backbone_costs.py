"""Query cost against full context for the three other backbones (paper, cost section, "Other backbones").

For gpt-5.6-luna, Qwen3.8-27B and Gemma-4-26B on the first framework: tokens per question by cache status for the
twelve cells (no history, full context, five systems under harness-issued and agent-issued retrieval) on the 1,209
questions, the provider-billed dollars per question where the framework recorded them, and each memory cell as a
multiple of the SAME backbone's full-context query:
  (a) in uncached-input-token equivalents at the paper's price vector (rho_hit 0.20, rho_out 2.0),
  (b) at the backbone's own billed prices (fitted from the billed dollars of every call below the provider's
      long-context tier; the fit is exact to four digits),
  (c) in billed dollars, where every call of the cell was billed by the provider.
It also counts the questions on which one call exceeded 272,000 input tokens, where gpt-5.6-luna is billed at a higher
long-context rate (the record's long_context_tier_triggered flag).

  python3 a6_backbone_costs.py            -> a6_backbone_costs.json (+ prints the tables)

Inputs: usage_backbones/<backbone>__<cell>.jsonl.gz (per-question tokens and billed dollars), read from the results
folder (MC_BUNDLE_EXTRACT=<root>, as for the other cost scripts) or, if it is not there, from next to this script.
a6_costs.py and a6_release_check.py must have run before (they write the two json files this script reads).
The usage files are rebuilt from the saved sessions when MC_BB_EXTRACT points at a folder holding
  <host>/results/eq-bb-<model>/{<cell>.jsonl, transcripts/openclaw/<cell>/sessions/}   for host in hostC, hostB, hostA
  judged/rev1/e12/{eq-bb-<model>, eq-e0}/<cell>.jsonl
(extracted from the results bundle); otherwise they are read.

Mem0 under harness-issued retrieval: the paper scores the REPEAT of that cell on freshly started servers
(results/eq-bbfresh-<model>/mem0), so its tokens are taken from the sessions of that repeat, not from the first run in
eq-bb-<model>/. Those sessions are not in the results bundle: they were read on the host on 25 Dec 2026, the per-call record is
usage_backbones/mem0_repeat_sessions_25dec.jsonl.gz, and a rebuild (MC_BB_EXTRACT) leaves the three usage files as they are.

Releases: every cell here ran under the newer release of the framework (2026.7.1-2) EXCEPT Mem0's (older release,
2026.5.28, which also recorded no billed dollars). Mem0's ratios are therefore against a full-context reference of the
other release and are marked; the main backbone shows what that mixes (a6_release_check.py)."""
import json, os, sys, gzip, collections, statistics as st
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
A = os.environ.get("MC_BUNDLE_EXTRACT")
U = f"{A}/usage_backbones" if (A and os.path.isdir(f"{A}/usage_backbones") and not os.environ.get("MC_BB_EXTRACT")) else f"{HERE}/usage_backbones"
os.makedirs(U, exist_ok=True)
RH, RO = 0.20, 2.0
MODELS = {"luna": "gpt-5.6-luna", "qwen": "qwen3.8-27b", "gemma": "gemma-4-26b-a4b-it"}
NAMES = {"deepseek": "DeepSeek V4 Flash", "luna": "gpt-5.6-luna", "qwen": "Qwen3.8-27B", "gemma": "Gemma-4-26B"}
SYS = [("Hindsight", "hindsight", "hindsight-e1"), ("Supermemory", "supermemory", "supermemory-e1"), ("MemOS", "memos", "memos-e1"),
       ("MemGPT-engine", "memgpt-e0", "memgpt-e1"), ("Mem0", "mem0", "mem0-e1")]
BASE = [("no history", "baseline-nohistory"), ("full context", "baseline-fullcontext")]
OLDER = {"mem0", "mem0-e1"}                      # cells run under the older release (no billed dollars recorded)
X = os.environ.get("MC_BB_EXTRACT")

def rows(p): return {(r["uid"], r["qa_id"]): r for r in (json.loads(l) for l in open(p, encoding="utf-8") if l.strip())}
def dump(name, D):
    with gzip.open(f"{U}/{name}.jsonl.gz", "wt") as f:
        for k in sorted(D): f.write(json.dumps({"uid": k[0], "qa_id": k[1], **D[k]}) + "\n")
def read(name):
    return {(u["uid"], u["qa_id"]): u for u in map(json.loads, gzip.open(f"{U}/{name}.jsonl.gz", "rt"))}

if X:
    import e1_trace
    KEYS = set(rows(f"{X}/judged/rev1/e12/eq-e0/mem0.jsonl")); assert len(KEYS) == 1209
    def session_calls(sp):
        """every model call of one saved session: (uncached input, cached input, output, billed dollars or None)"""
        calls = []
        for l in open(sp, encoding="utf-8", errors="replace"):
            try: o = json.loads(l)
            except Exception: continue
            u = (o.get("message") or {}).get("usage") if isinstance(o, dict) else None
            if not isinstance(u, dict) or "input" not in u: continue
            c = u.get("cost") or {}
            calls.append((u.get("input") or 0, u.get("cacheRead") or 0, u.get("output") or 0,
                          c.get("total") if c.get("totalOrigin") == "provider-billed" else None))
        return calls
    FIT = collections.defaultdict(list)              # backbone -> every billed call, to fit its price vector
    TIER = 272000                                     # input tokens in one call above which gpt-5.6-luna is billed at its long-context rate
    REPORT = {}
    for b, m in MODELS.items():
        for cell in [c for _, c in BASE] + [c for s in SYS for c in s[1:]]:
            if cell == "mem0":                         # scored repeat: usage file made from its own sessions (see the docstring), kept
                REPORT[f"{b}__{cell}"] = json.load(open(f"{U}/build_report.json"))["built"][f"{b}__{cell}"]; continue
            J = rows(f"{X}/judged/rev1/e12/eq-bb-{m}/{cell}.jsonl"); D = {}; nosess = nousage = failed = mism = 0
            for k in KEYS:
                r = J.get(k)
                if not r or not r.get("ok", True): failed += 1; continue
                sp = next((p for p in (f"{X}/{h}/results/eq-bb-{m}/transcripts/openclaw/{cell}/sessions/{r.get('session_id')}.jsonl"
                                       for h in ("hostC", "hostB", "hostA")) if os.path.exists(p)), None)
                if not sp: nosess += 1; continue
                calls = session_calls(sp)
                if not calls: nousage += 1; continue
                miss, hit, out = (sum(c[i] for c in calls) for i in range(3))
                real = [c for c in calls if c[0] + c[1] + c[2] > 0]            # error and aborted calls carry no tokens and no bill
                usd = None if (not real or any(c[3] is None for c in real)) else sum(c[3] for c in real)
                tier = sum(1 for c in real if c[0] + c[1] > TIER)
                t = r.get("trace") or {}
                if cell.endswith("-e1") and cell != "memgpt-e0":           # agent-issued: the row's trace is what the paper's tables use
                    if not t.get("usage_found"): nousage += 1; continue
                    tm, th, to = t.get("tokens_in_cache_miss") or 0, t.get("tokens_in_cache_hit") or 0, t.get("tokens_out") or 0
                    if (tm, th, to) != (miss, hit, out): mism += 1
                    miss, hit, out = tm, th, to; turns = t.get("n_turns") or 0
                else:
                    tr = e1_trace.parse_agent_trace("", sp)
                    if (tr.tokens_in_cache_miss, tr.tokens_in_cache_hit, tr.tokens_out) != (miss, hit, out): mism += 1
                    turns = len(calls)
                D[k] = {"miss": miss, "hit": hit, "out": out, "turns": turns, "usd": usd, "calls_over_272k": tier, "source": r["source"]}
                FIT[b] += [c for c in real if c[3] is not None]
            dump(f"{b}__{cell}", D)
            REPORT[f"{b}__{cell}"] = {"rows": len(D), "failed_rows": failed, "no_session": nosess, "no_usage": nousage, "token_sum_differs_from_trace": mism}
            print(f"built {b:6s} {cell:22s} rows {len(D):4d}  failed {failed:3d}  no session {nosess:3d}  no usage {nousage:3d}  session sum != trace {mism}")
    # price vector of each backbone: billed dollars of a call = a*uncached + b*cached + c*output, least squares over the calls below the tier
    import numpy as np
    PRICE = {}
    for b, calls in FIT.items():
        low = [c for c in calls if c[0] + c[1] <= TIER]; high = [c for c in calls if c[0] + c[1] > TIER]
        A = np.array([c[:3] for c in low], float); y = np.array([c[3] for c in low], float)
        coef, *_ = np.linalg.lstsq(A, y, rcond=None); p = [float(c) for c in coef]
        resid = np.abs(y - A @ coef) / np.maximum(y, 1e-12)
        lin = lambda c: p[0] * c[0] + p[1] * c[1] + p[2] * c[2]
        PRICE[b] = {"usd_per_M": [round(1e6 * v, 4) for v in p], "rho_hit": round(p[1] / p[0], 3), "rho_out": round(p[2] / p[0], 2),
                    "calls_fitted": len(low), "share_of_calls_off_by_over_1pct": round(float((resid > 0.01).mean()), 5),
                    "calls_over_272k": len(high), "billed_over_base_price_on_those_calls": round(sum(c[3] for c in high) / sum(lin(c) for c in high), 3) if high else None}
        print(f"price {b:6s} per M tokens: uncached ${1e6*p[0]:.4f}  cached ${1e6*p[1]:.4f}  output ${1e6*p[2]:.4f}   (calls {len(low)}, off by >1%: {100*PRICE[b]['share_of_calls_off_by_over_1pct']:.3f}%;"
              f" calls over 272k input: {len(high)}" + (f", billed at {PRICE[b]['billed_over_base_price_on_those_calls']} x the base price)" if high else ")"))
    json.dump({"built": REPORT, "price": PRICE}, open(f"{U}/build_report.json", "w"), indent=1)

BR = json.load(open(f"{U}/build_report.json")); PRICE = BR["price"]
PRICE["deepseek"] = {"usd_per_M": [0.09, 0.018, 0.18], "rho_hit": 0.2, "rho_out": 2.0}
BENCH = ["ama_bench", "locomo", "longmemeval", "membench", "memoryagentbench"]
def cellstats(D, b):
    n = len(D); m, h, o, t = (sum(v[k] for v in D.values()) / n for k in ("miss", "hit", "out", "turns"))
    us = [v["usd"] for v in D.values() if v.get("usd") is not None]; tier = sum(1 for v in D.values() if v.get("calls_over_272k"))
    pm, ph, po = PRICE[b]["usd_per_M"]
    return {"n": n, "miss": round(m, 4), "hit": round(h, 4), "out": round(o, 4), "turns": round(t, 4), "hit_share": round(100 * h / max(1, m + h), 4),
            "teq_paper": round(m + RH * h + RO * o, 4), "usd_priced": round((pm * m + ph * h + po * o) / 1e6, 9),
            "usd_billed": round(st.mean(us), 9) if len(us) >= 0.99 * n else None, "billed_rows": len(us), "questions_with_a_call_over_272k": tier}
OUT = {"price": PRICE, "cells": {}, "ratio_to_full_context": {}, "build": BR["built"]}
# the main backbone, from the paper's own cells (a6_costs.json; newer-release Mem0 from a6_release_check.json)
C = json.load(open(f"{HERE}/a6_costs.json"))["cells"]; RC = json.load(open(f"{HERE}/a6_release_check.json"))
def paper(name):
    c = C[name]; pm, ph, po = PRICE["deepseek"]["usd_per_M"]
    return {"n": c["n"], "miss": c["miss"], "hit": c["hit"], "out": c["out"], "turns": c["turns"], "hit_share": c["hit_share"],
            "teq_paper": round(c["miss"] + RH * c["hit"] + RO * c["out"], 4), "usd_priced": round((pm * c["miss"] + ph * c["hit"] + po * c["out"]) / 1e6, 9), "usd_billed": None}
OUT["cells"]["deepseek"] = {"full context": paper("fullctx (hostC, 1,209 run)"), "full context (older release)": paper("fullctx (hostA, 5,661 run)"),
                            "no history (older release)": paper("nohistory (hostA)")}
for name, h, a in SYS:
    key = {"hindsight": "hindsight", "supermemory": "supermemory", "memos": "memos", "memgpt-e0": "memgpt", "mem0": "mem0"}[h]
    OUT["cells"]["deepseek"][f"{name} H"] = paper(f"{key} single"); OUT["cells"]["deepseek"][f"{name} A"] = paper("mem0 multi (guarded)" if key == "mem0" else f"{key} multi")
for b in MODELS:
    OUT["cells"][b] = {}
    for label, cell in BASE: OUT["cells"][b][label] = cellstats(read(f"{b}__{cell}"), b)
    for name, h, a in SYS:
        OUT["cells"][b][f"{name} H"] = cellstats(read(f"{b}__{h}"), b); OUT["cells"][b][f"{name} A"] = cellstats(read(f"{b}__{a}"), b)

def own(c, b):                                    # token equivalents at the backbone's own price vector
    p = PRICE[b]; return c["miss"] + p["rho_hit"] * c["hit"] + p["rho_out"] * c["out"]
print()
for b in ("deepseek", "luna", "qwen", "gemma"):
    cs = OUT["cells"][b]; fc = cs["full context"]; p = PRICE[b]
    print(f"== {NAMES[b]}   billed per M: uncached ${p['usd_per_M'][0]}, cached ${p['usd_per_M'][1]}, output ${p['usd_per_M'][2]}  (rho_hit {p['rho_hit']}, rho_out {p['rho_out']})")
    print(f"   {'cell':18s} {'uncached':>9s} {'cached':>8s} {'output':>7s} {'cached%':>8s} {'turns':>6s} | {'x full ctx: paper vector':>25s} {'own prices':>11s} {'billed $':>9s}")
    OUT["ratio_to_full_context"][b] = {}
    for label, c in cs.items():
        rp = c["teq_paper"] / fc["teq_paper"]; ro = own(c, b) / own(fc, b)
        rb = (c["usd_billed"] / fc["usd_billed"]) if (c.get("usd_billed") and fc.get("usd_billed")) else None
        mixed = label.startswith("Mem0") and b != "deepseek" or "(older release)" in label
        OUT["ratio_to_full_context"][b][label] = {"paper_vector": round(rp, 6), "own_prices": round(ro, 6), "billed_dollars": round(rb, 6) if rb else None, "other_release_than_reference": bool(mixed)}
        tier = c.get("questions_with_a_call_over_272k") or 0
        print(f"   {label:18s} {c['miss']:9.0f} {c['hit']:8.0f} {c['out']:7.0f} {c['hit_share']:7.1f}% {c['turns']:6.2f} | {rp:25.2f} {ro:11.2f} {(f'{rb:9.2f}' if rb else '        -')}"
              f"{'   (other release than the reference)' if mixed else ''}{f'   [{tier} questions with a call over 272k input]' if tier else ''}")
    print()
json.dump(OUT, open(f"{HERE}/a6_backbone_costs.json", "w"), indent=1)

# ---- how often the main backbone's reading repeats: the four systems run under the same release as the reference
FOUR = ["Hindsight", "Supermemory", "MemOS", "MemGPT-engine"]
S = {}
for metric in ("paper_vector", "own_prices"):
    S[metric] = {}
    for b in ("deepseek", "luna", "qwen", "gemma"):
        R = OUT["ratio_to_full_context"][b]
        h = [R[f"{x} H"][metric] for x in FOUR]; a = [R[f"{x} A"][metric] for x in FOUR]
        S[metric][b] = {"harness_issued_range": [min(h), max(h)], "agent_issued_range": [min(a), max(a)],
                        "harness_issued_below_1": sum(v < 1 for v in h), "agent_issued_above_1": sum(v > 1 for v in a),
                        "dearest_agent_issued": FOUR[a.index(max(a))], "order_agent_issued": [x for _, x in sorted(zip(a, FOUR), reverse=True)]}
        print(f"{metric:12s} {NAMES[b]:18s} harness-issued {min(h):.2f}-{max(h):.2f} ({sum(v < 1 for v in h)}/4 below full context)   agent-issued {min(a):.2f}-{max(a):.2f} ({sum(v > 1 for v in a)}/4 above)   order {S[metric][b]['order_agent_issued']}")
OUT["summary_same_release_four_systems"] = S
json.dump(OUT, open(f"{HERE}/a6_backbone_costs.json", "w"), indent=1)
