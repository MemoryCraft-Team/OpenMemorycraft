"""A15: the unfinished Mem0 agent-issued cell of the main backbone under Hermes at reasoning effort high.

The cell stopped at 801 of the 1,209 questions (133 of 308 histories, each asked in full) when its host was shut down on
28 Dec 2026: all of AMA-Bench (480 questions) and LoCoMo (200), and the first 40 of 120 LongMemEval, 40 of 120 MemBench
and 41 of 289 MemoryAgentBench questions in run order. It is not one of the reported cells. This script compares it, on
the questions it answered, with November's Hermes cell (the framework's default effort) and with OpenClaw's cell: token
F1 always, judge accuracy when the rows carry the judge's verdicts (the released rows do).

  MC_BUNDLE_EXTRACT=<root> python3 a15_mem0_partial.py > a15_mem0_partial.out        (also writes a15_mem0_partial.json)

Per benchmark a figure is the mean over its answered questions. Intervals: 95% paired bootstrap over histories, 4,000
resamples. A benchmark that was asked in full uses the draws of a1b_stats.py; one that was asked in part resamples the
histories that were asked (seed 0). "Both complete benchmarks" is the mean of AMA-Bench and LoCoMo, each resampled;
"all answered questions" is the mean over the five benchmarks of their answered questions (the paper's aggregation on
the 801 questions)."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
_src = open(os.path.join(HERE, "a1b_stats.py"), encoding="utf-8").read()
exec(_src[:_src.index('\nOUT = {"meta"')])            # cell(), L(), VAL, KEYS, SRC, BEN, UIDS, UIX, BY_UID, BIX, DRAWS_U, r1, fmt, tie, _has, R1
P_JUDGED = os.path.join(HERE, "hds_mem0_unfinished", "mem0-e1.jsonl")      # a judged working copy next to this script, if there is one
P_RAW = os.environ.get("MC_HDS_MEM0_PARTIAL", f"{R1}/e17/eq-hermes-bb-deepseek-v4-flash-high-unfinished/mem0-e1.jsonl")
def _all_judged(p): return _has(p) and all(r.get("judge_correct") is not None for r in L(p).values())
PART = P_JUDGED if _all_judged(P_JUDGED) else P_RAW
if not _has(PART): raise SystemExit("the unfinished rows are not in this copy of the results")
JUDGED = _all_judged(PART)
RP = L(PART); METRICS = (["judge"] if JUDGED else []) + ["f1"]
okm = lambda r, m: bool(r) and bool(r.get("ok")) and (m == "f1" or r.get("judge_correct") is not None)
FULLNAME = {"ama_bench": "AMA-Bench", "locomo": "LoCoMo", "longmemeval": "LongMemEval", "membench": "MemBench", "memoryagentbench": "MemoryAgentBench"}
ASKED = {b: sorted({UIX[k[0]] for k in RP if SRC[k] == b}) for b in BEN}                       # histories of each benchmark that were asked
COMPLETE = [b for b in BEN if sum(1 for k in RP if SRC[k] == b) == sum(1 for k in KEYS if SRC[k] == b)]
_rs = np.random.RandomState(0)
DRAWS_P = {b: (DRAWS_U[b] if b in COMPLETE else np.array(ASKED[b])[_rs.randint(0, len(ASKED[b]), size=(4000, len(ASKED[b])))]) for b in BEN if ASKED[b]}

def sums(pa, pb, m, b):
    """Per history of benchmark b: sum and count of v(b) - v(a) over the questions that both cells and the unfinished cell answered."""
    Ra, Rb = L(pa), L(pb); v = VAL[m]; S = np.zeros(len(UIDS)); N = np.zeros(len(UIDS))
    for u in UIDS:
        d = [v(Rb[k]) - v(Ra[k]) for k in BY_UID[u] if SRC[k] == b and k in RP and okm(RP[k], m) and okm(Ra.get(k), m) and okm(Rb.get(k), m)]
        if d: S[UIX[u]] = sum(d); N[UIX[u]] = len(d)
    return S, N
def pdiff(pa, pb, m, bens):
    """mean(b) - mean(a), unweighted over the benchmarks in bens; [estimate, lo, hi, n questions]."""
    obs, parts, n = [], [], 0
    for b in bens:
        S, N = sums(pa, pb, m, b); n += int(N.sum()); obs.append(S.sum() / N.sum())
        den = N[DRAWS_P[b]].sum(1); parts.append(S[DRAWS_P[b]].sum(1) / den)
    bs = np.sort(np.mean(np.array(parts), axis=0))
    return [r1(float(np.mean(obs))), r1(float(bs[int(.025 * len(bs))])), r1(float(bs[int(.975 * len(bs)) - 1])), n]
def level(p, m, b):
    R = L(p); x = [VAL[m](R[k]) for k in KEYS if SRC[k] == b and k in RP and okm(RP[k], m) and okm(R.get(k), m)]; return r1(sum(x) / len(x))

HI, NOV, OC = PART, cell("hnov", "multi", "mem0"), cell("oc", "multi", "mem0")
HI_H, NOV_H, OC_H = cell("hds", "single", "mem0"), cell("hnov", "single", "mem0"), cell("oc", "single", "mem0")
OUT = {"judged": JUDGED, "rows": len(RP), "complete_benchmarks": COMPLETE,
       "coverage": {b: {"questions": sum(1 for k in RP if SRC[k] == b), "of": sum(1 for k in KEYS if SRC[k] == b), "histories": len(ASKED[b]), "of_histories": int(len(BIX[b]))} for b in BEN}}
print(f"The unfinished cell: {len(RP)} of {len(KEYS)} questions, " + ("judged" if JUDGED else "NOT judged (token F1 only)") + ". Asked in full: " + ", ".join(FULLNAME[b] for b in COMPLETE) + ".")
print("  " + "; ".join(f"{FULLNAME[b]} {c['questions']} of {c['of']} questions ({c['histories']} of {c['of_histories']} histories)" for b, c in OUT["coverage"].items()))
for m in METRICS:
    print(f"\n== {'LLM-judge accuracy' if m == 'judge' else 'token F1'} (x100), agent-issued Mem0, on the questions the unfinished cell answered")
    O = {}
    groups = [(FULLNAME[b], [b]) for b in BEN if ASKED[b]] + [("both complete benchmarks", COMPLETE), ("all answered questions", [b for b in BEN if ASKED[b]])]
    for name, bens in groups:
        key = bens[0] if len(bens) == 1 else ("complete" if bens == COMPLETE else "answered")
        e = {"levels": {"high": r1(float(np.mean([level(HI, m, b) for b in bens]))), "default": r1(float(np.mean([level(NOV, m, b) for b in bens]))), "openclaw": r1(float(np.mean([level(OC, m, b) for b in bens])))},
             "high_vs_openclaw": pdiff(OC, HI, m, bens), "high_vs_default": pdiff(NOV, HI, m, bens), "default_vs_openclaw": pdiff(OC, NOV, m, bens),
             "regime_high": pdiff(HI_H, HI, m, bens), "regime_default": pdiff(NOV_H, NOV, m, bens), "regime_openclaw": pdiff(OC_H, OC, m, bens)}
        O[key] = e; t = lambda x: fmt(x) + ("~" if tie(x) else "")
        print(f"  {name:25s} n={e['high_vs_openclaw'][3]:3d}  Hermes high {e['levels']['high']:5.1f}  Hermes default {e['levels']['default']:5.1f}  OpenClaw {e['levels']['openclaw']:5.1f}"
              f" | high - OpenClaw {t(e['high_vs_openclaw'])}  high - default {t(e['high_vs_default'])}  default - OpenClaw {t(e['default_vs_openclaw'])}")
        print(f"  {'':25s}        regime effect (agent-issued minus harness-issued): Hermes high {t(e['regime_high'])}  Hermes default {t(e['regime_default'])}  OpenClaw {t(e['regime_openclaw'])}")
    OUT[m] = O
RERUN = cell("hds", "multi", "mem0")
if _has(RERUN):
    print("\n== The cell was run again in full on the reinstalled host (29 Dec): the rerun minus the first attempt, on the questions of the first attempt")
    OUT["rerun_vs_first"] = {}
    for m in METRICS:
        r = {}
        for name, bens, key in [(FULLNAME[b], [b], b) for b in BEN if ASKED[b]] + [("both complete benchmarks", COMPLETE, "complete"), ("all answered questions", [b for b in BEN if ASKED[b]], "answered")]:
            r[key] = {"first": r1(float(np.mean([level(HI, m, b) for b in bens]))), "rerun": r1(float(np.mean([level(RERUN, m, b) for b in bens]))), "rerun_minus_first": pdiff(HI, RERUN, m, bens)}
        OUT["rerun_vs_first"][m] = r
        print(f"  {'judge' if m == 'judge' else 'token F1':8s} " + "  ".join(f"{k} {v['first']:.1f} -> {v['rerun']:.1f} ({fmt(v['rerun_minus_first'])}{'~' if tie(v['rerun_minus_first']) else ''})" for k, v in r.items() if k in ("complete", "answered")))
    if JUDGED:
        Rr = L(RERUN); both = [k for k in RP if okm(RP[k], "judge") and okm(Rr.get(k), "judge")]
        a = sum(1 for k in both if RP[k]["judge_correct"]); b = sum(1 for k in both if Rr[k]["judge_correct"]); ab = sum(1 for k in both if RP[k]["judge_correct"] and Rr[k]["judge_correct"])
        OUT["rerun_vs_first"]["verdicts"] = {"questions": len(both), "right_first": a, "right_rerun": b, "right_both": ab}
        print(f"  verdicts on {len(both)} questions: right in the first attempt {a}, in the rerun {b}, in both {ab}")
print("\n(~ marks an interval that includes zero. The three benchmarks asked in part hold the first histories in run order, not a random sample.)")
json.dump(OUT, open(os.path.join(HERE, "a15_mem0_partial.json"), "w"), indent=1)
