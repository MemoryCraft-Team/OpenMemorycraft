"""A14: the full-context cell at a prompt budget of 120,000 characters against the paper's 60,000.

The same cell (DeepSeek V4 Flash under OpenClaw, the first host, tools restricted) was run once at the harness default of
120,000 characters (18-19 Nov) before it was run again at the paper's 60,000. The 120,000-character rows were kept as a
sensitivity point. They test the paper's first finding directly: questions whose evidence was cut off at 60,000 characters
and lies inside the prompt at 120,000 should be answered about as well as the questions whose evidence was inside all along.

Evidence location as in a13_evidence_in_prompt.py (LoCoMo turns, LongMemEval sessions, AMA-Bench cited steps).
Scores: the judge where the 120,000-character rows have a verdict, token F1 otherwise (they were run with --no-judge).
Intervals: 95%, paired, 4,000 resamples of the histories of the questions compared.

  MC_BUNDLE_EXTRACT=<root> [MC_SAMPLE=<sample_e1_rev1.jsonl>] [MC_FC120=<judged copy of the 120k file>] python3 a14_budget_120k.py > a14_budget_120k.out"""
import collections, json, os, re
HERE = os.path.dirname(os.path.abspath(__file__))
_src = open(os.path.join(HERE, "a1b_stats.py"), encoding="utf-8").read()
exec(_src[:_src.index('\nOUT = {"meta"')])            # cell(), base(), L(), rows(), KEYS, SRC, QT, BEN, SYS, NAME, A, R1, ...
SAMPLE = next((p for p in (os.environ.get("MC_SAMPLE"), f"{A}/sample_e1_rev1.jsonl", os.path.join(HERE, "..", "sample_e1_rev1.jsonl")) if p and os.path.exists(p)), None)
if not SAMPLE: raise SystemExit("the aligned sample with its text was not found: set MC_SAMPLE")
RECS = {r["uid"]: r for r in (json.loads(l) for l in open(SAMPLE, encoding="utf-8"))}
_judged = os.path.join(HERE, "fc120", "baseline-fullcontext.jsonl")      # a judged working copy next to this script, if there is one; else the judged rows in the results
P120 = os.environ.get("MC_FC120") or (_judged if os.path.exists(_judged) else f"{R1}/baseline-fullcontext.120k.jsonl")
F60, F120 = L(base("oc", "fullcontext")), rows(P120)
r4 = lambda x: round(float(x), 4); f = lambda t: f"{t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}]"

def render(rec):
    pos = 0; tend = {}; send = {}
    for s in rec["sessions"]:
        ts = f" ({s['timestamp']})" if s.get("timestamp") else ""; pos += len(f"### {s['session_id']}{ts}") + 1
        for t in s["turns"]:
            who = t.get("speaker") or t.get("role") or "?"; pos += len(f"{who}: {t['content']}") + 1; tend[str(t.get("turn_id"))] = pos - 1
        send[s["session_id"]] = pos - 1
    return pos - 1, tend, send
_r = {}
def rendered(uid):
    if uid not in _r: _r[uid] = render(RECS[uid])
    return _r[uid]
def budget(row, n, full):
    """the prefix a row was given: everything if it was not truncated; else the run's budget (60k rows: also the shorter retries)"""
    if not row or not row.get("truncated"): return max(n, full)
    if full == 120000: return 120000
    pc = row.get("prompt_chars") or 0
    return 60000 if pc > 55000 else (40000 if pc > 36000 else 30000)
def where(k, row, full):
    uid, qid = k; rec = RECS[uid]; qa = next(q for q in rec["qa"] if q["qa_id"] == qid)
    if qa.get("abstention"): return "unanswerable"
    n, tend, send = rendered(uid); b = budget(row, n, full); src = rec["source"]; ev = qa.get("evidence") or []
    if src == "locomo" and ev: ins = [tend.get(str(e), 10 ** 12) <= b for e in ev]
    elif src == "longmemeval" and ev: ins = [send.get(e, 10 ** 12) <= b for e in ev]
    elif src == "membench": ins = [n <= b]
    elif src == "ama_bench":
        ends = [max(tend.get(f"{x}_a", -1), tend.get(f"{x}_o", -1)) for x in sorted({int(y) for y in re.findall(r"[Ss]teps?\s+(\d+)", qa["question"])})]
        ends = [e for e in ends if e >= 0]
        if not ends: return "no label"
        ins = [e <= b for e in ends]
    else: return "no label"
    return "in" if all(ins) else ("part" if any(ins) else "out")

JUDGED = sum(1 for k in KEYS if (F120.get(k) or {}).get("judge_correct") is not None)
METRIC = "judge" if JUDGED >= 1000 else "f1"
okm = (lambda r: bool(r) and r.get("ok") and r.get("judge_correct") is not None) if METRIC == "judge" else (lambda r: bool(r) and r.get("ok"))
val = VAL[METRIC]
def paired(Ra, Rb, ks):
    """mean(b) - mean(a) over the questions both answered, histories resampled: [d, lo, hi, n, mean a, mean b]"""
    per = collections.defaultdict(lambda: [0.0, 0.0, 0])
    for k in ks:
        if okm(Ra.get(k)) and okm(Rb.get(k)): per[k[0]][0] += val(Ra[k]); per[k[0]][1] += val(Rb[k]); per[k[0]][2] += 1
    us = sorted(per)
    if not us: return [float("nan")] * 3 + [0, float("nan"), float("nan")]
    a = np.array([per[u][0] for u in us]); b = np.array([per[u][1] for u in us]); n = np.array([per[u][2] for u in us]); rs_ = np.random.RandomState(0)
    ix = rs_.randint(0, len(us), size=(4000, len(us))); bs = np.sort((b - a)[ix].sum(1) / np.maximum(1, n[ix].sum(1)))
    return [r4((b - a).sum() / n.sum()), r4(bs[100]), r4(bs[3899]), int(n.sum()), r4(a.sum() / n.sum()), r4(b.sum() / n.sum())]

OUT = {"metric": METRIC, "rows_120k_with_verdict": JUDGED, "by_benchmark": {}, "by_evidence": {}, "moved_in": {}, "against_memory": {}}
ST60 = {k: where(k, F60.get(k), 60000) for k in KEYS}; ST120 = {k: where(k, F120.get(k), 120000) for k in KEYS}
print(f"Score: {'judge accuracy (%)' if METRIC == 'judge' else 'token F1 (%), because the 120,000-character rows have no judge verdict yet'}; {JUDGED} of {len(KEYS)} rows at 120,000 characters have a verdict")
print(f"Rows at 120,000 characters: {sum(1 for k in KEYS if (F120.get(k) or {}).get('ok'))} of {len(KEYS)} answered; still truncated: " + ", ".join(f"{b} {sum(1 for k in KEYS if SRC[k] == b and (F120.get(k) or {}).get('truncated'))}" for b in BEN))

print("\n1. Full context at 120,000 against 60,000 characters, per benchmark (questions answered in both)")
for b in BEN:
    d = paired(F60, F120, [k for k in KEYS if SRC[k] == b]); OUT["by_benchmark"][b] = d
    print(f"  {b:17s} n={d[3]:4d}  60k {d[4]:5.1f}  120k {d[5]:5.1f}  change {f(d)}{'  (tie)' if d[1] <= 0 <= d[2] else ''}")

print("\n2. The same, by where the evidence lay at 60,000 characters")
for b in ("locomo", "ama_bench", "longmemeval", "membench"):
    for st in ("in", "part", "out"):
        ks = [k for k in KEYS if SRC[k] == b and ST60[k] == st]
        if len(ks) < 4: continue
        d = paired(F60, F120, ks); now = collections.Counter(ST120[k] for k in ks if okm(F60.get(k)) and okm(F120.get(k)))   # of the questions answered in both runs
        OUT["by_evidence"][f"{b}|{st}"] = {"change": d, "at_120k": dict(now)}
        print(f"  {b:12s} evidence at 60k: {st:4s} n={d[3]:3d}  60k {d[4]:5.1f}  120k {d[5]:5.1f}  change {f(d)}{'  (tie)' if d[1] <= 0 <= d[2] else ''}   at 120k: " + ", ".join(f"{k_} {v}" for k_, v in sorted(now.items())))

print("\n3. Questions whose evidence was cut off (wholly or partly) at 60,000 characters and lies inside the prompt at 120,000")
for name, bs in (("locomo", ("locomo",)), ("ama_bench", ("ama_bench",)), ("longmemeval", ("longmemeval",)), ("all three", ("locomo", "ama_bench", "longmemeval"))):
    ks = [k for k in KEYS if SRC[k] in bs and ST60[k] in ("out", "part") and ST120[k] == "in"]; ins = [k for k in KEYS if SRC[k] in bs and ST60[k] == "in"]
    if len(ks) < 4: continue
    d = paired(F60, F120, ks); d_in = paired(F60, F120, ins); OUT["moved_in"][name] = {"moved": d, "inside_at_both": d_in}
    print(f"  {name:12s} moved inside: n={d[3]:3d}  60k {d[4]:5.1f} -> 120k {d[5]:5.1f}  change {f(d)}   | inside at both budgets: n={d_in[3]:3d}  60k {d_in[4]:5.1f} -> 120k {d_in[5]:5.1f}  change {f(d_in)}")

print("\n4. The moved questions against the memory systems (harness-issued and agent-issued cells of the main configuration)")
for name, bs in (("locomo", ("locomo",)), ("all three", ("locomo", "ama_bench", "longmemeval"))):
    ks = [k for k in KEYS if SRC[k] in bs and ST60[k] in ("out", "part") and ST120[k] == "in"]
    row = {}
    for reg in ("single", "multi"):
        for s in SYS:
            d = paired(L(cell("oc", reg, s)), F120, ks); row[f"{reg}|{s}"] = d
    OUT["against_memory"][name] = row
    for reg, rn in (("single", "harness-issued"), ("multi", "agent-issued")):
        print(f"  {name:10s} {rn:15s} full context at 120k minus " + "  ".join(f"{NAME[s]} {row[f'{reg}|{s}'][4]:.1f}: {f(row[f'{reg}|{s}'])}" for s in SYS))
json.dump(OUT, open(os.path.join(HERE, "a14_budget_120k.json"), "w"), indent=1)
