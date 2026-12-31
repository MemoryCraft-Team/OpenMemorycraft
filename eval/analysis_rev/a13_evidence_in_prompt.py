"""A13: full context against the memory systems, split by whether the evidence a question needs is inside the prompt.

The full-context condition places the rendered history in the prompt up to a fixed budget of 60,000 characters and
cuts the rest (harness.render_memory). This script renders every history the same way, finds where each question's
evidence lies, and compares full context with the memory systems on the questions whose evidence is inside the prompt
and on those whose evidence was cut off.

Where the evidence is:
  LoCoMo        the labelled evidence turns (exact)
  LongMemEval   the labelled evidence sessions (exact)
  MemBench      every history fits the budget, so the evidence is always inside (exact)
  AMA-Bench     the steps that the question cites by number (proxy; questions that cite no step are left out)
  MemoryAgentBench  the gold answer string, at least five characters and not a number (proxy; a weak one, because a
                short answer can occur in the text without being the evidence; reported for the cut-off side only)
A question counts as "in" when all of its evidence ends inside the budget of its own full-context row (a row that
timed out was asked again with a shorter prefix, which its prompt length shows), "out" when none does, "part" else.
Questions without an answer in the history are left out.

Intervals: 95%, paired, 4,000 resamples of the histories of the questions compared (as everywhere else).

  export MC_BUNDLE_EXTRACT=<root of the results bundle>      # the judged rows
  export MC_SAMPLE=<sample_e1_rev1.jsonl>                    # the aligned sample WITH its text (eval/make_e1_rev_sample.py);
                                                             # default: <root>/sample_e1_rev1.jsonl, then eval/sample_e1_rev1.jsonl
  python3 a13_evidence_in_prompt.py > a13_evidence_in_prompt.out      (also writes a13_evidence_in_prompt.json)"""
import collections, json, os, re
HERE = os.path.dirname(os.path.abspath(__file__))
_src = open(os.path.join(HERE, "a1b_stats.py"), encoding="utf-8").read()
exec(_src[:_src.index('\nOUT = {"meta"')])            # cell(), base(), L(), ok, VAL, KEYS, SRC, QT, BEN, SYS, NAME, COLS, A, ...

SAMPLE = next((p for p in (os.environ.get("MC_SAMPLE"), f"{A}/sample_e1_rev1.jsonl", os.path.join(HERE, "..", "sample_e1_rev1.jsonl")) if p and os.path.exists(p)), None)
if not SAMPLE: raise SystemExit("the aligned sample with its text was not found: set MC_SAMPLE (see the docstring)")
RECS = {r["uid"]: r for r in (json.loads(l) for l in open(SAMPLE, encoding="utf-8"))}
BUDGET = 60000

def render(rec):
    """harness.render_memory, with the end offset of every turn and session"""
    pos = 0; tend = {}; send = {}; parts = []
    for s in rec["sessions"]:
        ts = f" ({s['timestamp']})" if s.get("timestamp") else ""
        line = f"### {s['session_id']}{ts}"; parts.append(line); pos += len(line) + 1
        for t in s["turns"]:
            who = t.get("speaker") or t.get("role") or "?"; line = f"{who}: {t['content']}"; parts.append(line); pos += len(line) + 1
            tend[str(t.get("turn_id"))] = pos - 1
        send[s["session_id"]] = pos - 1
    return "\n".join(parts), tend, send
_r = {}
def rendered(uid):
    if uid not in _r: _r[uid] = render(RECS[uid])
    return _r[uid]
def budget_of(row, text_len):
    """the prefix this row was given: 60,000 characters, or the shorter one of a row asked again after a time-out"""
    if not row or not row.get("truncated"): return max(text_len, BUDGET)
    pc = row.get("prompt_chars") or 0
    return BUDGET if pc > 55000 else (40000 if pc > 36000 else 30000)
def where(k, fc_row):
    uid, qid = k; rec = RECS[uid]; qa = next(q for q in rec["qa"] if q["qa_id"] == qid)
    if qa.get("abstention"): return "unanswerable"
    text, tend, send = rendered(uid); b = budget_of(fc_row, len(text)); src = rec["source"]; ev = qa.get("evidence") or []
    if src == "locomo" and ev: ins = [tend.get(str(e), 10 ** 12) <= b for e in ev]
    elif src == "longmemeval" and ev: ins = [send.get(e, 10 ** 12) <= b for e in ev]
    elif src == "membench": ins = [len(text) <= b]
    elif src == "ama_bench":
        ends = [max(tend.get(f"{n}_a", -1), tend.get(f"{n}_o", -1)) for n in sorted({int(x) for x in re.findall(r"[Ss]teps?\s+(\d+)", qa["question"])})]
        ends = [e for e in ends if e >= 0]
        if not ends: return "no label"
        ins = [e <= b for e in ends]
    elif src == "memoryagentbench":
        ans = [a.strip() for a in ([qa.get("answer")] + list((qa.get("metadata") or {}).get("answers_all") or [])) if isinstance(a, str)]
        ans = [a for a in ans if len(a) >= 5 and not re.fullmatch(r"[\d.,\s%-]+", a)]
        low = text.lower(); found = [a for a in ans if a.lower() in low]
        if not found: return "no label"
        ins = [any(a.lower() in low[:b] for a in found)]
    else: return "no label"
    return "in" if all(ins) else ("part" if any(ins) else "out")

r4 = lambda x: round(float(x), 4)
f = lambda t: f"{t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}]"
def acc(p, ks):
    R = L(p); x = [VAL["judge"](R[k]) for k in ks if ok(R.get(k))]; return sum(x) / len(x) if x else float("nan")
def paired(pa, pb, ks):
    """mean(b) - mean(a) on the questions both answered, histories of these questions resampled; [d, lo, hi, n]"""
    Ra, Rb = L(pa), L(pb); v = VAL["judge"]; per = collections.defaultdict(lambda: [0.0, 0])
    for k in ks:
        if ok(Ra.get(k)) and ok(Rb.get(k)): per[k[0]][0] += v(Rb[k]) - v(Ra[k]); per[k[0]][1] += 1
    us = sorted(per)
    if not us: return [float("nan")] * 3 + [0]
    d = np.array([per[u][0] for u in us]); n = np.array([per[u][1] for u in us]); rs_ = np.random.RandomState(0)
    ix = rs_.randint(0, len(us), size=(4000, len(us))); bs = np.sort(d[ix].sum(1) / np.maximum(1, n[ix].sum(1)))
    return [r4(d.sum() / n.sum()), r4(bs[100]), r4(bs[3899]), int(n.sum())]

OUT = {"budget": BUDGET, "retained": {}, "counts": {}, "by_benchmark": {}, "pooled": {}, "backbones": {}}
FC = base("oc", "fullcontext"); ST = {k: where(k, L(FC).get(k)) for k in KEYS}
print(f"1. How much of a history the prompt holds ({BUDGET:,} characters over the rendered length), per benchmark")
for b in BEN:
    x = sorted(min(1.0, BUDGET / max(1, len(rendered(u)[0]))) for u in UIDS if SRC[BY_UID[u][0]] == b)
    OUT["retained"][b] = {"median": r4(100 * x[len(x) // 2]), "min": r4(100 * x[0]), "histories_cut": sum(1 for y in x if y < 1), "histories": len(x)}
    print(f"  {b:17s} median {100 * x[len(x) // 2]:5.1f}%   smallest {100 * x[0]:5.1f}%   histories cut: {sum(1 for y in x if y < 1)} of {len(x)}")

print("\n2. Where the evidence is (main configuration's full-context rows)")
for b in BEN:
    c = collections.Counter(ST[k] for k in KEYS if SRC[k] == b); OUT["counts"][b] = dict(c)
    lab = c["in"] + c["part"] + c["out"]
    print(f"  {b:17s} in {c['in']:3d}  part {c['part']:3d}  out {c['out']:3d}  | unanswerable {c['unanswerable']:3d}  no label {c['no label']:3d} | evidence wholly in the prompt for {100 * c['in'] / max(1, lab):.1f}% of {lab}")

print("\n3. Full context minus the best memory system, by where the evidence is (main configuration; judge accuracy)")
for reg, rn in (("single", "harness-issued"), ("multi", "agent-issued")):
    print(f"  -- {rn}")
    for b in BEN:
        for st in ("in", "out"):
            ks = [k for k in KEYS if SRC[k] == b and ST[k] == st]
            if len(ks) < 20: continue
            best = max(SYS, key=lambda s: acc(cell("oc", reg, s), ks)); d = paired(cell("oc", reg, best), FC, ks)
            OUT["by_benchmark"][f"{reg}|{b}|{st}"] = {"n": len(ks), "full": r4(acc(FC, ks)), "best": best, "best_score": r4(acc(cell("oc", reg, best), ks)), "full_minus_best": d,
                                                      "systems": {s: r4(acc(cell("oc", reg, s), ks)) for s in SYS}}
            print(f"  {b:17s} evidence {st:3s} n={len(ks):3d}  full context {acc(FC, ks):5.1f}  best {NAME[best]:11s} {acc(cell('oc', reg, best), ks):5.1f}  full - best {f(d)}{'  (tie)' if d[1] <= 0 <= d[2] else ''}")

print("\n4. Pooled over the benchmarks (exact labels: LoCoMo, LongMemEval, MemBench; with AMA-Bench's proxy added)")
SETS = {"exact": ("locomo", "longmemeval", "membench"), "exact+ama": ("locomo", "longmemeval", "membench", "ama_bench")}
for name, bs in SETS.items():
    for st in ("in", "out"):
        ks = [k for k in KEYS if SRC[k] in bs and ST[k] == st]
        row = {"n": len(ks), "full": r4(acc(FC, ks)), "nohist": r4(acc(base("oc", "nohistory"), ks))}
        for reg in ("single", "multi"):
            for s in SYS:
                row[f"{reg}|{s}"] = r4(acc(cell("oc", reg, s), ks)); row[f"{reg}|{s}|full_minus"] = paired(cell("oc", reg, s), FC, ks)
        OUT["pooled"][f"{name}|{st}"] = row
        print(f"  {name:10s} evidence {st:3s} n={len(ks):3d}  full context {row['full']:5.1f}  no history {row['nohist']:4.1f} | harness-issued " + "  ".join(f"{NAME[s]} {row['single|' + s]:.1f}" for s in SYS)
              + " | agent-issued " + "  ".join(f"{NAME[s]} {row['multi|' + s]:.1f}" for s in SYS))
        print(f"  {'':10s}          full context minus each system, harness-issued: " + "  ".join(f"{NAME[s]} {f(row['single|' + s + '|full_minus'])}" for s in SYS))
        print(f"  {'':10s}          full context minus each system, agent-issued:   " + "  ".join(f"{NAME[s]} {f(row['multi|' + s + '|full_minus'])}" for s in SYS))

print("\n5. Every configuration: full context and the best memory system of each regime, evidence in the prompt against cut off (exact labels and AMA-Bench's proxy)")
CONF = {"oc": "DeepSeek, OpenClaw", "hermes": "DeepSeek, Hermes", "luna": "gpt-5.6-luna, OpenClaw", "hluna": "gpt-5.6-luna, Hermes", "qwen": "Qwen3.8-27B", "gemma": "Gemma-4-26B"}
for col, cn in CONF.items():
    fc = base(col, "fullcontext"); st = {k: where(k, L(fc).get(k)) for k in KEYS}; row = {}
    for s_ in ("in", "out"):
        ks = [k for k in KEYS if SRC[k] in SETS["exact+ama"] and st[k] == s_]
        bh = max(SYS, key=lambda s: acc(cell(col, "single", s), ks)); ba = max(SYS, key=lambda s: acc(cell(col, "multi", s), ks))
        row[s_] = {"n": len(ks), "full": r4(acc(fc, ks)), "best_h": bh, "full_minus_best_h": paired(cell(col, "single", bh), fc, ks), "best_a": ba, "full_minus_best_a": paired(cell(col, "multi", ba), fc, ks)}
    OUT["backbones"][col] = row
    print(f"  {cn:24s} in (n={row['in']['n']}): full context {row['in']['full']:5.1f}, minus best harness-issued ({NAME[row['in']['best_h']]}) {f(row['in']['full_minus_best_h'])}, minus best agent-issued ({NAME[row['in']['best_a']]}) {f(row['in']['full_minus_best_a'])}")
    print(f"  {'':24s} out (n={row['out']['n']}): full context {row['out']['full']:5.1f}, minus best harness-issued ({NAME[row['out']['best_h']]}) {f(row['out']['full_minus_best_h'])}, minus best agent-issued ({NAME[row['out']['best_a']]}) {f(row['out']['full_minus_best_a'])}")

print("\n6. MemoryAgentBench, answer-string proxy (weak): questions whose answer string lies beyond the prompt")
ks = [k for k in KEYS if SRC[k] == "memoryagentbench" and ST[k] == "out"]
best = max(SYS, key=lambda s: acc(cell("oc", "single", s), ks)); d = paired(cell("oc", "single", best), FC, ks)
OUT["mab_out"] = {"n": len(ks), "full": r4(acc(FC, ks)), "best": best, "best_score": r4(acc(cell("oc", "single", best), ks)), "full_minus_best": d}
print(f"  n={len(ks)}  full context {acc(FC, ks):.1f}  best {NAME[best]} {acc(cell('oc', 'single', best), ks):.1f}  full - best {f(d)}")

print("\n7. Without the time questions (the memory systems are not given session dates): evidence in the prompt, main configuration, harness-issued")
TEMP = {k for k in KEYS if QT[k] == "temporal" and SRC[k] in ("locomo", "longmemeval")}
OUT["no_time"] = {}
for name, bs in (("locomo", ("locomo",)), ("longmemeval", ("longmemeval",)), ("exact+ama", SETS["exact+ama"])):
    for st in ("in", "out"):
        ks = [k for k in KEYS if SRC[k] in bs and ST[k] == st and k not in TEMP]
        if len(ks) < 20: continue
        best = max(SYS, key=lambda s: acc(cell("oc", "single", s), ks)); d = paired(cell("oc", "single", best), FC, ks)
        OUT["no_time"][f"{name}|{st}"] = {"n": len(ks), "full": r4(acc(FC, ks)), "best": best, "best_score": r4(acc(cell("oc", "single", best), ks)), "full_minus_best": d}
        print(f"  {name:12s} evidence {st:3s} n={len(ks):3d}  full context {acc(FC, ks):5.1f}  best {NAME[best]:11s} {acc(cell('oc', 'single', best), ks):5.1f}  full - best {f(d)}{'  (tie)' if d[1] <= 0 <= d[2] else ''}")

print("\n8. MemoryAgentBench by question type and where the answer string lies (weak proxy), main configuration")
OUT["mab_types"] = {}
MT = collections.Counter(QT[k] for k in KEYS if SRC[k] == "memoryagentbench")
for qt, _n in MT.most_common():
    for st in ("in", "out", "no label"):
        ks = [k for k in KEYS if SRC[k] == "memoryagentbench" and QT[k] == qt and ST[k] == st]
        if len(ks) < 10: continue
        row = {"n": len(ks), "full": r4(acc(FC, ks))}
        for reg in ("single", "multi"):
            for s_ in SYS: row[f"{reg}|{s_}"] = r4(acc(cell("oc", reg, s_), ks))
            best = max(SYS, key=lambda s_: acc(cell("oc", reg, s_), ks)); row[f"{reg}|best"] = best; row[f"{reg}|full_minus_best"] = paired(cell("oc", reg, best), FC, ks)
        OUT["mab_types"][f"{qt}|{st}"] = row
        print(f"  {qt[:26]:26s} answer {st:8s} n={len(ks):3d}  full context {row['full']:5.1f} | harness-issued " + "  ".join(f"{NAME[s_]} {row['single|' + s_]:.1f}" for s_ in SYS)
              + f" | full - best {f(row['single|full_minus_best'])}")
json.dump(OUT, open(os.path.join(HERE, "a13_evidence_in_prompt.json"), "w"), indent=1)
