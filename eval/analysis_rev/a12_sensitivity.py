"""A12: three sensitivity checks on statements of the paper, each with the same paired bootstrap over histories as the
rest (4,000 resamples, 95%).

  1. Full context against the best memory system per benchmark under harness-issued retrieval (main configuration),
     with and without the time questions. The memory systems are not given the session dates that those questions
     need, full context is; the check shows how much of full context's lead on LoCoMo and LongMemEval is that.
  2. Use of evidence on a fixed set of questions. The paper compares "right when the evidence was returned" between
     the two regimes; the two rates are over different questions, because the agent finds evidence for more of them.
     Here, per system: the questions whose evidence was returned under BOTH regimes, and the accuracy on exactly
     those under each regime; and the questions whose evidence only the agent found.
  3. Mem0's agent-issued cells with and without the store self-check: the share of questions whose evidence was
     returned and the searches per question, beside the harness-issued cells. A server that stops returning what it
     stored would show as a rate below the harness-issued one.
  4. The regime effect split by what happened to the evidence, for every system in the five configurations whose
     searches were recorded: questions whose evidence only the agent finds, questions whose evidence both regimes find,
     questions whose evidence neither finds. Each group's part of the effect is its share of the questions times the
     change in accuracy on them; the parts add up to the effect on these questions.
  5. The same questions split by how often the agent searched (its own choice, so this is a description, not a
     controlled comparison): where it searched once, the only difference to the harness-issued regime is the query it
     wrote; where it searched several times, rewriting and repetition act together.

Parts 2 and 3 read the per-question evidence record (retrieval_evidence/, see retrieval_summary.py); part 1 uses the
cell-to-file mapping, the loader and the resampling draws of a1b_stats.py, whose helper section is executed here.

  export MC_BUNDLE_EXTRACT=<root of the results bundle>
  python3 a12_sensitivity.py > a12_sensitivity.out        (also writes a12_sensitivity.json)"""
import gzip, json, os
HERE = os.path.dirname(os.path.abspath(__file__))
_src = open(os.path.join(HERE, "a1b_stats.py"), encoding="utf-8").read()
exec(_src[:_src.index('\nOUT = {"meta"')])            # cell(), base(), L(), ok, VAL, KEYS, SRC, QT, BEN, SYS, NAME, diff(), ...

r4 = lambda x: round(float(x), 4)
f = lambda t: f"{t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}]"
OUT = {"full_vs_best": {}, "evidence_fixed_set": {}, "mem0_store_check": {}, "effect_by_evidence": {}, "by_searches": {}}

# ---------------- 1. full context against the best system, with and without the time questions
TEMP = {k for k in KEYS if QT[k] == "temporal" and SRC[k] in ("locomo", "longmemeval")}
FULL = base("oc", "fullcontext")
def acc(p, ks):
    R = L(p); x = [VAL["judge"](R[k]) for k in ks if ok(R.get(k))]; return sum(x) / len(x)
print("1. Full context against the best memory system, harness-issued, DeepSeek on OpenClaw (judge accuracy; system - full context)")
for b in BEN:
    for label, ks in (("all questions", [k for k in KEYS if SRC[k] == b]), ("without time questions", [k for k in KEYS if SRC[k] == b and k not in TEMP])):
        if label != "all questions" and not any(k in TEMP for k in KEYS if SRC[k] == b): continue
        best = max(SYS, key=lambda s: acc(cell("oc", "single", s), ks))
        d = diff(FULL, cell("oc", "single", best), "judge", "w", ks)
        r = {"n": d[3], "full": r4(acc(FULL, ks)), "best": best, "best_score": r4(acc(cell("oc", "single", best), ks)), "diff": [r4(x) for x in d[:3]]}
        OUT["full_vs_best"][f"{b}|{label}"] = r
        print(f"  {b:17s} {label:23s} n={r['n']:4d}  full context {r['full']:5.1f}  best {NAME[best]:11s} {r['best_score']:5.1f}  {f(r['diff'])}{'  (tie)' if r['diff'][1] <= 0 <= r['diff'][2] else ''}")
print("  every system on LoCoMo without its time questions (system - full context):")
ks = [k for k in KEYS if SRC[k] == "locomo" and k not in TEMP]
for reg in ("single", "multi"):
    row = {}
    for s in SYS:
        d = diff(FULL, cell("oc", reg, s), "judge", "w", ks); row[s] = [r4(x) for x in d[:3]]
    OUT["full_vs_best"][f"locomo_no_time|{reg}"] = row
    print(f"    {'harness-issued' if reg == 'single' else 'agent-issued  '} " + "  ".join(f"{NAME[s]} {f(row[s])}" for s in SYS))

# ---------------- 2 and 3: the per-question evidence record
A_ = os.environ.get("MC_BUNDLE_EXTRACT")
D = f"{A_}/retrieval_evidence" if (A_ and os.path.isdir(f"{A_}/retrieval_evidence")) else f"{HERE}/retrieval_evidence"
if not os.path.isdir(D):
    print("\n2, 3. (retrieval_evidence/ is not in this copy of the results)")
else:
    meta = json.load(open(f"{D}/meta.json")); COLN = meta["columns"]
    single = [json.loads(l) for l in gzip.open(f"{D}/single.jsonl.gz", "rt")]; multi = [json.loads(l) for l in gzip.open(f"{D}/multi.jsonl.gz", "rt")]
    at = lambda x, ci: x[ci] if isinstance(x, list) else x
    ESYS = ["hs", "sm", "memos", "mem0", "memgpt"]; EN = {"mem0": "Mem0", "sm": "Supermemory", "memos": "MemOS", "hs": "Hindsight", "memgpt": "MemGPT"}
    ans = [i for i, q in enumerate(single) if not q["u"]]                       # the answerable questions
    hist = [single[i]["id"].split("|")[0] for i in range(len(single))]           # the history of each question
    rs = np.random.RandomState(0)
    def boot(idx, fn):
        """fn(list of question indices) -> value; resample the histories of idx."""
        by = collections.defaultdict(list)
        for i in idx: by[hist[i]].append(i)
        hs = sorted(by); obs = fn(idx); bs = []
        for _ in range(4000):
            pick = [j for h in (hs[x] for x in rs.randint(0, len(hs), size=len(hs))) for j in by[h]]
            bs.append(fn(pick))
        bs = np.sort(np.array(bs)); return [r4(obs), r4(bs[int(.025 * len(bs))]), r4(bs[int(.975 * len(bs)) - 1])]

    print("\n2. Use of evidence on a fixed set (main configuration; answerable questions with labelled evidence, n=%d)" % len(ans))
    ci = 0
    for s in ESYS:
        gs = lambda i: at(single[i]["s"][s]["g"], ci); gm = lambda i: at(multi[i]["s"][s]["g"], ci)
        vs = lambda i: at(single[i]["s"][s]["v"], ci); vm = lambda i: at(multi[i]["s"][s]["v"], ci)
        good = [i for i in ans if vs(i) is not None and vm(i) is not None]
        both = [i for i in good if gs(i) == 1 and gm(i) == 1]; only_a = [i for i in good if gs(i) != 1 and gm(i) == 1]; only_h = [i for i in good if gs(i) == 1 and gm(i) != 1]
        m = lambda v, idx: 100.0 * sum(v(i) for i in idx) / len(idx) if idx else float("nan")
        d = boot(both, lambda idx: m(vm, idx) - m(vs, idx))
        r = {"n_both": len(both), "harness": r4(m(vs, both)), "agent": r4(m(vm, both)), "diff": d,
             "n_only_agent": len(only_a), "only_agent_acc_agent": r4(m(vm, only_a)), "only_agent_acc_harness": r4(m(vs, only_a)), "n_only_harness": len(only_h),
             "right_if_returned_harness": r4(m(vs, [i for i in good if gs(i) == 1])), "right_if_returned_agent": r4(m(vm, [i for i in good if gm(i) == 1]))}
        OUT["evidence_fixed_set"][s] = r
        print(f"  {EN[s]:12s} evidence returned in both regimes: n={r['n_both']:3d}  right {r['harness']:5.1f} -> {r['agent']:5.1f}  {f(d)}{'  (tie)' if d[1] <= 0 <= d[2] else ''}"
              f" | found only by the agent: n={r['n_only_agent']:3d}, right there {r['only_agent_acc_agent']:5.1f} (harness-issued {r['only_agent_acc_harness']:5.1f}) | only by the harness: n={r['n_only_harness']}"
              f" | as in the paper, over different questions: {r['right_if_returned_harness']:.1f} -> {r['right_if_returned_agent']:.1f}")

    print("\n3. Mem0: share of the answerable questions whose evidence was returned (store self-check: main agent-issued cell and both Hermes cells)")
    CHECKED = {("multi", 0), ("multi", 1), ("single", 1)}
    for reg, recs in (("single", single), ("multi", multi)):
        for ci, cn in enumerate(COLN):
            g = [at(recs[i]["s"]["mem0"]["g"], ci) for i in ans]; v = [at(recs[i]["s"]["mem0"]["v"], ci) for i in ans]
            nq = [at(recs[i]["s"]["mem0"].get("nq"), ci) for i in ans] if reg == "multi" else None
            per = {}
            for b in ("locomo", "longmemeval", "membench"):
                x = [at(recs[i]["s"]["mem0"]["g"], ci) for i in ans if single[i]["src"] == b]; per[b] = r4(100.0 * sum(1 for y in x if y == 1) / len(x))
            r = {"returned": r4(100.0 * sum(1 for y in g if y == 1) / len(g)), "right": r4(100.0 * sum(1 for y in v if y == 1) / sum(1 for y in v if y is not None)),
                 "searches": (r4(sum(y for y in nq if y is not None) / sum(1 for y in nq if y is not None)) if nq else None), "self_check": (reg, ci) in CHECKED, **per}
            OUT["mem0_store_check"][f"{reg}|{cn}"] = r
            print(f"  {'harness-issued' if reg == 'single' else 'agent-issued  '} {cn:28s} returned {r['returned']:5.1f}%  (LoCoMo {per['locomo']:.1f}, LongMemEval {per['longmemeval']:.1f}, MemBench {per['membench']:.1f})"
                  f"  right {r['right']:5.1f}%" + (f"  searches {r['searches']:.2f}" if nq else "") + ("   [with the self-check]" if r["self_check"] else ""))

if os.path.isdir(D):
    print("\n4. Regime effect on the answerable questions with labelled evidence, split by what happened to the evidence")
    print("   (new = evidence returned only under agent-issued retrieval; both = under both; none = under neither; lost = only under harness-issued)")
    xs, ys, lab = [], [], []
    for ci, cn in enumerate(COLN):
        for s in ESYS:
            g1 = lambda i: at(single[i]["s"][s]["g"], ci) == 1; g2 = lambda i: at(multi[i]["s"][s]["g"], ci) == 1
            v1 = lambda i: at(single[i]["s"][s]["v"], ci); v2 = lambda i: at(multi[i]["s"][s]["v"], ci)
            good = [i for i in ans if v1(i) is not None and v2(i) is not None]; n = len(good)
            grp = {"new": [i for i in good if not g1(i) and g2(i)], "both": [i for i in good if g1(i) and g2(i)],
                   "none": [i for i in good if not g1(i) and not g2(i)], "lost": [i for i in good if g1(i) and not g2(i)]}
            eff = 100.0 * (sum(v2(i) for i in good) - sum(v1(i) for i in good)) / n
            r = {"n": n, "effect": r4(eff)}
            for k, x in grp.items():
                r[k] = {"share": r4(100.0 * len(x) / n), "points": r4(100.0 * (sum(v2(i) for i in x) - sum(v1(i) for i in x)) / n),
                        "change_within": r4(100.0 * (sum(v2(i) for i in x) - sum(v1(i) for i in x)) / len(x)) if x else None}
            OUT["effect_by_evidence"][f"{cn}|{s}"] = r; xs.append(r["new"]["share"]); ys.append(eff); lab.append((cn, s))
            print(f"  {cn[:26]:26s} {EN[s]:12s} effect {eff:+6.1f} | new {r['new']['share']:4.1f}% of questions, {r['new']['points']:+5.1f} points | both {r['both']['share']:4.1f}%, {r['both']['points']:+5.1f}"
                  f" (change on them {r['both']['change_within']:+.1f}) | none {r['none']['share']:4.1f}%, {r['none']['points']:+5.1f} | lost {r['lost']['share']:3.1f}%, {r['lost']['points']:+.1f}")
    xs, ys = np.array(xs), np.array(ys); rr = float(np.corrcoef(xs, ys)[0, 1])
    slope, icpt = np.polyfit(xs, ys, 1)
    OUT["effect_by_evidence"]["summary"] = {"cells": len(xs), "corr_new_share_vs_effect": r4(rr), "slope": r4(slope), "intercept": r4(icpt),
                                            "both_change_by_configuration": {cn: [r4(OUT["effect_by_evidence"][f"{cn}|{s}"]["both"]["change_within"]) for s in ESYS] for cn in COLN}}
    print(f"  across the {len(xs)} system-configuration cells: correlation between the share of questions whose evidence only the agent finds and the regime effect r = {rr:.2f}; "
          f"least-squares line: effect = {slope:.2f} x share {icpt:+.1f}")
    SUB = (("openclaw", "the cells under OpenClaw", lambda cn, s: "Hermes" not in cn),
           ("without_memgpt", "the cells without MemGPT-engine", lambda cn, s: s != "memgpt"),
           ("without_memgpt_mem0", "the cells without MemGPT-engine and Mem0", lambda cn, s: s not in ("memgpt", "mem0")))
    OUT["effect_by_evidence"]["summary"]["corr_subsets"] = {}
    for key, name, keep in SUB:                                    # how much of the correlation the two systems that gain most carry
        ix = [i for i, (cn, s) in enumerate(lab) if keep(cn, s)]; rs_ = float(np.corrcoef(xs[ix], ys[ix])[0, 1])
        OUT["effect_by_evidence"]["summary"]["corr_subsets"][key] = {"cells": len(ix), "corr": r4(rs_)}
        print(f"    the same correlation over {name} ({len(ix)}): r = {rs_:.2f}")
    for cn in COLN:
        b = [OUT["effect_by_evidence"][f"{cn}|{s}"]["both"]["change_within"] for s in ESYS]
        print(f"  change in accuracy on the questions whose evidence both regimes return, {cn}: " + ", ".join(f"{EN[s]} {x:+.1f}" for s, x in zip(ESYS, b)) + f" | mean {np.mean(b):+.1f}")

if os.path.isdir(D):
    print("\n5. The same questions by how often the agent searched (one search: only the query differs from the harness-issued regime)")
    T = collections.Counter()
    for ci, cn in enumerate(COLN):
        for s in ESYS:
            nqv = lambda i: at(multi[i]["s"][s].get("nq"), ci)
            good = [i for i in ans if at(single[i]["s"][s]["v"], ci) is not None and at(multi[i]["s"][s]["v"], ci) is not None and nqv(i) is not None]
            g1 = lambda i: at(single[i]["s"][s]["g"], ci) == 1; g2 = lambda i: at(multi[i]["s"][s]["g"], ci) == 1
            v1 = lambda i: at(single[i]["s"][s]["v"], ci); v2 = lambda i: at(multi[i]["s"][s]["v"], ci)
            grp = {"one": [i for i in good if nqv(i) == 1], "several": [i for i in good if nqv(i) >= 2]}
            new = [i for i in good if not g1(i) and g2(i)]; r = {"n": len(good), "no_search": sum(1 for i in good if nqv(i) == 0), "new": len(new), "new_with_one_search": sum(1 for i in new if nqv(i) == 1)}
            T["all"] += len(good); T["none"] += r["no_search"]; T["new"] += len(new); T["new1"] += r["new_with_one_search"]
            for nm, x in grp.items():
                r[nm] = {"n": len(x), "evidence_harness": r4(100.0 * sum(1 for i in x if g1(i)) / max(1, len(x))), "evidence_agent": r4(100.0 * sum(1 for i in x if g2(i)) / max(1, len(x))),
                         "accuracy_harness": r4(100.0 * sum(v1(i) for i in x) / max(1, len(x))), "accuracy_agent": r4(100.0 * sum(v2(i) for i in x) / max(1, len(x)))}
                T[nm] += len(x); T[nm + "g1"] += sum(1 for i in x if g1(i)); T[nm + "g2"] += sum(1 for i in x if g2(i)); T[nm + "v1"] += sum(v1(i) for i in x); T[nm + "v2"] += sum(v2(i) for i in x)
            OUT["by_searches"][f"{cn}|{s}"] = r
            print(f"  {cn[:26]:26s} {EN[s]:12s} one search {len(grp['one']):3d}, several {len(grp['several']):3d} | evidence only the agent finds {len(new):3d}, with one search {r['new_with_one_search']:3d}"
                  f" | one: evidence {r['one']['evidence_harness']:.0f}% -> {r['one']['evidence_agent']:.0f}%, accuracy {r['one']['accuracy_harness']:.0f} -> {r['one']['accuracy_agent']:.0f}"
                  f" | several: evidence {r['several']['evidence_harness']:.0f}% -> {r['several']['evidence_agent']:.0f}%, accuracy {r['several']['accuracy_harness']:.0f} -> {r['several']['accuracy_agent']:.0f}")
    S5 = {"question_cells": T["all"], "no_search": T["none"], "one_search": T["one"], "several": T["several"], "one_search_share": r4(100.0 * T["one"] / T["all"]),
          "new": T["new"], "new_with_one_search": T["new1"], "new_with_one_search_share": r4(100.0 * T["new1"] / T["new"])}
    for nm in ("one", "several"):
        S5[nm + "_evidence_harness"] = r4(100.0 * T[nm + "g1"] / T[nm]); S5[nm + "_evidence_agent"] = r4(100.0 * T[nm + "g2"] / T[nm])
        S5[nm + "_accuracy_harness"] = r4(100.0 * T[nm + "v1"] / T[nm]); S5[nm + "_accuracy_agent"] = r4(100.0 * T[nm + "v2"] / T[nm])
    OUT["by_searches"]["summary"] = S5
    print(f"  pooled over the 25 cells ({T['all']} question-cells): one search {T['one']} ({S5['one_search_share']:.1f}%), several {T['several']}, none {T['none']}")
    print(f"  evidence only the agent finds: {T['new']} question-cells, {T['new1']} of them with one search ({S5['new_with_one_search_share']:.1f}%)")
    for nm in ("one", "several"):
        print(f"  {nm:8s}: evidence returned {S5[nm + '_evidence_harness']:.1f}% harness-issued -> {S5[nm + '_evidence_agent']:.1f}% agent-issued | accuracy {S5[nm + '_accuracy_harness']:.1f} -> {S5[nm + '_accuracy_agent']:.1f}")

json.dump(OUT, open(os.path.join(HERE, "a12_sensitivity.json"), "w"), indent=1)
