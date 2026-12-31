"""Does the cost-accuracy frontier depend on the framework release? (cost section: "The full-context reference
depends on the framework release"; supplement, version check)

In the paper's frontier, Mem0 and the two baselines are the cells run under the older release of the first framework
and the other four systems are the cells run under the newer one; each query cost is set against the full-context
query of its own release. Three conditions were also run under the newer release (the version check: no history,
full context, and Mem0 in both regimes). This script rebuilds the frontier of the main configuration with EVERY
condition under the newer release: query cost per question in uncached-input-token equivalents (rho_hit 0.20,
rho_out 2.0) and judge accuracy as the unweighted mean over the five benchmarks, on the 1,209 questions. A condition
is on the frontier when no other is cheaper and at least as accurate, the rule of the paper's figure
(plot_pareto_rev.py).

It also prints
  - the frontier as reported, for comparison, and whether both have the same members;
  - the range of Mem0's accuracy over which the members stay the same (the Mem0 rows of the version check are from a
    run that met the store fault, which lowers their accuracy);
  - the Mem0 cells of the version check against the Mem0 cell of the same period, run without the store self-check,
    and against the reported cell, each as a paired difference with its 95% interval;
  - the robustness check that the paper cites and the supplement tabulates ("without_mem0" in the JSON): Mem0 is left
    out, the other four systems are held fixed, and the frontier is built once with the baselines' rows of the older
    release and once with those of the newer one, under the unweighted and the question-weighted mean. The parts above
    that use Mem0's rows of the version check are diagnostics.

  export MC_BUNDLE_EXTRACT=<root of the results>
  python3 a6_release_frontier.py > a6_release_frontier.out        (also writes a6_release_frontier.json)

Inputs: a6_costs.json and a6_release_check.json (run a6_costs.py and a6_release_check.py first); the judged rows,
read with the loader, the cell-to-file mapping and the resampling draws of ../analysis_rev/a1b_stats.py, whose helper
section is executed here (4,000 resamples of histories within each benchmark, seed 0)."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
_src = open(os.path.join(HERE, "..", "analysis_rev", "a1b_stats.py"), encoding="utf-8").read()
exec(_src[:_src.index('\nOUT = {"meta"')])            # cell(), base(), L(), score(), diff(), E, R1, SYS, KEYS, BEN, ...

RH, RO = 0.20, 2.0
teq = lambda c: c["miss"] + RH * c["hit"] + RO * c["out"]
CST = json.load(open(f"{HERE}/a6_costs.json"))["cells"]; REL = json.load(open(f"{HERE}/a6_release_check.json"))
LABEL = {"hindsight": "Hindsight", "supermemory": "Supermemory", "memos": "MemOS", "memgpt": "MemGPT-engine"}
REG = (("single", "harness"), ("multi", "agent"))
VC_B = f"{R1}/e13b/e13b-deepseek-v4-flash"; VC_M = f"{R1}/e13c/e13c-deepseek-v4-flash"      # the version-check runs under the newer release
NEWER = {"no history": f"{VC_B}/baseline-nohistory.jsonl", "full context": f"{VC_B}/baseline-fullcontext.jsonl",
         "harness": f"{VC_M}/mem0.jsonl", "agent": f"{VC_M}/mem0-e1.jsonl"}
SAME_PERIOD = {"harness": f"{E}/eq-e0/mem0.jsonl", "agent": f"{E}/eq-e1/mem0-e1.jsonl"}     # Mem0 as it ran when the version check was made (no store self-check)
REPORTED = {"harness": cell("oc", "single", "mem0"), "agent": cell("oc", "multi", "mem0")}
acc = lambda p: score(p, "judge", "u")

def frontier(P):
    """The paper's rule: a condition is dominated when another is cheaper and at least as accurate (one of the two strictly)."""
    for a in P:
        a["frontier"] = not any(b is not a and b["cost"] <= a["cost"] and b["judge_u"] >= a["judge_u"] and (b["cost"] < a["cost"] or b["judge_u"] > a["judge_u"]) for b in P)
    return sorted(P, key=lambda q: q["cost"])
def others(reg):
    return [dict(name=LABEL[s], cost=teq(CST[f"{s} {reg}"]), judge_u=acc(cell("oc", reg, s)), rows="reported") for s in ("hindsight", "supermemory", "memos", "memgpt")]
def newer(reg, rn, mem0_acc=None):
    N = REL["newer"]
    P = [dict(name="No history", cost=N["no history"]["teq"], judge_u=acc(NEWER["no history"]), rows="version check"),
         dict(name="Mem0", cost=N[f"Mem0 {rn}-issued"]["teq"], judge_u=acc(NEWER[rn]) if mem0_acc is None else mem0_acc, rows="version check"),
         dict(name="Full context", cost=N["full context"]["teq"], judge_u=acc(NEWER["full context"]), rows="version check")] + others(reg)
    for q in P: q["share_of_full_context"] = q["cost"] / N["full context"]["teq"]
    return frontier(P)
def reported(reg, rn):
    O, N = REL["older"], REL["newer"]
    P = [dict(name="No history", cost=O["no history"]["teq"], judge_u=acc(base("oc", "nohistory")), rows="reported", ref=O["full context"]["teq"]),
         dict(name="Mem0", cost=O[f"Mem0 {rn}-issued"]["teq"], judge_u=acc(REPORTED[rn]), rows="reported", ref=O["full context"]["teq"]),
         dict(name="Full context", cost=O["full context"]["teq"], judge_u=acc(base("oc", "fullcontext")), rows="reported", ref=O["full context"]["teq"])]
    P += [dict(q, ref=N["full context"]["teq"]) for q in others(reg)]
    for q in P: q["own_cost"] = q["cost"]; q["cost"] = q["share_of_full_context"] = q["own_cost"] / q.pop("ref")      # the figure's x axis: share of the same-release full-context query
    return frontier(P)
members = lambda P: [q["name"] for q in P if q["frontier"]]
rnd = lambda P, keys: [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in q.items() if k in keys} for q in P]

OUT = {"rho_hit": RH, "rho_out": RO, "newer_release": {}, "as_reported": {}, "same_members": {}, "mem0_accuracy_range_with_same_members": {}, "mem0_version_check": {}}
for reg, rn in REG:
    P = newer(reg, rn); Q = reported(reg, rn)
    OUT["newer_release"][rn] = rnd(P, ("name", "cost", "share_of_full_context", "judge_u", "rows", "frontier"))
    OUT["as_reported"][rn] = rnd(Q, ("name", "own_cost", "share_of_full_context", "judge_u", "frontier"))
    OUT["same_members"][rn] = sorted(members(P)) == sorted(members(Q))
    print(f"\n{rn}-issued retrieval, every condition under the newer release (query cost in uncached-input-token equivalents, share of the full-context query, judge accuracy %)")
    for q in P: print(f"   {q['name']:14s} {q['cost']:9.0f} {q['share_of_full_context']:6.2f}  {q['judge_u']:5.1f}   {'on the frontier' if q['frontier'] else 'dominated':16s} {q['rows']}")
    print("   frontier:", " -> ".join(members(P)))
    print(f"   as reported (each cost as a share of the full-context query of its own release): " + ", ".join(f"{q['name']} {q['share_of_full_context']:.2f} / {q['judge_u']:.1f}" for q in Q))
    print("   frontier as reported:", " -> ".join(members(Q)), "| same members:", "yes" if OUT["same_members"][rn] else "NO")
    # how far could Mem0's accuracy move before the members change? (its cost is that of the version check)
    same = [x / 10 for x in range(0, 1001) if sorted(members(newer(reg, rn, x / 10))) == sorted(members(P))]
    lo, hi = min(same), max(same); assert same == [x / 10 for x in range(int(round(lo * 10)), int(round(hi * 10)) + 1)]          # one unbroken range
    OUT["mem0_accuracy_range_with_same_members"][rn] = {"from": lo, "to": hi, "version_check": round(acc(NEWER[rn]), 4), "reported_cell": round(acc(REPORTED[rn]), 4),
                                                        "reported_cell_inside": lo <= acc(REPORTED[rn]) <= hi}
    print(f"   the members stay the same for any Mem0 accuracy from {lo:.1f} to {hi:.1f} (version check {acc(NEWER[rn]):.1f}, reported cell {acc(REPORTED[rn]):.1f})")

print("\nThe cells of the version check against the cells of the older release (newer minus older, judge accuracy unweighted over benchmarks, points, 95% interval over histories)")
def both(pa, pb):                 # unweighted over benchmarks, the frontier's accuracy; the question-weighted figures are in ../analysis_rev/a10_side_checks.py
    u = diff(pa, pb, "judge", "u")
    return {"older": round(acc(pa), 4), "newer": round(acc(pb), 4), "difference": [round(x, 4) for x in u[:3]], "n": u[3]}
show = lambda r: f"{r['older']:.1f} -> {r['newer']:.1f}, {fmt(r['difference'])}; n = {r['n']}"
for name, pa, pb in (("no history", base("oc", "nohistory"), NEWER["no history"]), ("full context", base("oc", "fullcontext"), NEWER["full context"])):
    OUT["mem0_version_check"][name] = both(pa, pb); print(f"   {name:58s} {show(OUT['mem0_version_check'][name])}")
for rn in ("harness", "agent"):
    r = both(SAME_PERIOD[rn], NEWER[rn]); OUT["mem0_version_check"][f"Mem0 {rn}-issued, against the cell of the same period (no store self-check)"] = r
    print(f"   {'Mem0 ' + rn + '-issued, against the cell of the same period':58s} {show(r)}")
    if REPORTED[rn] != SAME_PERIOD[rn]:
        r = both(REPORTED[rn], NEWER[rn]); OUT["mem0_version_check"][f"Mem0 {rn}-issued, against the reported cell (store self-check)"] = r
        print(f"   {'Mem0 ' + rn + '-issued, against the reported cell':58s} {show(r)}")
    else:
        print(f"   {'Mem0 ' + rn + '-issued: the reported cell is the cell of the same period':58s}")

# ---------------- The second Mem0 rerun under the newer release (with the store self-check; an accuracy check whose token cost is not
# comparable, because other providers served the backbone on that day). Two questions about the frontier above, which takes Mem0's rows
# from the first rerun: (1) is the second rerun's accuracy inside the range that leaves the members unchanged? (2) did the store fault of
# the first rerun change what went into the prompt, and so its cost? Compared on quantities that do not depend on the provider.
_W = os.path.join(HERE, "..", "analysis_rev", "e13g_mem0")
def _second(sub, f):                 # a judged working copy next to the analysis scripts, if there is one; else the rows in the results
    w = os.path.join(_W, sub, f); return w if os.path.exists(w) else f"{R1}/e13g/e13g-deepseek-v4-flash/{f}"
SECOND = {"harness": _second("harness", "mem0.jsonl"), "agent": _second("agent", "mem0-e1.jsonl")}
if all(_has(p) for p in SECOND.values()):
    print("\nThe second Mem0 rerun under the newer release (store self-check), beside the first")
    for rn in ("harness", "agent"):
        a2 = acc(SECOND[rn]); g = OUT["mem0_accuracy_range_with_same_members"][rn]
        g["second_rerun"] = round(a2, 4); g["second_rerun_inside"] = g["from"] <= a2 <= g["to"]
        print(f"   {rn}-issued: accuracy {a2:.1f}; inside the range that leaves the frontier's members unchanged ({g['from']:.1f} to {g['to']:.1f}): {'yes' if g['second_rerun_inside'] else 'NO'}")
    mean = lambda xs: sum(xs) / len(xs)
    tr = lambda r, f: (r.get("trace") or {}).get(f) or 0
    PR = {"harness": {}, "agent": {}}
    for name, p in (("reported cell (older release)", REPORTED["harness"]), ("first rerun (newer release)", NEWER["harness"]), ("second rerun (newer release, store self-check)", SECOND["harness"])):
        R = rows(p); ks = [k for k in KEYS if k in R]
        PR["harness"][name] = {"n": len(ks), "injected_items": round(mean([R[k].get("injected_items") or 0 for k in ks]), 4),
                               "injected_chars": round(mean([R[k].get("injected_chars") or 0 for k in ks]), 4), "prompt_chars": round(mean([R[k].get("prompt_chars") or 0 for k in ks]), 4)}
        q = PR["harness"][name]; print(f"   harness-issued, {name:46s} n={q['n']}: items injected {q['injected_items']:.2f}, characters injected {q['injected_chars']:.0f}, prompt characters {q['prompt_chars']:.0f}")
    for name, p in (("reported cell (older release)", REPORTED["agent"]), ("first rerun (newer release)", NEWER["agent"]), ("second rerun (newer release, store self-check)", SECOND["agent"])):
        R = rows(p); ks = [k for k in KEYS if k in R]
        miss, hit, out = (mean([tr(R[k], f) for k in ks]) for f in ("tokens_in_cache_miss", "tokens_in_cache_hit", "tokens_out"))
        PR["agent"][name] = {"n": len(ks), "turns": round(mean([tr(R[k], "n_turns") for k in ks]), 4), "searches": round(mean([tr(R[k], "retrieval_call_count") for k in ks]), 4),
                             "input_tokens": round(miss + hit, 4), "cached_share": round(hit / (miss + hit), 4), "output_tokens": round(out, 4),
                             "returned_chars": round(mean([sum((R[k].get("trace") or {}).get("injected_chars_per_call") or []) for k in ks]), 4)}
        q = PR["agent"][name]; print(f"   agent-issued,   {name:46s} n={q['n']}: turns {q['turns']:.2f}, searches {q['searches']:.2f}, input tokens {q['input_tokens']:.0f} (cached {100 * q['cached_share']:.0f}%), "
                                     f"output tokens {q['output_tokens']:.0f}, characters returned {q['returned_chars']:.0f}")
    # tokens per question of the two reruns (a6_release_check.json): the same quantities by what the providers served
    if "second_rerun_newer" in REL:
        for rn in ("harness", "agent"):
            a, b = REL["newer"][f"Mem0 {rn}-issued"], REL["second_rerun_newer"][f"Mem0 {rn}-issued"]
            PR[rn]["tokens_first_rerun"] = {"input": round(a["miss"] + a["hit"], 4), "cached_share": round(a["hit_share"] / 100, 4), "output": a["out"], "cost": a["teq"]}
            PR[rn]["tokens_second_rerun"] = {"input": round(b["miss"] + b["hit"], 4), "cached_share": round(b["hit_share"] / 100, 4), "output": b["out"], "cost": b["teq"]}
            PR[rn]["second_over_first"] = {"input": round((b["miss"] + b["hit"]) / (a["miss"] + a["hit"]), 4), "cost": round(b["teq"] / a["teq"], 4)}
            print(f"   {rn}-issued, tokens per question, first | second rerun: input {a['miss'] + a['hit']:.0f} | {b['miss'] + b['hit']:.0f} ({100 * ((b['miss'] + b['hit']) / (a['miss'] + a['hit']) - 1):+.1f}%), "
                  f"cached {a['hit_share']:.1f}% | {b['hit_share']:.1f}%, output {a['out']:.0f} | {b['out']:.0f}, cost in uncached-input equivalents {a['teq']:.0f} | {b['teq']:.0f} ({100 * (b['teq'] / a['teq'] - 1):+.1f}%)")
    OUT["mem0_reruns_prompt"] = PR

# ---------------- The same substitution without Mem0: the four systems that ran under the newer release and the two baselines, with the
# baselines' rows of the older release (each condition against the full-context query of its own release, as in the figure) and with
# their rows of the newer release; accuracy unweighted over benchmarks and question-weighted.
print("\nWithout Mem0: the four systems of the newer release and the two baselines, by the release of the baselines' rows")
OUT["without_mem0"] = {}
_O, _N = REL["older"], REL["newer"]
def _base(rel, R, nh, fc):                # the two baselines of one release: cost per question, its ratio to that release's full-context query, accuracy under both averagings
    return [dict(name="No history", cost=R["no history"]["teq"], ratio=R["no history"]["teq"] / R["full context"]["teq"], u=acc(nh), w=score(nh, "judge", "w")),
            dict(name="Full context", cost=R["full context"]["teq"], ratio=1.0, u=acc(fc), w=score(fc, "judge", "w"))]
SETS = {"baselines of the older release": _base("older", _O, base("oc", "nohistory"), base("oc", "fullcontext")),
        "baselines of the newer release": _base("newer", _N, NEWER["no history"], NEWER["full context"])}
OUT["without_mem0"]["baselines"] = {k: [{a: (round(b, 4) if isinstance(b, float) else b) for a, b in q.items()} for q in v] for k, v in SETS.items()}
for reg, rn in REG:
    res = {}
    sysrows = [dict(name=LABEL[s], cost=teq(CST[f"{s} {reg}"]), ratio=teq(CST[f"{s} {reg}"]) / _N["full context"]["teq"], u=acc(cell("oc", reg, s)), w=score(cell("oc", reg, s), "judge", "w"))
               for s in ("hindsight", "supermemory", "memos", "memgpt")]
    for agg, lab in (("u", "unweighted over benchmarks"), ("w", "question-weighted")):
        mem = {}
        for sname, B in SETS.items():
            P = [dict(name=q["name"], cost=q["ratio"], judge_u=q[agg]) for q in B + sysrows]; mem[sname] = members(frontier(P))      # the figure's axes: cost as a share of the same-release full-context query
        same = len({tuple(sorted(v)) for v in mem.values()}) == 1
        res[lab] = {"members": mem, "same": same}
        print(f"   {rn}-issued, {lab:27s} " + " | ".join(f"{k}: {' -> '.join(v)}" for k, v in mem.items()) + f" | same members: {'yes' if same else 'NO'}")
    res["systems"] = [{a: (round(b, 4) if isinstance(b, float) else b) for a, b in q.items()} for q in sorted(sysrows, key=lambda q: q["cost"])]
    OUT["without_mem0"][rn] = res
json.dump(OUT, open(f"{HERE}/a6_release_frontier.json", "w"), indent=1)
