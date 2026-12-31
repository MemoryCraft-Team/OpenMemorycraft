"""A6 side check: the accuracy-per-cost comparison under three ways of averaging over the five benchmarks.

The cost section averages query cost over the questions of the sample (what a workload pays per question) and takes
accuracy as the unweighted mean over benchmarks (the paper's headline). This script recomputes the ratio to full
context, the two break-even points and the cost-accuracy frontier
  A. as in the paper (accuracy unweighted, cost over questions),
  B. with both averaged over questions,
  C. with both averaged over benchmarks (write cost per history averaged over benchmarks as well),
at the billed prices, main configuration. Reads a6_costs.json and a6_ingest.json (run a6_costs.py and a6_ingest.py
first) and ../analysis_rev/a1b_stats.json for the number of questions per benchmark.

    python3 a6_aggregation_check.py > a6_aggregation_check.out"""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
C = json.load(open(os.path.join(HERE, "a6_costs.json")))["cells"]; I = json.load(open(os.path.join(HERE, "a6_ingest.json")))
A = json.load(open(os.path.join(HERE, "..", "analysis_rev", "a1b_stats.json"))); NB = A["meta"]["per_benchmark_n"]; BEN = list(NB)
pm, ph, po = 0.09, 0.018, 0.18
SYS = ["Hindsight", "Supermemory", "MemOS", "MemGPT", "Mem0"]; HOST = {"Mem0": "hostA"}
FC = {"hostA": "fullctx (hostA, 5,661 run)", "hostBC": "fullctx (hostC, 1,209 run)"}; FLOOR, FULLACC = "nohistory (hostA)", "fullctx (hostA, 5,661 run)"
def tok(cell, b): m, h, o = cell["per_bench"][b]; return m + h * ph / pm + o * po / pm
def cost(cell, agg):
    if agg == "w": return sum(NB[b] * tok(cell, b) for b in BEN) / sum(NB.values())
    return sum(tok(cell, b) for b in BEN) / len(BEN)
def acc(cell, agg):
    if agg == "w": return sum(NB[b] * cell["acc_bench"][b] for b in BEN) / sum(NB.values())
    return sum(cell["acc_bench"][b] for b in BEN) / len(BEN)
def ingest(s, agg):
    k = s.lower()
    if k not in I: return 0.0
    if agg == "h": v = I[k]["all"]; return v["usd"] / v["n"] / pm * 1e6          # per history, as in the paper (mean over the 308 histories)
    per = [I[k][b]["usd"] / I[k][b]["n"] / pm * 1e6 for b in BEN if b in I[k] and I[k][b]["n"]]
    return sum(per) / len(per)
def table(acc_agg, cost_agg, ing_agg, title):
    print(f"\n=== {title}: accuracy {'unweighted' if acc_agg == 'u' else 'question-weighted'}, query cost {'unweighted over benchmarks' if cost_agg == 'u' else 'mean over questions'}")
    fl, fu = acc(C[FLOOR], acc_agg), acc(C[FULLACC], acc_agg)
    for regime in ("single", "multi"):
        pts = [("no history", cost(C[FLOOR], cost_agg) / cost(C[FC["hostA"]], cost_agg), fl), ("full context", 1.0, fu)]; rows = []
        for s in SYS:
            c = C[f"{s.lower()} {regime}" if f"{s.lower()} {regime}" in C else f"{s.lower()} {regime} (guarded)"]; fc = C[FC[HOST.get(s, "hostBC")]]
            cq, cf, ci = cost(c, cost_agg), cost(fc, cost_agg), ingest(s, ing_agg); a = acc(c, acc_agg); r, g, d, fd = cq / cf, ci / cf, a - fl, fu - fl
            nstar = None if cq >= cf else ci / (cf - cq)
            nacc = None if (fd <= 0 or d / r <= fd) else (g / (d / fd - r) if g > 0 else 0.0)
            rows.append((s, a, r, nstar, nacc)); pts.append((s, r, a))
        front = {n for n, x, y in pts if not any((x2 <= x and y2 >= y and (x2 < x or y2 > y)) for n2, x2, y2 in pts if n2 != n)}
        fm = lambda v: "never" if v is None else f"{v:.0f}"
        print(f"  {regime:6s} | ratio to full context: " + ", ".join(f"{s} {r:.2f}" for s, a, r, _, _ in rows))
        print(f"         | accuracy: " + ", ".join(f"{s} {a:.1f}" for s, a, r, _, _ in rows) + f" | full {fu:.1f}, floor {fl:.1f}")
        print(f"         | N* (write cost repaid): " + ", ".join(f"{s} {fm(n)}" for s, a, r, n, _ in rows if s in ("Hindsight", "Mem0")) + " | N_acc (accuracy per cost passes full context): " + ", ".join(f"{s} {fm(n)}" for s, a, r, _, n in rows))
        print(f"         | on the frontier: {sorted(front)}  | dominated: {sorted({n for n, _, _ in pts} - front)}")
table("u", "w", "h", "A. as in the paper")
table("w", "w", "h", "B. both averaged over questions")
table("u", "u", "u", "C. both averaged over benchmarks")
