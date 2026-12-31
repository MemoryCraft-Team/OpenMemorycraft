#!/usr/bin/env python3
"""Break-even table (tab:nstar / tab:full-nstar / tab:usd), single- and multi-turn,
overall and per benchmark, on the aligned 1,209 questions.

    N*      = C_ingest / [C_query(full context) - C_query(M)]          cost break-even (questions per history)
    N_acc   = where accuracy gain per unit cost of M passes full context's (the crossing in fig:amort)

Everything is computed from token counts by cache status, so the price vector is a parameter:
    --prices billed   $0.09 / $0.018 / $0.18 per M uncached-input / cached-input / output tokens (what the agent
                      model, DeepSeek V4 Flash on OpenRouter, was billed); ingest at the provider's billed cost
    --prices list     $0.27 / $0.07 / $1.10 (the model's list prices), applied to agent and
                      extraction tokens alike
Costs are printed in dollars and in uncached-input-token equivalents (dollars / p_miss), the unit of the
table. Each system is compared with full context on the same host and the same questions.

Inputs: a6_costs.json (a6_costs.py), a6_ingest.json (a6_ingest.py).
  python3 breakeven_rev.py [--prices billed|list]   ->  breakeven_rev.<prices>.json, tab_nstar_rev.<prices>.tex"""
import argparse, json, os
HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, "a6_costs.json"))); I = json.load(open(os.path.join(HERE, "a6_ingest.json")))
C = D["cells"]
PRICES = {"billed": (0.09, 0.018, 0.18), "list": (0.27, 0.07, 1.10)}
BENCH = ["locomo", "longmemeval", "membench", "memoryagentbench", "ama_bench"]
BNAME = {"locomo": "LoCoMo", "longmemeval": "LongMemEval", "membench": "MemBench", "memoryagentbench": "MemoryAgentBench", "ama_bench": "AMA-Bench"}
# questions per history: in the full benchmark, and in the aligned 1,209-question sample (LoCoMo and MAB are thinned)
N_FULL = {"locomo": 99.4, "longmemeval": 1.0, "membench": 1.0, "memoryagentbench": 83.8, "ama_bench": 12.0}
N_SAMPLE = D["questions_per_history_sample"]
SYS = ["Hindsight", "Supermemory", "MemOS", "MemGPT", "Mem0"]
HOST = {"Mem0": "hostA", "Supermemory": "hostBC", "MemOS": "hostBC", "MemGPT": "hostBC", "Hindsight": "hostBC"}
HOSTLAB = {"hostA": "A", "hostBC": "B"}
FCKEY = {"hostA": "fullctx (hostA, 5,661 run)", "hostBC": "fullctx (hostC, 1,209 run)"}
KEY = {"single": {s: f"{s.lower()} single" for s in SYS}, "multi": {s: f"{s.lower()} multi" for s in SYS}}
KEY["multi"]["Mem0"] = "mem0 multi (guarded)"
FLOORKEY = "nohistory (hostA)"; FULLACC = "fullctx (hostA, 5,661 run)"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--prices", default="billed", choices=list(PRICES)); a = ap.parse_args()
    pm, ph, po = PRICES[a.prices]

    def q_usd(cell, b=None):
        m, h, o = (cell["miss"], cell["hit"], cell["out"]) if b is None else cell["per_bench"][b]
        return (m * pm + h * ph + o * po) / 1e6

    def ing_usd(s, b=None):
        k = s.lower()
        if k not in I: return 0.0
        v = I[k][b or "all"]
        if a.prices == "billed": return v["usd"] / v["n"]
        return (v["tok_miss"] * pm + v["tok_hit"] * ph + v["tok_out"] * po) / 1e6 / v["n"]

    def acc(cell, b=None): return cell["acc"] if b is None else cell["acc_bench"][b]

    def row(s, regime, b=None):
        c = C[KEY[regime][s]]; fc = C[FCKEY[HOST[s]]]
        cq, cf, ci = q_usd(c, b), q_usd(fc, b), ing_usd(s, b)
        floor, full = acc(C[FLOORKEY], b), acc(C[FULLACC], b)
        d, fd, r, g = acc(c, b) - floor, full - floor, cq / cf, ci / cf
        nstar = None if cq >= cf else ci / (cf - cq)                      # None = never (a query costs more than full context)
        if fd <= 0 or d / r <= fd: nacc = None                            # never passes full context in accuracy per cost
        else: nacc = g / (d / fd - r) if g > 0 else 0.0
        if fd <= 0 and d > 0: nacc = 0.0 if g == 0 else None
        return {"acc": acc(c, b), "gain": round(d, 1), "c_query_usd": cq, "c_full_usd": cf, "c_ingest_usd": ci, "ratio": r, "saving_pct": 100 * (1 - r),
                "ingest_in_full_queries": g, "n_star": nstar, "n_acc": nacc, "host": HOSTLAB[HOST[s]],
                "c_query_tok": cq / pm * 1e6, "c_full_tok": cf / pm * 1e6, "c_ingest_tok": ci / pm * 1e6}

    OUT = {"prices_usd_per_M": {"miss": pm, "hit": ph, "out": po, "rho_hit": round(ph / pm, 3), "rho_out": round(po / pm, 3)}, "overall": {}, "per_benchmark": {}}
    fmtn = lambda v: "never" if v is None else ("0" if v == 0 else (f"{v:.1f}" if v < 10 else f"{v:,.0f}"))
    print(f"prices ({a.prices}): ${pm}/${ph}/${po} per M uncached-input/cached-input/output;  rho_hit {ph/pm:.2f}, rho_out {po/pm:.2f}")
    for regime in ("single", "multi"):
        print(f"\n== {regime}-turn, all five benchmarks (1,209 questions)")
        print(f"{'system':12}{'acc':>6}{'$ingest/hist':>13}{'$/question':>11}{'full ctx $':>11}{'C_q/C_full':>11}{'saving':>8}{'N* cost':>9}{'N acc/cost':>11}  host")
        OUT["overall"][regime] = {}
        for s in SYS:
            v = row(s, regime); OUT["overall"][regime][s] = v
            print(f"{s:12}{v['acc']:6.1f}{v['c_ingest_usd']:13.4f}{v['c_query_usd']:11.6f}{v['c_full_usd']:11.6f}{v['ratio']:11.2f}{v['saving_pct']:7.0f}%{fmtn(v['n_star']):>9}{fmtn(v['n_acc']):>11}  {v['host']}")
    for regime in ("single", "multi"):
        print(f"\n== {regime}-turn, per benchmark: N* (cost break-even) | query cost / full context | accuracy-per-cost crossing")
        print(f"{'benchmark':18}{'q/hist':>7}" + "".join(f"{s:>26}" for s in SYS))
        OUT["per_benchmark"][regime] = {}
        for b in BENCH:
            OUT["per_benchmark"][regime][b] = {"questions_per_history_full": N_FULL[b], "questions_per_history_sample": N_SAMPLE[b]}
            line = f"{BNAME[b]:18}{N_FULL[b]:7.0f}"
            for s in SYS:
                v = row(s, regime, b); OUT["per_benchmark"][regime][b][s] = v
                pays = "" if v["n_star"] is None else ("  pays" if v["n_star"] <= N_FULL[b] else "  no")
                line += f"{fmtn(v['n_star']) + ' | ' + format(v['ratio'], '.2f') + ' | ' + fmtn(v['n_acc']) + pays:>26}"
            print(line)
    json.dump(OUT, open(os.path.join(HERE, f"breakeven_rev.{a.prices}.json"), "w"), indent=1)

    # ---- LaTeX: main table (overall) and the per-benchmark table
    k = lambda x: f"{x:,.0f}".replace(",", "{,}")
    tn = lambda v: "never" if v is None else ("0" if v == 0 else (f"{v:.1f}" if v < 10 else k(v)))
    L = ["% generated by eval/cost_rev/breakeven_rev.py --prices " + a.prices,
         "\\begin{table}[h]", "\\centering\\small", "\\resizebox{\\linewidth}{!}{%", "\\begin{tabular}{lrrrrrrrrc}", "\\toprule",
         " & & & \\multicolumn{3}{c}{Single-turn} & \\multicolumn{3}{c}{Multi-turn} & \\\\", "\\cmidrule(lr){4-6}\\cmidrule(lr){7-9}",
         "System & $C_{\\text{ingest}}$ & full ctx. & $C_{\\text{query}}$ & saving & $N^{\\ast}$ & $C_{\\text{query}}$ & saving & $N^{\\ast}$ & host \\\\", "\\midrule"]
    for s in SYS:
        a1, a2 = OUT["overall"]["single"][s], OUT["overall"]["multi"][s]
        sv = lambda v: f"{v['saving_pct']:.0f}\\%" if v["saving_pct"] >= 0 else f"$-${-v['saving_pct']:.0f}\\%"
        L.append(f"{s:11} & {k(a1['c_ingest_tok'])} & {k(a1['c_full_tok'])} & {k(a1['c_query_tok'])} & {sv(a1)} & {tn(a1['n_star'])} & {k(a2['c_query_tok'])} & {sv(a2)} & {tn(a2['n_star'])} & {a1['host']} \\\\")
    L += ["\\bottomrule", "\\end{tabular}}",
          "\\caption{Write cost per history, query cost per question and break-even "
          "$N^{\\ast} = C_{\\text{ingest}} / [C_{\\text{query}}(\\text{full ctx}) - C_{\\text{query}}]$ under both regimes, on the aligned "
          "$1{,}209$ questions, in uncached-input-token equivalents "
          f"($\\rho_{{\\text{{hit}}}}{{=}}{ph/pm:.2f}$, $\\rho_{{\\text{{out}}}}{{=}}{po/pm:.2f}$). "
          "``never'': a query costs more than the full-context query under the same release. Hindsight's write cost is metered on 176 of 308 "
          "histories and estimated by size for the rest.}", "\\label{tab:nstar}", "\\end{table}", ""]
    L += ["% per-benchmark break-even (supplemental)", "\\begin{table}[h]", "\\centering\\small", "\\resizebox{\\linewidth}{!}{%",
          "\\begin{tabular}{llr" + "r" * len(SYS) + "}", "\\toprule", "Regime & Benchmark & $N$ & " + " & ".join(SYS) + " \\\\", "\\midrule"]
    for regime in ("single", "multi"):
        for i, b in enumerate(BENCH):
            cells = []
            for s in SYS:
                v = OUT["per_benchmark"][regime][b][s]; t = tn(v["n_star"])
                cells.append(f"\\textbf{{{t}}}" if v["n_star"] is not None and v["n_star"] <= N_FULL[b] else t)
            L.append(f"{(regime.capitalize() + '-turn') if i == 0 else '':11} & {BNAME[b]} & {N_FULL[b]:.0f} & " + " & ".join(cells) + " \\\\")
        if regime == "single": L.append("\\midrule")
    L += ["\\bottomrule", "\\end{tabular}}",
          "\\caption{Cost break-even $N^{\\ast}$ per benchmark against the benchmark's own questions per history $N$. Bold: the store pays "
          "for itself at that density ($N^{\\ast} \\le N$). Zero-ingest systems break even at once wherever a query is cheaper than full context.}",
          "\\label{tab:full-nstar}", "\\end{table}"]
    open(os.path.join(HERE, f"tab_nstar_rev.{a.prices}.tex"), "w").write("\n".join(L) + "\n")
    print(f"\n-> breakeven_rev.{a.prices}.json, tab_nstar_rev.{a.prices}.tex")


if __name__ == "__main__":
    main()
