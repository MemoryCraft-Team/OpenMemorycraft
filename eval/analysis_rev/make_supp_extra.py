"""Supplement tables for material that the paper shows as a figure, a shortened table or a sentence:
  tabS_query_types.tex, tabS_attribution.tex  the numbers behind the paper's figure on question types and failure attribution
                                              (from paper_tables/, which make_paper_tables.py writes)
  tabS_fixes.tex                              every isolated fix, with and without it (a5_before_after.out, a10_side_checks.json)
  tabS_release.tex                            query cost of the cells run under both framework releases (cost_rev/a6_release_check.json)
  tabS_backbone_cost.tex                      query cost against full context under the three other backbones (cost_rev/a6_backbone_costs.json)
  python3 make_supp_extra.py [--copy <paper clone>]"""
import json, os, re, sys, shutil
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = f"{HERE}/supp_tables"
def paper(name, label, short):
    t = open(f"{HERE}/paper_tables/{name}.tex", encoding="utf-8").read()
    t = t.replace("\\revhere\n", "").replace("\\begin{table}[h]", "\\begin{table}[H]")
    t = re.sub(r"\\label\{tab:[^}]*\}", "\\\\label{" + label + "}", t)
    assert label in t and "\\revhere" not in t
    open(f"{OUT}/{short}.tex", "w", encoding="utf-8").write(t); print("wrote", short)
paper("tab_query_types", "tab:s-query-types", "tabS_query_types")
paper("tab_attribution", "tab:s-attribution", "tabS_attribution")
# every isolated fix, read from a5_before_after.out (first runs against the runs after all fixes) and a10_side_checks.json (the other pairs)
A5 = open(f"{HERE}/a5_before_after.out", encoding="utf-8").read(); A10 = json.load(open(f"{HERE}/a10_side_checks.json"))
def a5(block, line):
    seg = A5[A5.index(block):]; seg = seg[:(re.search(r"\n\S", seg[len(block):]).start() + len(block)) if re.search(r"\n\S", seg[len(block):]) else len(seg)]
    m = re.search(r"^\s+" + re.escape(line) + r"\s+([\d.]+) ->\s+([\d.]+)\s+([+-][\d.]+) \[([+-][\d.]+), ([+-][\d.]+)\]", seg, flags=re.M); assert m, (block, line)
    return [float(x) for x in m.groups()]
def a10(key): r = A10[key]; return [r["a"], r["b"], r["d"], r["lo"], r["hi"]]
sg = lambda v: "$" + ("-" if round(v, 1) < 0 else "+") + f"{abs(v):.1f}$"
def fixrow(what, cell, v): return f"{what} & {cell} & {v[0]:.1f} & {v[1]:.1f} & {sg(v[2])} [{sg(v[3])}, {sg(v[4])}] \\\\"
NODEF = [a5(blk, "all")[2] for blk in ("full context", "Supermemory single", "Supermemory multi", "MemOS single", "MemOS multi", "Hindsight single", "MemGPT single")]
# the Hermes cells of this pair ran at the framework's default reasoning effort; say so when the reported Hermes cells are those at high (a1b_stats.py)
_HIGH = json.load(open(f"{HERE}/a1b_stats.json"))["meta"].get("hermes_main_backbone", {}).get("reported") == "high"
FIXROWS = [
    fixrow("Agent also had shell and web tools", "No history, MemoryAgentBench", a5("no history", "memoryagentbench")),
    fixrow("Hidden memory injection", "Mem0, agent-issued, LoCoMo", a10("fix|hidden-injection|locomo")),
    fixrow("Results ranked in reverse", "Mem0, harness-issued, LoCoMo", a5("Mem0 single", "locomo")),
    fixrow("", "Mem0, agent-issued, LoCoMo", a10("fix|reversed-ranking|agent|locomo")),
    fixrow("Server lost stored memories", "Mem0, matched tool, LoCoMo", a10("fix|lost-memories|matched|locomo")),
    fixrow("", "Mem0, agent-issued, Hermes" + (" (default effort)" if _HIGH else "") + ", MemoryAgentBench", a10("fix|lost-memories|hermes-agent|mab")),
    fixrow("Long sessions not split at ingest", "Mem0, harness-issued, AMA-Bench and MemoryAgentBench (token F1)", a10("fix|unsplit|harness|ama+mab|f1")),
]
FIX = r"""\begin{table}[H]
\centering
\small
\setlength{\tabcolsep}{4pt}
\begin{adjustbox}{max width=\linewidth}
\begin{tabular}{@{}llrrr@{}}
\toprule
What was wrong & Cell & before & fixed & change [95\% interval] \\
\midrule
""" + "\n".join(FIXROWS) + r"""
\midrule
No defect (seven cells) & all benchmarks, question-weighted & \multicolumn{3}{r}{""" + f"{sg(min(NODEF))} to {sg(max(NODEF))}" + r"""} \\
\bottomrule
\end{tabular}
\end{adjustbox}
\caption{Every isolated fix: judge accuracy (\%; token F1 in the last row, whose run before the fix was not judged) on the same questions with the defect (before) and after the fix, with the paired 95\% bootstrap interval of the change over histories. The paper's table keeps one row for each of the four defects with the largest effect measured this way. Each row is the pair of runs that isolated one fix (the reversed ranking together with the ignored result limit, which were fixed in one step), so a value can differ from the final cell (Mem0, LoCoMo, agent-issued: $55.0$).}
\label{tab:s-fixes}
\end{table}
"""
open(f"{OUT}/tabS_fixes.tex", "w", encoding="utf-8").write(FIX); print("wrote tabS_fixes")
R = json.load(open(f"{HERE}/../cost_rev/a6_release_check.json"))
f = lambda v: f"{v:,.0f}".replace(",", "{,}")
rows = []
for k in ("full context", "no history", "Mem0 harness-issued", "Mem0 agent-issued"):
    a, b = R["older"][k], R["newer"][k]
    s = (a["teq"] / R["older"]["full context"]["teq"], b["teq"] / R["newer"]["full context"]["teq"])      # from the costs, not from the rounded shares
    rows.append(f"{k[0].upper() + k[1:]} & {f(a['teq'])} & {a['hit_share']:.0f}\\% & {f(b['teq'])} & {b['hit_share']:.0f}\\% & {R['ratio_newer_over_older'][k]:.2f} & {s[0]:.2f} & {s[1]:.2f} \\\\")
o4 = R["other_four_against_both_references"]
rows2 = [f"{n} & {v['harness_issued'][0]:.2f} & {v['harness_issued'][1]:.2f} & {v['agent_issued'][0]:.2f} & {v['agent_issued'][1]:.2f} \\\\" for n, v in o4.items()]
REL = r"""\begin{table}[H]
\centering
\small
\setlength{\tabcolsep}{5pt}
\begin{tabular}{@{}l rr rr r rr@{}}
\toprule
 & \multicolumn{2}{c}{Older release} & \multicolumn{2}{c}{Newer release} & & \multicolumn{2}{c}{Share of full context} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){7-8}
Cell & cost & cached & cost & cached & newer / older & older & newer \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}

\medskip
\begin{tabular}{@{}l rr rr@{}}
\toprule
 & \multicolumn{2}{c}{Harness-issued, against full context of} & \multicolumn{2}{c}{Agent-issued, against full context of} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
System (newer release only) & its own release & the older release & its own release & the older release \\
\midrule
""" + "\n".join(rows2) + r"""
\bottomrule
\end{tabular}
\caption{Query cost under the two releases of OpenClaw, per question on the same $1{,}209$ questions, in uncached-input-token equivalents (a cached input token counts $0.2$, an output token $2.0$). Top: the cells that were run under both releases; \emph{cached} is the share of input tokens served from the provider's cache, and the last two columns give the cost as a share of the full-context query of the same release. Bottom: the four systems that ran under the newer release only, as a multiple of the full-context query of their own release (the paper's comparison) and of the cheaper full-context query of the older release, with their own cost unchanged. The newer-release Mem0 costs come from its first rerun, which met the store fault (\autoref{sec:s-versions}); they are reported for diagnosis only. The second rerun's costs are left out because provider routing had changed by then.}
\label{tab:s-release}
\end{table}
"""
open(f"{OUT}/tabS_release.tex", "w", encoding="utf-8").write(REL); print("wrote tabS_release")
# ---- query cost against full context under the three other backbones
BC = json.load(open(f"{HERE}/../cost_rev/a6_backbone_costs.json")); CE, RA = BC["cells"], BC["ratio_to_full_context"]
num = lambda v: f"{v:,.0f}".replace(",", "{,}")
rows = []
for b, name in (("luna", "gpt-5.6-luna"), ("qwen", "Qwen3.8-27B"), ("gemma", "Gemma-4-26B")):
    cells = [("Full context", "full context"), ("No history", "no history")]
    for sname in ("Hindsight", "Supermemory", "MemOS", "Mem0", "MemGPT-engine"):
        cells += [(f"{sname}, H" + ("$^{\\dagger}$" if sname == "Mem0" else ""), f"{sname} H"), (f"{sname}, A" + ("$^{\\dagger}$" if sname == "Mem0" else ""), f"{sname} A")]
    for i, (lab, key) in enumerate(cells):
        c, r = CE[b][key], RA[b][key]
        billed = f"{r['billed_dollars']:.2f}" if r["billed_dollars"] is not None else "--"
        rows.append(f"{name if i == 0 else ''} & {lab} & {num(c['miss'])} & {num(c['hit'])} & {num(c['out'])} & {c['hit_share']:.0f}\\% & {c['turns']:.2f} & {r['paper_vector']:.2f} & {r['own_prices']:.2f} & {billed} \\\\")
    rows.append("\\midrule")
rows = rows[:-1]
short = {k: v["rows"] for k, v in BC["build"].items() if v["rows"] != 1209}
assert short == {"qwen__memgpt-e1": 1208, "gemma__baseline-fullcontext": 1200}, short
BBC = r"""\begin{table}[H]
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}ll rrr r r rrr@{}}
\toprule
 & & \multicolumn{3}{c}{Tokens per question} & & & \multicolumn{3}{c}{Multiple of full context} \\
\cmidrule(lr){3-5}\cmidrule(lr){8-10}
Backbone & Cell & uncached & cached & output & cached & calls & fixed & own & billed \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Query cost per question under the three other backbones on OpenClaw, on the $1{,}209$ questions (fewer rows had an answer in two cells: $1{,}208$ for MemGPT-engine agent-issued under Qwen3.8-27B, $1{,}200$ for full context under Gemma-4-26B). H = harness-issued, A = agent-issued; \emph{calls} = model calls per question (above one in a harness-issued or baseline cell where a reply held no answer and the question was sent again; no tool runs in those cells). Multiples of the same backbone's full-context query: \emph{fixed} at the main backbone's price ratios (a cached input token counts $0.2$, an output token $2.0$), \emph{own} at the backbone's own billed prices, \emph{billed} in billed dollars where every call of the cell carries a billed amount. $^{\dagger}$Mem0 ran under the older framework release, which records no billed amount, and is set against a reference under the newer one.}
\label{tab:s-backbone-cost}
\end{table}
"""
open(f"{OUT}/tabS_backbone_cost.tex", "w", encoding="utf-8").write(BBC); print("wrote tabS_backbone_cost")
if "--copy" in sys.argv:
    dst = os.path.join(os.path.expanduser(sys.argv[sys.argv.index("--copy") + 1]), "supplement", "tables")
    for n in ("tabS_query_types", "tabS_attribution", "tabS_fixes", "tabS_release", "tabS_backbone_cost"): shutil.copy(f"{OUT}/{n}.tex", dst)
    print("copied to", dst)
