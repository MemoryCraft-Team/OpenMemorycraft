"""LaTeX tables of the cost section, from a6_costs.json, a6_trace.json and breakeven_rev.<prices>.json.
  python3 make_cost_tables.py  -> paper_tables/tab_trace.tex, tab_backbone_cost.tex
(tab_backbone_cost also needs a6_backbone_costs.json and a6_release_check.json)"""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = f"{HERE}/paper_tables"; os.makedirs(OUT, exist_ok=True)
C = json.load(open(f"{HERE}/a6_costs.json"))["cells"]; T = json.load(open(f"{HERE}/a6_trace.json"))
B = json.load(open(f"{HERE}/breakeven_rev.billed.json"))["overall"]
P = (0.09, 0.018, 0.18); rho = (1.0, P[1] / P[0], P[2] / P[0])
teff = lambda c: c["miss"] + rho[1] * c["hit"] + rho[2] * c["out"]
n = lambda v: f"{v:,.0f}".replace(",", "{,}")
ORDER = sorted(["mem0", "supermemory", "memos", "hindsight", "memgpt"], key=lambda s: -B["single"][{"mem0": "Mem0", "supermemory": "Supermemory", "memos": "MemOS", "hindsight": "Hindsight", "memgpt": "MemGPT"}[s]]["acc"])
NAME = {"mem0": "Mem0", "supermemory": "Supermemory", "memos": "MemOS", "hindsight": "Hindsight", "memgpt": "MemGPT-engine"}
import sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analysis_rev"))
from regime_names import regime_names          # harness-issued / agent-issued in everything printed
def write(name, s): s = regime_names(s); open(f"{OUT}/{name}.tex", "w").write(s); print("--", name, len(s))
L = [r"\begin{table}[h]", r"\revhere", r"\centering", r"\small", r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{l rrr r rrrr r}", r"\toprule",
     r" & \multicolumn{3}{c}{Single-turn} & & \multicolumn{4}{c}{Multi-turn} & \\", r"\cmidrule(lr){2-4}\cmidrule(lr){6-9}",
     r"Condition & miss & hit & out & & turns & miss & hit & out & tool ok \\", r"\midrule"]
for lab, k in (("Full-context, host A", "fullctx (hostA, 5,661 run)"), ("Full-context, host B", "fullctx (hostC, 1,209 run)"), ("No-history", "nohistory (hostA)")):
    c = C[k]; L.append(f"{lab} & {n(c['miss'])} & {n(c['hit'])} & {n(c['out'])} & & \\multicolumn{{5}}{{c}}{{}} \\\\")
L.append(r"\midrule")
for s in ORDER:
    a, m = C[f"{s} single"], T[f"oc|{s}"]
    L.append(f"{NAME[s]} & {n(a['miss'])} & {n(a['hit'])} & {n(a['out'])} & & {m['turns']:.1f} & {n(m['miss'])} & {n(m['hit'])} & {n(m['out'])} & {m['tool_success']:.1f}\\% \\\\")
L += [r"\bottomrule", r"\end{tabular}", "}",
      r"\caption{Tokens per question by cache status (means over the $1{,}209$ questions; DeepSeek on OpenClaw). \emph{miss} = input read afresh; \emph{hit} = input served from the provider's cache, i.e.\ resident context re-read; \emph{tool ok} = share of tool calls that succeeded. Mem0 and the host-A baselines run on one host, the other four systems on host B (\autoref{sec:token-efficiency}).}",
      r"\label{tab:trace}", r"\end{table}"]
write("tab_trace", "\n".join(L) + "\n")
# query cost of every system as a multiple of the same backbone's full-context query, four backbones (a6_backbone_costs.json)
BC = json.load(open(f"{HERE}/a6_backbone_costs.json"))["ratio_to_full_context"]; RC = json.load(open(f"{HERE}/a6_release_check.json"))["share_of_same_release_full_context"]
COLS = [("deepseek", "DeepSeek"), ("luna", "gpt-5.6-luna"), ("qwen", "Qwen3.8-27B"), ("gemma", "Gemma-4-26B")]
def ratio(b, s, reg):
    if s == "mem0" and b == "deepseek":            # against full context of its own (older) release, as everywhere in the paper
        return f"{RC['Mem0 harness-issued' if reg == 'H' else 'Mem0 agent-issued'][0]:.2f}"
    v = f"{BC[b][NAME[s] + ' ' + reg]['paper_vector']:.2f}"
    return f"({v})" if s == "mem0" else v          # other backbones: Mem0 ran under the older release, its reference under the newer
L = [r"\begin{table}[h]", r"\revhere", r"\centering", r"\small", r"\setlength{\tabcolsep}{3.5pt}", r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{l" + " rr" * 4 + "}", r"\toprule",
     " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{nm}}}" for _, nm in COLS) + r" \\", "".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(4)),
     "System & " + " & ".join("H & A" for _ in COLS) + r" \\", r"\midrule"]
for s in ORDER:
    L.append(f"{NAME[s]} & " + " & ".join(f"{ratio(b, s, 'H')} & {ratio(b, s, 'A')}" for b, _ in COLS) + r" \\")
L += [r"\bottomrule", r"\end{tabular}", "}",
      r"\caption{Query cost as a multiple of the same backbone's full-context query under harness-issued (H) and agent-issued (A) retrieval, at one price vector (a cached input token counts $0.2$, an output token $2.0$). In parentheses: Mem0 ran under the older framework release and its reference under the newer, which under DeepSeek lowers the ratio $1.7$-fold.}",
      r"\label{tab:backbone-cost}", r"\end{table}"]
write("tab_backbone_cost", "\n".join(L) + "\n")
if __name__ == "__main__":
    for s in ORDER:
        a, m = C[f"{s} single"], T[f"oc|{s}"]; print(s, "T_eff single", round(teff(a)), "multi", round(teff(m)), "| cached share of multi input", m["hit_share"])
