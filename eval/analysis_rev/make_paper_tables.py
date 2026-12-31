"""LaTeX tables for the paper, from a1b_stats.json (run a1b_stats.py first).
  python3 make_paper_tables.py [--mark-below-spread]        -> paper_tables/*.tex
Cells are 'judge (F1)'; Overall is the unweighted mean over the five benchmarks; intervals are on the judge.
--mark-below-spread: a regime effect by the judge whose interval excludes zero but whose size is under the run-to-run
spread of a difference between two runs (a9_noise.json, 2.3 points) gets an asterisk; it stays bold and shaded,
because the interval rule and the spread are two separate criteria."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); D = json.load(open(f"{HERE}/a1b_stats.json")); C = D["cells"]
OUT = f"{HERE}/paper_tables"; os.makedirs(OUT, exist_ok=True)
BEN = ["ama_bench", "locomo", "longmemeval", "membench", "memoryagentbench"]
SYS = ["mem0", "supermemory", "memos", "hindsight", "memgpt"]
NAME = {"mem0": "Mem0", "supermemory": "Supermemory", "memos": "MemOS", "hindsight": "Hindsight", "memgpt": "MemGPT-engine", "fullctx": "Full-context", "nohist": "No-history (floor)"}
def pm(v, d=1): return (r"$-$" if round(v, d) < 0 else "+") + f"{abs(v):.{d}f}"
def pe(v, d=1):                  # an interval end: one decimal, but a value that is not zero never prints as 0.0 (then two decimals, or as many as it takes)
    while d < 4 and round(v, d) == 0 and v != 0: d += 1
    return pm(v, d)
MARK = "--mark-below-spread" in sys.argv
THR = json.load(open(f"{HERE}/a9_noise.json"))["threshold_diff_unweighted"] if MARK else None
def star(t):                     # the mark of --mark-below-spread
    return r"$^{\ast}$" if MARK and not (t[1] <= 0 <= t[2]) and abs(t[0]) < THR else ""
hu = lambda x: str(int(round(x, 6) + 0.5))     # a percentage as an integer; an exact half goes up, as in a1_stats.py
def ci(t, mark=True):
    s = f"{pm(t[0])} [{pe(t[1])}, {pe(t[2])}]"; tie = t[1] <= 0 <= t[2]
    return s + (r"$^{\sim}$" if tie and mark else "")
def jf(c, key, dec=0):
    return f"{c['judge_' + key]:.{dec}f}\\,{{\\scriptsize({c['f1_' + key]:.{dec}f})}}"
from regime_names import regime_names          # harness-issued / agent-issued in everything printed
def write(name, s):
    s = regime_names(s); open(f"{OUT}/{name}.tex", "w").write(s); print(f"-- {name}.tex ({len(s)} chars)")

# ---------------- tab:main: single-turn grid, DeepSeek on OpenClaw
def tab_main():
    ids = ["fullctx"] + sorted(SYS, key=lambda s: -C[f"oc|single|{s}"]["judge_u"]) + ["nohist"]
    best = {k: max(C[f"oc|single|{i}"]["judge_" + k] for i in ids) for k in BEN + ["u"]}
    def cellv(i, k, dec):
        c = C[f"oc|single|{i}"]; s = f"{c['judge_' + k]:.{dec}f}"
        if c["judge_" + k] == best[k]: s = f"\\textbf{{{s}}}"
        return s + f"\\,{{\\scriptsize({c['f1_' + k]:.{dec}f})}}"
    L = [r"\begin{table}[h]", r"\revhere", r"\centering", r"\small", r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{lcccccc}", r"\toprule",
         r"Condition & AMA & LoCoMo & LongMem & Memb. & MAB & Overall \\", r"\midrule"]
    for i in ids:
        if i == "nohist" or i == ids[1]: L.append(r"\midrule")
        L.append(f"{NAME[i]} & " + " & ".join(cellv(i, b, 0) for b in BEN) + f" & {cellv(i, 'u', 1)} \\\\")
    n = D["meta"]["per_benchmark_n"]
    L += [r"\bottomrule", r"\end{tabular}", "}",
          r"\caption{LLM-judge accuracy and, in parentheses, token F1 (both \%) under single-turn access on the aligned sample ($n{=}1{,}209$; "
          + ", ".join(f"{lab} {n[b]}" for lab, b in zip(["AMA", "LoCoMo", "LongMem", "Memb.", "MAB"], BEN)) + r"). DeepSeek on OpenClaw. Overall is the unweighted mean over benchmarks; bold = best judge accuracy per column.}",
          r"\label{tab:main}", r"\end{table}"]
    write("tab_main", "\n".join(L) + "\n")
tab_main()

def b(s, cond): return f"\\textbf{{{s}}}" if cond else s
def cib(t):                      # difference with interval; bold when the interval excludes zero
    return b(f"{pm(t[0])} [{pe(t[1])}, {pe(t[2])}]", not (t[1] <= 0 <= t[2]))
ORDER = sorted(SYS, key=lambda s: -C[f"oc|single|{s}"]["judge_u"])
LAB = ["AMA", "LoCoMo", "LongMem", "Memb.", "MAB"]

# ---------------- tab:regime: both regimes, DeepSeek on OpenClaw (two-column table)
def tab_regime(col="oc", name="tab_regime", label="tab:regime", fw="DeepSeek on OpenClaw"):
    best = {}
    for k in BEN:
        for r in ("single", "multi"): best[(k, r)] = max(C[f"{col}|{r}|{s}"]["judge_" + k] for s in SYS)
    for m in ("judge", "f1"):
        for r in ("single", "multi"): best[(m, r)] = max(C[f"{col}|{r}|{s}"][m + "_u"] for s in SYS)
    fc, nh = C[f"{col}|single|fullctx"], C[f"{col}|single|nohist"]
    L = [r"\begin{table*}[t]", r"\revhere", r"\centering", r"\small", r"\setlength{\tabcolsep}{3.4pt}",
         r"\begin{tabular}{l cc cc cc cc cc ccc ccc}", r"\toprule",
         " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{l}}}" for l in LAB) + r" & \multicolumn{3}{c}{Overall, judge} & \multicolumn{3}{c}{Overall, F1} \\",
         "".join(f"\\cmidrule(lr){{{a}-{a+1}}}" for a in (2, 4, 6, 8, 10)) + r"\cmidrule(lr){12-14}\cmidrule(lr){15-17}",
         "Condition & " + " & ".join("sgl & mlt" for _ in LAB) + r" & sgl & mlt & $\Delta$ [95\% CI] & sgl & mlt & $\Delta$ [95\% CI] \\", r"\midrule",
         "Full-context & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{fc['judge_' + k]:.1f}}}" for k in BEN) + f" & \\multicolumn{{3}}{{c}}{{{fc['judge_u']:.1f}}} & \\multicolumn{{3}}{{c}}{{{fc['f1_u']:.1f}}} \\\\", r"\midrule"]
    for s in ORDER:
        a, m = C[f"{col}|single|{s}"], C[f"{col}|multi|{s}"]; R = D["regime"][f"{col}|{s}"]
        cells = []
        for k in BEN:
            cells += [b(f"{a['judge_' + k]:.1f}", a["judge_" + k] == best[(k, "single")]), b(f"{m['judge_' + k]:.1f}", m["judge_" + k] == best[(k, "multi")])]
        for mt in ("judge", "f1"):
            cells += [b(f"{a[mt + '_u']:.1f}", a[mt + "_u"] == best[(mt, "single")]), b(f"{m[mt + '_u']:.1f}", m[mt + "_u"] == best[(mt, "multi")]), cib(R[mt + "_u"]) + (star(R[mt + "_u"]) if mt == "judge" else "")]
        L.append(f"{NAME[s]} & " + " & ".join(cells) + r" \\")
    L += [r"\midrule", "No-history (floor) & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{nh['judge_' + k]:.1f}}}" for k in BEN) + f" & \\multicolumn{{3}}{{c}}{{{nh['judge_u']:.1f}}} & \\multicolumn{{3}}{{c}}{{{nh['f1_u']:.1f}}} \\\\",
          r"\bottomrule", r"\end{tabular}",
          r"\caption{Judge accuracy (\%) under single-turn (sgl, harness-issued) and multi-turn (mlt, agent-issued) retrieval on the same $1{,}209$ questions, " + fw
          + r". Overall is the unweighted mean over benchmarks, for the judge and for token F1; $\Delta$ is multi minus single with a 95\% paired bootstrap interval over histories, in bold when the interval excludes zero. Bold elsewhere: best system per column. The baselines perform no retrieval and are shared by both regimes. Per-benchmark F1 and the question-weighted overall are in~\appref{app:full-results} of supplemental material.}",
          f"\\label{{{label}}}", r"\end{table*}"]
    write(name, "\n".join(L) + "\n")
tab_regime()

# ---------------- tab:backbones: regime effect in the five columns
COLN = [("oc", "DeepSeek, OpenClaw"), ("hermes", "DeepSeek, Hermes"), ("luna", "gpt-5.6-luna"), ("qwen", "Qwen3.8-27B"), ("gemma", "Gemma-4-26B")]
GAIN = ["E3EEF8", "C9DDF1", "A9C8E8"]; LOSS = ["FBE9DF", "F5D0BB", "EDB393"]   # light to dark; ties stay unshaded
def shade(t):
    r"""\cellcolor for an effect whose interval excludes zero: blue = gain, orange = loss, darker = larger (under 5, 5-10, over 10 points)."""
    if t[1] <= 0 <= t[2]: return ""
    k = 0 if abs(t[0]) < 5 else (1 if abs(t[0]) < 10 else 2)
    return f"\\cellcolor[HTML]{{{(GAIN if t[0] > 0 else LOSS)[k]}}}"
def tab_configs(name, label, blocks, caption):
    """One block of rows per configuration: the H and A scores of each system, then the regime effect by the judge and by token F1,
    each with its interval. The block heading carries the configuration's two baselines. Set in one column of the page."""
    cell = lambda t: shade(t) + cib(t)
    L = [r"\begin{table}[t]", r"\revhere", r"\centering", r"\small", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
         r" & H & A & A$-$H, judge & A$-$H, token F1 \\"]
    for c, head in blocks:
        full, floor = C[f"{c}|single|fullctx"]["judge_u"], C[f"{c}|single|nohist"]["judge_u"]
        L += [r"\midrule", f"\\multicolumn{{5}}{{@{{}}l@{{}}}}{{\\textbf{{{head}}}\\quad full context {full:.1f}, no history {floor:.1f}}} \\\\"]
        for s in ORDER:
            L.append(f"{NAME[s]} & {C[f'{c}|single|{s}']['judge_u']:.1f} & {C[f'{c}|multi|{s}']['judge_u']:.1f} & "
                     f"{cell(D['regime'][f'{c}|{s}']['judge_u'])}{star(D['regime'][f'{c}|{s}']['judge_u'])} & {cell(D['regime'][f'{c}|{s}']['f1_u'])} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", f"\\caption{{{caption}}}", f"\\label{{{label}}}", r"\end{table}"]
    write(name, "\n".join(L) + "\n")
# The grid is L-shaped: the main backbone under both frameworks, and the three other backbones under OpenClaw only.
# One table per axis (25 Dec; before that one five-column table, tab:backbones).
tab_configs("tab_backbones", "tab:backbones", [("luna", "gpt-5.6-luna"), ("qwen", "Qwen3.8-27B"), ("gemma", "Gemma-4-26B")],
            r"The three other backbones, all under OpenClaw: judge accuracy (\%) under harness-issued (H) and agent-issued (A) retrieval, and the regime effect "
            r"A$-$H (points, 95\% interval) by the judge and by token F1, unweighted over benchmarks. "
            r"Shaded and bold: the interval excludes zero (\colorbox[HTML]{C9DDF1}{blue} gain, \colorbox[HTML]{F5D0BB}{orange} loss, darker = larger). "
            r"Headings give each backbone's baselines.")
# 27 Dec: the second framework under two backbones (E17 added gpt-5.6-luna under Hermes); the OpenClaw cells of the same two
# backbones are the Overall columns of tab:regime and the first block of tab:backbones, so they are not repeated here.
tab_configs("tab_frameworks", "tab:frameworks", [("hermes", "DeepSeek V4 Flash"), ("hluna", "gpt-5.6-luna")],
            r"The second framework, Hermes, under two backbones; columns, intervals and shading as in \autoref{tab:backbones}. "
            r"The same cells under OpenClaw are the Overall columns of \autoref{tab:regime} and the first block of \autoref{tab:backbones}.")

# ---------------- tab:full-crossfw replacement in the main text: Hermes minus OpenClaw
def tab_crossfw():
    F = D["frameworks"]
    L = [r"\begin{table}[h]", r"\revhere", r"\centering", r"\small", r"\begin{tabular}{lcc}", r"\toprule", r" & Single-turn & Multi-turn \\", r"\midrule"]
    for s in ORDER: L.append(f"{NAME[s]} & {cib(F[f'u|single|{s}']['judge'])} & {cib(F[f'u|multi|{s}']['judge'])} \\\\")
    L += [r"\midrule", f"Full-context & \\multicolumn{{2}}{{c}}{{{cib(F['u|fullcontext'])}}} \\\\", f"No-history & \\multicolumn{{2}}{{c}}{{{cib(F['u|nohistory'])}}} \\\\", r"\bottomrule", r"\end{tabular}",
          r"\caption{Hermes minus OpenClaw, judge accuracy (points, unweighted over benchmarks), same backbone, questions and retrieval parameters. Bold: the 95\% interval excludes zero.}", r"\label{tab:crossfw}", r"\end{table}"]
    write("tab_crossfw", "\n".join(L) + "\n")
tab_crossfw()

# ---------------- tab:query-types (pooled types; a1_stats.out) and tab:attribution (retrieval summaries)
import re
def tab_query_types():
    """Systems as rows and the four pooled question types as column pairs, so the table is set at full size."""
    T = open(f"{HERE}/a1_stats.out").read(); CI = r"([+-]\d+\.\d) \[([+-]\d+\.\d), ([+-]\d+\.\d)\]"
    PN = {"single-hop": "Single-hop", "multi-hop": "Multi-hop", "temporal": "Time", "knowledge update": "Update"}
    N2P = {"Mem0": "mem0", "Supermemory": "supermemory", "MemOS": "memos", "Hindsight": "hindsight", "MemGPT": "memgpt"}
    types = []
    for l in T.split("\n"):
        m = re.match(r"\s+POOLED (.*?) \((.*?)\) n=(\d+): (.*) \| full (\d+)", l)
        if not m: continue
        v = {N2P[n]: (int(a), int(bb), float(d), float(lo), float(hi)) for n, a, bb, d, lo, hi in re.findall(r"(\w+) (\d+)->(\d+) " + CI, m.group(4))}
        types.append((PN[m.group(1)], int(m.group(3)), int(m.group(5)), v))
    assert len(types) == 4
    L = [r"\begin{table}[h]", r"\revhere", r"\centering", r"\small", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}l*{8}{>{\raggedleft\arraybackslash}p{0.066\linewidth}}@{}}", r"\toprule",
         " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{n}}}" for n, k, _, _ in types) + r" \\",
         "".join(f"\\cmidrule(lr){{{c}-{c + 1}}}" for c in (2, 4, 6, 8)), "System & " + " & ".join("sgl & mlt" for _ in types) + r" \\", r"\midrule",
         "Full-context & " + " & ".join(f"\\multicolumn{{2}}{{r}}{{{f}}}" for _, _, f, _ in types) + r" \\", r"\midrule"]
    for s in ORDER:
        L.append(f"{NAME[s]} & " + " & ".join(f"{v[s][0]} & " + b(str(v[s][1]), not (v[s][3] <= 0 <= v[s][4])) for _, _, _, v in types) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}",
          r"\caption{Judge accuracy (\%) by question type under single-turn (sgl) and multi-turn (mlt) access, on " + ", ".join(str(k) for _, k, _, _ in types[:-1]) + f" and {types[-1][1]}" + r" questions. Bold: the 95\% interval of the regime effect excludes zero. Types pooled over the benchmarks that label them: single- and multi-hop from LoCoMo, LongMem and Memb.; time from LoCoMo and LongMem; knowledge update from LongMem and Memb. DeepSeek on OpenClaw.}",
          r"\label{tab:query-types}", r"\end{table}"]
    write("tab_query_types", "\n".join(L) + "\n")
tab_query_types()
def tab_attribution():
    S1 = json.load(open(f"{HERE}/retrieval_summary_single.json")); S2 = json.load(open(f"{HERE}/retrieval_summary_multi.json"))
    K = {"mem0": "mem0", "supermemory": "sm", "memos": "memos", "hindsight": "hs", "memgpt": "memgpt"}
    L = [r"\begin{table}[h]", r"\revhere", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{@{}l*{6}{>{\raggedleft\arraybackslash}p{0.082\linewidth}}@{}}", r"\toprule",
         r" & \multicolumn{2}{c}{\shortstack{Evidence\\found}} & \multicolumn{2}{c}{\shortstack{Not found,\\of errors}} & \multicolumn{2}{c}{\shortstack{Right\\if found}} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}", r"System & sgl & mlt & sgl & mlt & sgl & mlt \\", r"\midrule"]
    for s in ORDER:
        a, m = S1["sys"][K[s]][0], S2["sys"][K[s]][0]
        L.append(f"{NAME[s]}{'$^{*}$' if s in ('mem0', 'hindsight') else ''} & {hu(a['retrieved'])} & {hu(m['retrieved'])} & {hu(a['miss_share'])} & {hu(m['miss_share'])} & {hu(a['right_if_retrieved'])} & {hu(m['right_if_retrieved'])} \\\\")
    L += [r"\bottomrule", r"\end{tabular}",
          r"\caption{Failure attribution on the $" + str(S1["n_answerable"]) + r"$ answerable questions with gold evidence (LoCoMo, LongMem, Memb.), DeepSeek on OpenClaw, in \%, under single-turn (sgl) and multi-turn (mlt) access. \emph{Evidence found}: a gold evidence turn is among what the search returned. \emph{Not found, of errors}: the share of wrong answers for which it was not. \emph{Right if found}: accuracy on the questions whose evidence was returned. $^{*}$These systems store rewritten facts, so evidence counts as found when the returned facts contain at least half of the gold answer's content words.}",
          r"\label{tab:attribution}", r"\end{table}"]
    write("tab_attribution", "\n".join(L) + "\n")
tab_attribution()
if __name__ == "__main__":
    for i in ["fullctx", "nohist"] + SYS:
        c = C[f"oc|single|{i}"]; print(f"{i:12s} " + "  ".join(f"{b[:6]} {c['judge_'+b]:.1f} ({c['f1_'+b]:.1f})" for b in BEN) + f"  | u {c['judge_u']:.1f} ({c['f1_u']:.1f})  w {c['judge_w']:.1f} ({c['f1_w']:.1f})  n_ok {c['n_ok']}")
