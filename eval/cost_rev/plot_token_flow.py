"""Where the tokens go: tokens per question by cache status, both regimes (replaces the token table of the cost section).

  python3 plot_token_flow.py        -> fig_token_flow.pdf / .png   (inputs: a6_costs.json, a6_trace.json)

One column wide (3.35 in), 1.6 in tall. Stacked horizontal bars: uncached input, cached input, output; the two panels
have their own scales, and a tick on each agent-issued bar marks the same system's harness-issued total. The legend sits
in the empty upper part of the right panel, so the figure needs no legend band. DeepSeek on OpenClaw."""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
HERE = os.path.dirname(os.path.abspath(__file__))
C = json.load(open(f"{HERE}/a6_costs.json"))["cells"]; T = json.load(open(f"{HERE}/a6_trace.json"))
# separated by lightness as well as hue, so the split survives greyscale print and colour-vision deficiency
COL = {"miss": "#1F3B57", "hit": "#A9BFD6", "out": "#8B2635"}
LAB = {"miss": "uncached input", "hit": "cached input", "out": "output"}
SYS = [("hindsight", "Hindsight"), ("supermemory", "Supermemory"), ("memos", "MemOS"), ("mem0", "Mem0"), ("memgpt", "MemGPT-engine")]
# The two full-context bars are the same questions under the two releases of the first framework (2026.5.28 and 2026.7.1-2):
# the newer one writes a per-session field into its system prompt, so the provider never serves the history from cache.
BASE = [("fullctx (hostA, 5,661 run)", "Full context (older)"), ("fullctx (hostC, 1,209 run)", "Full context (newer)"), ("nohistory (hostA)", "No-history")]
INK, MUTED = "#222222", "#5F6770"
k = lambda v: f"{v / 1000:.0f}k" if v >= 9500 else f"{v / 1000:.1f}k"

GAP = 0.35                                     # space between the reference bars and the five systems, in rows
def ypos(i): return i if i < len(BASE) else i - 1 + GAP          # row index -> height (the empty separator row is squeezed to GAP)
def bars(ax, rows, xmax, label):
    for i, (name, c, extra) in enumerate(rows):
        if c is None: continue
        y = ypos(i)
        left = 0
        for part in ("miss", "hit", "out"):
            ax.barh(y, c[part], left=left, height=0.62, color=COL[part], edgecolor="white", linewidth=0.5, zorder=3); left += c[part]
        ax.text(left + xmax * 0.015, y, label(c, extra), va="center", ha="left", fontsize=6.3, color=INK, zorder=4)
    ax.set_xlim(0, xmax); ax.set_ylim(ypos(len(rows) - 1) + 0.52, -0.52)
    ax.xaxis.set_major_formatter(lambda v, _: "0" if v == 0 else f"{v / 1000:.0f}k")
    ax.tick_params(axis="x", labelsize=6.3, colors=MUTED, length=2, pad=1.5); ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="0.9", lw=0.5, zorder=1); ax.set_axisbelow(True)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("0.7")

def main():
    plt.rcParams.update({"font.size": 7, "pdf.fonttype": 42, "font.family": "DejaVu Sans"})
    single = [(n, C[key], None) for key, n in BASE] + [("", None, None)] + [(n, C[f"{s} single"], None) for s, n in SYS]
    multi = [("", None, None)] * (len(BASE) + 1) + [(n, C[f"{s} multi (guarded)" if s == "mem0" else f"{s} multi"], C[f"{s} single"]) for s, n in SYS]
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.35, 1.6), gridspec_kw={"width_ratios": [1.0, 1.42], "wspace": 0.07})
    fig.subplots_adjust(left=0.3, right=0.995, top=0.99, bottom=0.2)
    tot = lambda c: c["miss"] + c["hit"] + c["out"]
    bars(a, single, 27500, lambda c, _: k(tot(c)))
    bars(b, multi, 205000, lambda c, _: f"{k(tot(c))} · {c['turns']:.1f}")
    for i, (_, c, st) in enumerate(multi):                       # the single-turn total of the same system, on the multi-turn scale
        if c is not None: b.plot([tot(st), tot(st)], [ypos(i) - 0.42, ypos(i) + 0.42], color="black", lw=1.1, zorder=5, solid_capstyle="butt")
    rows_a = [(ypos(i), r[0]) for i, r in enumerate(single) if r[1] is not None]
    a.set_yticks([y for y, _ in rows_a]); a.set_yticklabels([n for _, n in rows_a], fontsize=6.5, color=INK); b.set_yticks([])
    a.set_xticks([0, 10000, 20000]); b.set_xticks([0, 50000, 100000, 150000])
    a.set_xlabel("(a) harness-issued", fontsize=7, color=INK, labelpad=2.5); b.set_xlabel("(b) agent-issued", fontsize=7, color=INK, labelpad=2.5)
    # the tick is named in full: "harness-issued total" = the same system's total in panel (a), drawn on the scale of (b)
    tick = Line2D([0], [0], color="black", lw=1.1, marker="|", markersize=5, markeredgewidth=1.1, linestyle="None", label="harness-issued total")
    h = [Patch(facecolor=COL[p], edgecolor="white", label=LAB[p]) for p in ("miss", "hit", "out")] + [tick]
    b.legend(handles=h, loc="upper left", ncol=1, frameon=False, fontsize=5.9, handlelength=0.9, handletextpad=0.5, labelspacing=0.28,
             bbox_to_anchor=(0.2, 1.0), borderaxespad=0.1)
    for ext in ("pdf", "png"): fig.savefig(f"{HERE}/fig_token_flow.{ext}", dpi=300)
    print("wrote fig_token_flow.pdf/.png |", {n: (k(tot(c)), f"{100 * c['hit'] / (c['miss'] + c['hit']):.0f}% cached") for n, c, _ in multi if c},
          "| lowest tool success", min(T[f"oc|{s}"]["tool_success"] for s, _ in SYS))

if __name__ == "__main__": main()
