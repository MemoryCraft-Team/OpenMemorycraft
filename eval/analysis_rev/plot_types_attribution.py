"""The paper's figure on question types and failure attribution. It draws what CHANGES when the agent issues
retrieval, and why (paired bars of the two scores carry little). The legend is at the top and the two group titles
are under the panels, so that they cannot collide.

  python3 a1_stats.py > a1_stats.out    # pooled question types with paired intervals (section I)
  python3 make_paper_tables.py          # paper_tables/tab_attribution.tex
  python3 plot_types_attribution.py     # -> fig_types_attribution.pdf / .png

(a) The regime effect (agent-issued minus harness-issued judge accuracy, points) per system and question type: a bar
    from zero with its 95% interval, coloured when the interval excludes zero (gain or loss) and grey when it does
    not (a tie). The two scores behind each bar are printed at the right; the heading gives the number of questions
    and the full-context score.
(b) Why answers fail. Left: the share of wrong answers for which the evidence was not returned, harness-issued to
    agent-issued. Right: evidence found against accuracy when it is found, one arrow per system: rightwards = the
    loop finds more evidence, upwards = the model uses what it finds better.
The first design (paired bars) is kept as plot_types_attribution_bars.py."""
import os, re
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
HERE = os.path.dirname(os.path.abspath(__file__))
SYS = [("Hindsight", "Hindsight"), ("Supermemory", "Supermemory"), ("MemOS", "MemOS"), ("Mem0", "Mem0"), ("MemGPT", "MemGPT-engine")]
NAVY, BRICK, GREY, INK, MUTED, RULE = "#1F3B57", "#8B2635", "#8A929B", "#222222", "#5F6770", "#E3E6EA"

# ---------------------------------------------------------------- data
out = open(os.path.join(HERE, "a1_stats.out"), encoding="utf-8").read()
TYPES = [("single-hop", "Single-hop"), ("multi-hop", "Multi-hop"), ("temporal", "Time"), ("knowledge update", "Update")]
Q = {}
for key, _ in TYPES:
    m = re.search(r"POOLED " + re.escape(key) + r" \(.*?\) n=(\d+): (.*?) \| full (\d+)", out); assert m, key
    rows = {n: (int(a), int(b), float(d), float(lo), float(hi)) for n, a, b, d, lo, hi in
            re.findall(r"(\w+) (\d+)->(\d+) ([+-]\d+\.\d) \[([+-]\d+\.\d), ([+-]\d+\.\d)\]", m.group(2))}
    Q[key] = dict(n=int(m.group(1)), full=int(m.group(3)), rows=rows)
tab = open(os.path.join(HERE, "paper_tables", "tab_attribution.tex"), encoding="utf-8").read()
AT = {}
for k, _ in SYS:
    m = re.search(r"^" + k + r"[^&\n]*&(.*?)\\\\", tab, flags=re.M); assert m, k
    AT[k] = [float(re.sub(r"[^\d.]", "", c)) for c in m.group(1).split("&")]      # found H, A; not found of errors H, A; right if found H, A

# ---------------------------------------------------------------- drawing
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6.4, "axes.linewidth": 0.5})
fig = plt.figure(figsize=(7.0, 2.0))
X0, PW, GAP, Y0, PH = 0.108, 0.118, 0.006, 0.262, 0.500           # effect panels: left edge, width, gap, bottom, height
TIE = "#C3C8CE"
XL, XR, XT = -31, 75, 74                                          # effect axis from XL; the two scores are printed right-aligned at XT
def base(ax, first):
    ax.set_ylim(len(SYS) - 0.45, -0.55); ax.tick_params(axis="y", length=0, pad=4)
    ax.set_yticks(range(len(SYS))); ax.set_yticklabels([n for _, n in SYS] if first else [""] * len(SYS), fontsize=6.3)
    ax.tick_params(axis="x", length=2, width=0.4, labelsize=5.5, colors=MUTED, pad=1.5)
    for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(MUTED); ax.set_axisbelow(True)
axes = []
for j, (key, title) in enumerate(TYPES):
    ax = fig.add_axes([X0 + j * (PW + GAP), Y0, PW, PH]); axes.append(ax); base(ax, j == 0)
    ax.set_xlim(XL, XR); ax.set_xticks([-20, 0, 20, 40]); ax.spines["bottom"].set_bounds(-25, 40)
    ax.set_xticklabels(["\u221220", "0", "20", "40"])
    for gx in (-20, 20, 40): ax.plot([gx, gx], [-0.5, len(SYS) - 0.5], color=RULE, lw=0.4, zorder=1)
    ax.plot([0, 0], [-0.5, len(SYS) - 0.5], color=MUTED, lw=0.6, zorder=2)
    ax.text(0.5, 1.115, title, transform=ax.transAxes, ha="center", va="bottom", fontsize=6.5, color=INK)
    ax.text(0.5, 1.02, f"$n$={Q[key]['n']}, full context {Q[key]['full']}", transform=ax.transAxes, ha="center", va="bottom", fontsize=5.2, color=MUTED)
    for y, (k, _) in enumerate(SYS):
        h, a, d, lo, hi = Q[key]["rows"][k]; sig = lo > 0 or hi < 0
        col = (NAVY if d > 0 else BRICK) if sig else TIE
        ax.barh(y, d, height=0.56, color=col, edgecolor="none", zorder=3)
        ax.plot([lo, hi], [y, y], color=INK if sig else MUTED, lw=0.7, zorder=4)                                   # 95% interval of the effect
        for e in (lo, hi): ax.plot([e, e], [y - 0.13, y + 0.13], color=INK if sig else MUTED, lw=0.7, zorder=4)
        if sig:                                                                                                    # the value, on the side of zero that the bar leaves free
            ax.text(-2.2 if d > 0 else 2.2, y, f"{d:+.1f}".replace("-", "\u2212"), va="center", ha="right" if d > 0 else "left", fontsize=5.5, color=col, fontweight="bold", zorder=5)
        ax.text(XT, y, f"{h}\u2192{a}", va="center", ha="right", fontsize=5.3, color=MUTED, zorder=5)
# (b) left: errors with the evidence not found
bx = X0 + 4 * (PW + GAP) + 0.028
MISS_W, RIGHT = 0.1355, 1.015        # the Supermemory label sits inside the right plot, so the left one takes the width the label used to need beyond that plot
ax = fig.add_axes([bx, Y0, MISS_W, PH]); base(ax, False); miss_ax = ax
ax.set_xlim(0, 100); ax.set_xticks([0, 50, 100]); ax.spines["bottom"].set_bounds(0, 100)
for gx in (0, 50, 100): ax.plot([gx, gx], [-0.5, len(SYS) - 0.5], color=RULE, lw=0.4, zorder=1)
ax.text(0.5, 1.02, "Errors with the\nevidence not found", transform=ax.transAxes, ha="center", va="bottom", fontsize=6.3, color=INK, linespacing=1.05)
for y, (k, _) in enumerate(SYS):
    h, a = AT[k][2], AT[k][3]
    ax.plot([h], [y], "o", ms=2.6, color=NAVY, zorder=4)
    ax.annotate("", xy=(a, y), xytext=(h, y), zorder=4, arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.1, mutation_scale=5.5, shrinkA=0, shrinkB=0))
    ax.text(min(h, a) - 4, y, f"{a:.0f}", va="center", ha="right", fontsize=5.4, color=INK); ax.text(max(h, a) + 4, y, f"{h:.0f}", va="center", ha="left", fontsize=5.4, color=MUTED)
# (b) right: evidence found against right if found
sx = bx + MISS_W + 0.072
ax = fig.add_axes([sx, Y0, RIGHT - sx, PH])
LAB = {"Hindsight": (65.0, 70.4, "center"), "Supermemory": (90.0, 55.3, "right"), "MemOS": (61.6, 64.3, "right"), "Mem0": (47.5, 70.4, "center"), "MemGPT": (68.5, 47.3, "center")}
for k, name in SYS:
    fh, fa, rh, ra = AT[k][0], AT[k][1], AT[k][4], AT[k][5]
    ax.plot([fh], [rh], "o", ms=2.8, color=NAVY, zorder=4)
    ax.annotate("", xy=(fa, ra), xytext=(fh, rh), zorder=4, arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.2, mutation_scale=6.5, shrinkA=0, shrinkB=0))
    x, y, ha = LAB[k]; ax.text(x, y, name, fontsize=5.6, color=INK, ha=ha, va="center")
ax.set_xlim(42, 92); ax.set_ylim(44.5, 73); ax.set_xticks([50, 60, 70, 80, 90]); ax.set_yticks([50, 60, 70])
ax.tick_params(axis="both", length=2, width=0.4, labelsize=5.5, colors=MUTED, pad=1.5)
for sp in ("top", "right"): ax.spines[sp].set_visible(False)
for sp in ("left", "bottom"): ax.spines[sp].set_color(MUTED)
ax.grid(True, color=RULE, lw=0.4); ax.set_axisbelow(True)
ax.set_xlabel("evidence found (%)  \u2192", fontsize=5.8, color=INK, labelpad=2)
ax.set_ylabel("right if found (%)  \u2192", fontsize=5.8, color=INK, labelpad=2)
ax.text(0.5, 1.02, "More evidence found,\nnot better used", transform=ax.transAxes, ha="center", va="bottom", fontsize=6.3, color=INK, linespacing=1.05)
# legend on top, group titles under the panels (as in the cost figure), rule between the two groups
ga = (axes[0].get_position().x0 + axes[3].get_position().x1) / 2; gb = (miss_ax.get_position().x0 + RIGHT) / 2
YT = 0.062
fig.text(ga, YT, "(a) Regime effect by question type (points)", ha="center", va="center", fontsize=6.9, color=INK)
fig.text(gb, YT, "(b) Why answers fail (%)", ha="center", va="center", fontsize=6.9, color=INK)
xr = (axes[3].get_position().x1 + miss_ax.get_position().x0) / 2 - 0.004
fig.add_artist(Line2D([xr, xr], [0.02, 0.90], color="#C9CED4", lw=0.6))
from matplotlib.patches import Patch
h = [Patch(facecolor=NAVY, label="gain"), Patch(facecolor=BRICK, label="loss"), Patch(facecolor=TIE, label="tie (interval includes 0)"),
     Line2D([0], [0], color=INK, lw=0.7, marker="|", ms=4, label="95% interval"), Line2D([], [], color="none", label="{}\u2192{}: harness- to agent-issued score (%)".format(*Q["single-hop"]["rows"]["MemGPT"][:2])),      # the example is a row of the figure
     Line2D([0], [0], color=NAVY, marker="o", ms=2.6, lw=1.1, label="harness-issued (dot) to agent-issued (head)")]
fig.legend(handles=h, loc="upper center", ncol=6, frameon=False, fontsize=5.6, handlelength=1.4, columnspacing=1.1, handletextpad=0.5, bbox_to_anchor=(0.5, 1.035))
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(HERE, f"fig_types_attribution.{ext}"), dpi=320, bbox_inches="tight", pad_inches=0.02)
print("wrote fig_types_attribution.pdf/.png |", {k: Q[k]["rows"]["MemGPT"] for k, _ in TYPES}, "| attribution MemGPT", AT["MemGPT"])
