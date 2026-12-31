#!/usr/bin/env python3
"""fig:pareto -- cost-accuracy frontier under both retrieval regimes, on the aligned 1,209 questions.

x: query cost per question as a share of the same host's full-context cost on the same questions (log scale);
y: LLM-judge accuracy, unweighted mean over the five benchmarks.
A point is on the frontier if no other point in its panel is both cheaper and at least as accurate.
Ingestion is on neither axis (see the break-even table); full context and no history are the same in both panels.

Inputs: a6_costs.json (a6_costs.py).
  python3 plot_pareto_rev.py [--prices billed|list] [--layout wide|column] [--out fig_pareto_rev]
--layout wide: two panels side by side, 7.4 in, for a two-column figure*; column: stacked, 3.35 in, for one column."""
import argparse, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
PRICES = {"billed": (0.09, 0.018, 0.18), "list": (0.27, 0.07, 1.10)}
C = json.load(open(os.path.join(HERE, "a6_costs.json")))["cells"]
SYS = ["Hindsight", "Supermemory", "MemOS", "MemGPT", "Mem0"]
HOST = {"Mem0": "hostA", "Supermemory": "hostBC", "MemOS": "hostBC", "MemGPT": "hostBC", "Hindsight": "hostBC"}
FCKEY = {"hostA": "fullctx (hostA, 5,661 run)", "hostBC": "fullctx (hostC, 1,209 run)"}
KEY = {"single": {s: f"{s.lower()} single" for s in SYS}, "multi": {s: f"{s.lower()} multi" for s in SYS}}
KEY["multi"]["Mem0"] = "mem0 multi (guarded)"
COLORS = {"Supermemory": "#1C6A66", "Hindsight": "#A8501B", "MemOS": "#3D6EA8", "MemGPT": "#7B6191", "Mem0": "#9C3229"}
INK, MUTED, GRID = "#1a1a1a", "#6b6b6b", "#e6e6e6"
TITLE = {"single": "Single-turn: the harness retrieves once", "multi": "Multi-turn: the agent searches itself"}
# label offsets in points (dx, dy, ha) so that no two labels collide
OFF = {"single": {"Mem0": (-7, -4, "right"), "MemGPT": (8, -9, "left"), "Hindsight": (-7, 3, "right"), "MemOS": (8, -3, "left"), "Supermemory": (8, -4, "left")},
       "multi": {"Mem0": (8, -4, "left"), "MemGPT": (-8, -3, "right"), "MemOS": (-8, -14, "center"), "Supermemory": (16, -26, "center"), "Hindsight": (0, 8, "center")}}


def points(regime, p):
    pm, ph, po = p
    usd = lambda c: (c["miss"] * pm + c["hit"] * ph + c["out"] * po) / 1e6
    fc = {h: usd(C[k]) for h, k in FCKEY.items()}
    P = [dict(name="No history", x=usd(C["nohistory (hostA)"]) / fc["hostA"], y=C["nohistory (hostA)"]["acc"], kind="base"),
         dict(name="Full context", x=1.0, y=C[FCKEY["hostA"]]["acc"], kind="base")]
    for s in SYS:
        c = C[KEY[regime][s]]; P.append(dict(name=s, x=usd(c) / fc[HOST[s]], y=c["acc"], kind="sys"))
    for a in P:
        a["front"] = not any(b is not a and b["x"] <= a["x"] and b["y"] >= a["y"] and (b["x"] < a["x"] or b["y"] > a["y"]) for b in P)
    return P


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--prices", default="billed", choices=list(PRICES))
    ap.add_argument("--layout", default="wide", choices=["wide", "column"])
    ap.add_argument("--out", default=None); a = ap.parse_args()
    stacked = a.layout == "column"
    a.out = a.out or os.path.join(HERE, "fig_pareto_rev" + ("_col" if stacked else ""))
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
    plt.rcParams.update({"font.size": 8 if stacked else 9})
    fs = 7.6 if stacked else 8.4
    fig, axes = plt.subplots(2, 1, figsize=(3.35, 4.5), sharex=True) if stacked else plt.subplots(1, 2, figsize=(7.4, 3.25), sharey=True)
    for ax, regime in zip(axes, ("single", "multi")):
        P = points(regime, PRICES[a.prices])
        ax.axvline(1.0, color=MUTED, lw=0.8, ls=(0, (2, 3)), zorder=1)
        F = sorted((q for q in P if q["front"]), key=lambda q: q["x"])
        ax.plot([q["x"] for q in F], [q["y"] for q in F], color=MUTED, lw=1.2, ls=(0, (5, 3)), zorder=2)
        for q in P:
            if q["kind"] == "base":
                full = q["name"] == "Full context"
                ax.plot(q["x"], q["y"], "o", ms=7.5, mfc=INK if full else "white", mec=INK if full else MUTED, mew=1.6, zorder=4)
                ax.annotate(q["name"], (q["x"], q["y"]), textcoords="offset points", xytext=(8, -3), fontsize=fs,
                            color=INK if full else MUTED, ha="left")
                continue
            col = COLORS[q["name"]]
            if q["front"]: ax.plot(q["x"], q["y"], "o", ms=8, mfc=col, mec="white", mew=1.4, zorder=5)
            else: ax.plot(q["x"], q["y"], "D", ms=6.2, mfc="white", mec=col, mew=1.7, zorder=5)
            dx, dy, ha = OFF[regime][q["name"]]
            far = abs(dy) > 18          # a label set away from its marker gets a thin leader line
            ax.annotate(q["name"], (q["x"], q["y"]), textcoords="offset points", xytext=(dx, dy), fontsize=fs, color=INK, ha=ha,
                        va="top" if far else "baseline",
                        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkA=0.5, shrinkB=4.5) if far else None)
        ax.set_xscale("log"); ax.set_xlim(0.085, 6.5); ax.set_ylim(0, 62)
        ax.set_xticks([0.1, 0.2, 0.5, 1, 2, 5]); ax.set_xticklabels(["0.1", "0.2", "0.5", "1", "2", "5"]); ax.minorticks_off()
        ax.grid(color=GRID, lw=0.7); ax.set_axisbelow(True)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        ax.set_title(TITLE[regime], fontsize=8.4 if stacked else 9.4, loc="left", fontweight="bold", color=INK, pad=5 if stacked else 8)
        if not stacked or regime == "multi": ax.set_xlabel("query cost / same-host full-context cost", color=INK)
        if stacked or regime == "single": ax.set_ylabel("LLM-judge accuracy (%)", color=INK)
    axes[1].legend(handles=[Line2D([], [], marker="o", ls="", ms=7.6, mfc=MUTED, mec="white", mew=1.2, label="on the frontier"),
                            Line2D([], [], marker="D", ls="", ms=5.6, mfc="white", mec=MUTED, mew=1.6, label="dominated")],
                   loc="lower right", frameon=False, fontsize=fs - 0.2, handletextpad=0.3, borderaxespad=0.2)
    if stacked: fig.subplots_adjust(left=0.145, right=0.975, top=0.955, bottom=0.095, hspace=0.2)
    else: fig.subplots_adjust(left=0.085, right=0.985, top=0.9, bottom=0.155, wspace=0.07)
    fig.savefig(a.out + ".pdf"); fig.savefig(a.out + ".png", dpi=200)
    print("->", a.out + ".pdf / .png", f"(prices: {a.prices})")
    for regime in ("single", "multi"):
        print(f"\n{regime}-turn   {'':14}{'cost/full ctx':>14}{'accuracy':>10}   frontier")
        for q in sorted(points(regime, PRICES[a.prices]), key=lambda q: q["x"]):
            print(f"   {q['name']:22}{q['x']:14.2f}{q['y']:10.1f}   {'yes' if q['front'] else 'dominated'}")


if __name__ == "__main__":
    main()
