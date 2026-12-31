#!/usr/bin/env python3
"""The two cost figures as ONE row of four panels, for a two-column figure* (7.1 in wide).

  (a) (b)  accuracy gain per unit cost against questions per history, single- and multi-turn   (= fig_amort_rev)
  (c) (d)  cost-accuracy frontier, single- and multi-turn                                      (= fig_pareto_rev)

Same data and rules as plot_amort_rev.py and plot_pareto_rev.py, which it imports.
  python3 plot_cost_row.py [--out fig_cost_row]"""
import argparse, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
import plot_amort_rev as A
import plot_pareto_rev as P

HERE = os.path.dirname(os.path.abspath(__file__))
INK, MUTED = "#1a1a1a", "#6b6b6b"
SUB_Y = -0.345        # panel titles sit under the panels, below the x-axis label (axes fraction)
COL = A.COLORS
# label offsets for the frontier panels, in points
# where each system's name goes in the frontier panels: (x, y) in data units, alignment, leader line or not
POS = {"single": {"Mem0": (0.158, 32.6, "right", False), "MemGPT": (0.26, 25.3, "left", False), "Hindsight": (0.205, 49.4, "right", False),
                  "MemOS": (0.40, 37.6, "left", False), "Supermemory": (1.22, 41.0, "left", True)},
       # agent-issued: four diamonds sit close together, so the labels are spread around them and no leader crosses a label.
       # A fifth entry is where on the label's box the leader starts (fractions of its width and height).
       "multi": {"Mem0": (0.385, 39.3, "right", False), "MemGPT": (2.08, 47.6, "center", False),
                 "Hindsight": (6.3, 55.6, "right", True, (0.68, 0.0)), "MemOS": (1.75, 33.6, "center", True, (0.74, 1.0)),
                 "Supermemory": (6.3, 26.0, "right", True, (0.72, 1.0))}}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=os.path.join(HERE, "fig_cost_row")); a = ap.parse_args()
    fs = 6.6
    plt.rcParams.update({"font.size": fs, "pdf.fonttype": 42, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.linewidth": 0.6, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                         "xtick.minor.size": 1.5, "xtick.minor.width": 0.4})
    fig, axes = plt.subplots(1, 4, figsize=(7.1, 1.95))
    fd = A.FULL - A.FLOOR; N = np.logspace(0, np.log10(A.XMAX), 400)
    # ---- (a), (b): accuracy gain per unit cost
    for ax, regime, tag in zip(axes[:2], ("single", "multi"), "ab"):
        ym = A.YMAX[regime]
        for _, n in A.BENCH_N: ax.axvline(n, color="0.87", lw=0.6, zorder=1)
        ax.axhline(fd, color="0.25", lw=1.0, ls="--", zorder=3)
        ax.text(1.15, fd + ym * 0.015, "full context", fontsize=fs - 0.6, color="0.25", va="bottom", ha="left")
        for s in A.series(regime):
            ate = s["d"] / (s["g"] / N + s["r"])
            dashed = regime == "multi" and s["name"] == "Supermemory"
            ax.plot(N, ate, lw=1.25, color=COL[s["name"]], zorder=5 if dashed else 4, ls=(0, (4, 3)) if dashed else "-")
            if s["cross"] and s["g"] > 0 and s["cross"] < A.XMAX:
                ax.plot([s["cross"]], [fd], "o", ms=3.6, color=COL[s["name"]], zorder=6, mec="white", mew=0.8)
                ax.annotate(f"$N$={s['cross']:.0f}", (s["cross"], fd), textcoords="offset points", xytext=(-3, 3), fontsize=fs - 0.4,
                            color=COL[s["name"]], ha="right", fontweight="bold")
        ax.set_xscale("log"); ax.set_xlim(1, A.XMAX); ax.set_ylim(0, ym)
        ax.set_xlabel("questions per history ($N$)", labelpad=1.5, color=INK)
        ax.grid(axis="y", color="0.93", lw=0.5); ax.set_axisbelow(True)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        # where the benchmarks sit, as short marks inside the top edge
        for x, lab, ha, yy in ((1.0, "LongMem, Memb.", "left", 0.985), (12.0, "AMA", "center", 0.905), (91.0, "MAB, LoCoMo", "center", 0.905)):
            ax.text(x * (1.12 if ha == "left" else 1.0), ym * yy, lab, fontsize=fs - 1.5, color="0.45", ha=ha, va="top", zorder=2,
                    bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none"))
        ax.text(0.5, SUB_Y, f"({tag}) Gain per cost, {'harness-issued' if regime == 'single' else 'agent-issued'}", transform=ax.transAxes,
                ha="center", va="top", fontsize=fs - 0.1, color=INK)
    axes[0].set_ylabel("accuracy gain per unit cost", labelpad=2, color=INK)
    # ---- (c), (d): frontier
    for ax, regime, tag in zip(axes[2:], ("single", "multi"), "cd"):
        pts = P.points(regime, P.PRICES["billed"])
        ax.axvline(1.0, color=MUTED, lw=0.6, ls=(0, (2, 3)), zorder=1)
        F = sorted((q for q in pts if q["front"]), key=lambda q: q["x"])
        ax.plot([q["x"] for q in F], [q["y"] for q in F], color=MUTED, lw=0.8, ls=(0, (5, 3)), zorder=2)
        for q in pts:
            if q["kind"] == "base":
                full = q["name"] == "Full context"
                ax.plot(q["x"], q["y"], "o", ms=4.6, mfc=INK if full else "white", mec=INK if full else MUTED, mew=1.0, zorder=4)
                ax.annotate("full context" if full else "no history", (q["x"], q["y"]), textcoords="offset points", xytext=(-5, 3) if full else (5, -2),
                            fontsize=fs - 0.6, color=INK if full else MUTED, ha="right" if full else "left")
                continue
            c = COL[q["name"]]
            if q["front"]: ax.plot(q["x"], q["y"], "o", ms=4.8, mfc=c, mec="white", mew=0.8, zorder=5)
            else: ax.plot(q["x"], q["y"], "D", ms=3.7, mfc="white", mec=c, mew=1.0, zorder=5)
            tx, ty, ha, lead, *rp = POS[regime][q["name"]]                  # every system is named at its point
            ap = dict(arrowstyle="-", color=c, lw=0.45, shrinkA=1.0, shrinkB=2.8, **({"relpos": rp[0]} if rp else {})) if lead else None
            ax.annotate(q["name"], (q["x"], q["y"]), xytext=(tx, ty), textcoords="data", fontsize=fs - 0.9, color=c, ha=ha, va="center", zorder=6,
                        arrowprops=ap)
        ax.set_xscale("log"); ax.set_xlim(0.085, 6.5); ax.set_ylim(0, 62)
        ax.set_xticks([0.1, 0.2, 0.5, 1, 2, 5]); ax.set_xticklabels(["0.1", "0.2", "0.5", "1", "2", "5"]); ax.minorticks_off()
        ax.grid(color="0.93", lw=0.5); ax.set_axisbelow(True)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        ax.set_xlabel("query cost / full-context cost", labelpad=1.5, color=INK)
        ax.text(0.5, SUB_Y, f"({tag}) Frontier, {'harness-issued' if regime == 'single' else 'agent-issued'}", transform=ax.transAxes,
                ha="center", va="top", fontsize=fs - 0.1, color=INK)
    axes[2].set_ylabel("judge accuracy (%)", labelpad=2, color=INK)
    # ---- one legend for all four panels
    h = [Line2D([], [], color=COL[n], lw=1.6, marker="o", ms=3.6, mec="white", mew=0.6, label="MemGPT-engine" if n == "MemGPT" else n) for n in A.ORDER]
    h += [Line2D([], [], marker="o", ls="", ms=4.4, mfc=MUTED, mec="white", mew=0.7, label="on the frontier"),
          Line2D([], [], marker="D", ls="", ms=3.5, mfc="white", mec=MUTED, mew=1.0, label="dominated")]
    fig.legend(handles=h, loc="upper center", ncol=7, frameon=False, fontsize=fs, handlelength=1.5, columnspacing=1.3, handletextpad=0.4, bbox_to_anchor=(0.5, 1.01))
    fig.subplots_adjust(left=0.058, right=0.995, top=0.90, bottom=0.275, wspace=0.30)
    fig.savefig(a.out + ".pdf"); fig.savefig(a.out + ".png", dpi=300)
    print("->", a.out + ".pdf / .png")


if __name__ == "__main__":
    main()
