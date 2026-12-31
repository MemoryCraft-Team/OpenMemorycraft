#!/usr/bin/env python3
"""fig:amort -- accuracy per token against questions per history, on the aligned
1,209 questions, single-turn and multi-turn.

    ATE(N) = Delta_accuracy / (C_ingest / N + C_query)

The inputs are:
  * accuracy: LLM-judge, unweighted mean over the five benchmarks, the same 1,209 questions in every cell;
  * C_query: agent tokens per question by cache status on those same questions (single-turn: read from
    each question's saved OpenClaw session; multi-turn: the row's trace), priced at the agent's rates;
  * C_ingest: write-side model calls metered at the token proxy, in billed dollars per history
    (Mem0: one complete guarded pass; Hindsight: metered on 176 of 308 histories, the other 132
    estimated from their size at the metered rate of the same benchmark);
  * every cost is divided by the same host's full-context cost per question on the same questions.
Inputs: a6_costs.json (a6_costs.py) and hs_ingest_est.json.
  python3 plot_amort_rev.py [--out fig_amort_rev]"""
import argparse, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
P_MISS, P_HIT, P_OUT = 0.09, 0.018, 0.18        # $/M tokens, DeepSeek V4 Flash on OpenRouter (the agent)
D = json.load(open(os.path.join(HERE, "a6_costs.json")))
H = json.load(open(os.path.join(HERE, "hs_ingest_est.json")))
C = D["cells"]; NH = D["n_histories"]
usd = lambda c: (c["miss"] * P_MISS + c["hit"] * P_HIT + c["out"] * P_OUT) / 1e6

# Hindsight write-side cost: metered + size-based estimate for the unmetered histories
e = H["est"]
pooled = sum(v["usd_metered"] for v in e.values()) / sum(  # $ per char over everything metered
    (v["usd_metered"] / v["usd_per_Mchar"] * 1e6) for v in e.values() if v["usd_per_Mchar"])
rate = {b: (v["usd_per_Mchar"] / 1e6 if v["usd_per_Mchar"] else None) for b, v in e.items()}
rate["locomo"] = rate["longmemeval"]            # dialogue sessions, as LongMemEval
rate["ama_bench"] = pooled                      # agent trajectories: pooled rate
hs_total = sum(v["usd_metered"] + v["chars_unmetered"] * rate[b] for b, v in e.items()) + H["spill_usd"]
hs_metered = sum(v["usd_metered"] for v in e.values()) + H["spill_usd"]
INGEST = {"Hindsight": hs_total / NH, "Mem0": D["ingest"]["mem0 (guarded E16 run)"]["usd_total"] / NH,
          "Supermemory": 0.0, "MemOS": 0.0, "MemGPT": 0.0}

FLOOR = C["nohistory (hostA)"]["acc"]
FULL = C["fullctx (hostA, 5,661 run)"]["acc"]
FC = {"hostA": usd(C["fullctx (hostA, 5,661 run)"]), "hostBC": usd(C["fullctx (hostC, 1,209 run)"])}
HOST = {"Mem0": "hostA", "Supermemory": "hostBC", "MemOS": "hostBC", "MemGPT": "hostBC", "Hindsight": "hostBC"}
KEY = {"single": {"Mem0": "mem0 single", "Supermemory": "supermemory single", "MemOS": "memos single", "MemGPT": "memgpt single", "Hindsight": "hindsight single"},
       "multi": {"Mem0": "mem0 multi (guarded)", "Supermemory": "supermemory multi", "MemOS": "memos multi", "MemGPT": "memgpt multi", "Hindsight": "hindsight multi"}}
ORDER = ["Hindsight", "Supermemory", "MemOS", "MemGPT", "Mem0"]
COLORS = {"Supermemory": "#1C6A66", "Hindsight": "#A8501B", "MemOS": "#3D6EA8", "MemGPT": "#7B6191", "Mem0": "#9C3229"}
BENCH_N = [("LongMemEval, MemBench", 1.0), ("AMA-Bench", 12.0), ("MemoryAgentBench", 83.8), ("LoCoMo", 99.4)]
TITLE = {"single": "Single-turn: the harness retrieves once", "multi": "Multi-turn: the agent searches itself"}
YMAX = {"single": 190, "multi": 80}
XMAX = 1000


def series(regime):
    out = []
    for name in ORDER:
        c = C[KEY[regime][name]]; fc = FC[HOST[name]]
        d = c["acc"] - FLOOR; g = INGEST[name] / fc; r = usd(c) / fc
        inf = d / r; fd = FULL - FLOOR
        cross = None if inf <= fd else (g / (d / fd - r) if g > 0 else 1.0)
        out.append(dict(name=name, d=d, g=g, r=r, inf=inf, cross=cross, usd_q=usd(c), acc=c["acc"]))
    return out


def spread(labels, gap):
    """Push label y-positions apart so they do not overlap (labels: list of [y, text, color])."""
    labels.sort(key=lambda t: t[0])
    for i in range(1, len(labels)):
        if labels[i][0] - labels[i - 1][0] < gap: labels[i][0] = labels[i - 1][0] + gap
    return labels


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=os.path.join(HERE, "fig_amort_rev")); a = ap.parse_args()
    plt.rcParams.update({"font.size": 9.5, "pdf.fonttype": 42})
    fd = FULL - FLOOR; N = np.logspace(0, np.log10(XMAX), 500)
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.75))
    for ax, regime in zip(axes, ("single", "multi")):
        S = series(regime); ym = YMAX[regime]
        for _, n in BENCH_N: ax.axvline(n, color="0.86", lw=0.8, zorder=1)
        ax.axhline(fd, color="0.25", lw=1.5, ls="--", zorder=3)
        ax.text(1.12, fd + ym * 0.012, "full context", fontsize=8.4, color="0.25", va="bottom", ha="left")
        labels = []
        for s in S:
            ate = s["d"] / (s["g"] / N + s["r"])
            dashed = regime == "multi" and s["name"] == "Supermemory"      # lies on top of MemOS: dash it so both show
            ax.plot(N, ate, lw=1.9, color=COLORS[s["name"]], zorder=5 if dashed else 4, solid_capstyle="round",
                    ls=(0, (4, 3)) if dashed else "-")
            labels.append([float(ate[-1]), s["name"], COLORS[s["name"]]])
            if s["cross"] and s["g"] > 0 and s["cross"] < XMAX:
                ax.plot([s["cross"]], [fd], "o", ms=5.5, color=COLORS[s["name"]], zorder=6, mec="white", mew=1.2)
                ax.annotate(f"N = {s['cross']:.0f}", (s["cross"], fd), textcoords="offset points", xytext=(-6, 5),
                            fontsize=8.4, color=COLORS[s["name"]], ha="right", fontweight="bold")
        for y, text, col in spread(labels, ym * 0.062):
            ax.text(XMAX * 1.1, y, text, fontsize=8.8, color=col, va="center", ha="left", clip_on=False)
        ax.set_xscale("log"); ax.set_xlim(1, XMAX); ax.set_ylim(0, ym)
        ax.set_xlabel("questions asked against one history ($N$)")
        ax.grid(axis="y", color="0.93", lw=0.7); ax.set_axisbelow(True)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        # where each benchmark sits on the N axis: labels above the plot
        top = ax.secondary_xaxis("top"); top.set_xscale("log")
        top.set_xticks([1.0, 12.0, 91.0]); top.minorticks_off()
        top.set_xticklabels(["LongMemEval,\nMemBench: 1", "AMA-Bench:\n12", "MemoryAgentBench: 84,\nLoCoMo: 99"], fontsize=7.4, color="0.4")
        top.tick_params(length=0, pad=2); top.spines["top"].set_visible(False)
        for lab in top.get_xticklabels()[:1]: lab.set_ha("left")
        ax.set_title(TITLE[regime], fontsize=10, loc="left", pad=30, fontweight="bold")
    axes[0].set_ylabel("accuracy gain per unit cost\n(points over no history per full-context query)")
    fig.subplots_adjust(left=0.075, right=0.89, top=0.8, bottom=0.14, wspace=0.44)
    fig.savefig(a.out + ".pdf"); fig.savefig(a.out + ".png", dpi=200)
    print("->", a.out + ".pdf / .png")

    print(f"\nfloor {FLOOR:.1f}, full context {FULL:.1f} (gain {fd:.1f}); full-context $ per question: hostA {FC['hostA']:.6f}, hostBC {FC['hostBC']:.6f}")
    print(f"Hindsight ingest: metered ${hs_metered:.2f} on 176 histories, estimated total ${hs_total:.2f} = ${hs_total/NH:.4f} per history; Mem0 ${INGEST['Mem0']:.4f} per history")
    for regime in ("single", "multi"):
        print(f"\n{regime}-turn\n{'system':12}{'acc':>6}{'gain':>6}{'$/q':>10}{'C_q/C_full':>11}{'C_ing/C_full':>13}{'ATE(1)':>8}{'ATE(inf)':>9}{'crosses at':>11}")
        for s in series(regime):
            cr = "never" if s["cross"] is None else ("1" if s["g"] == 0 else f"{s['cross']:.0f}")
            print(f"{s['name']:12}{s['acc']:6.1f}{s['d']:6.1f}{s['usd_q']:10.6f}{s['r']:11.2f}{s['g']:13.1f}{s['d']/(s['g']+s['r']):8.1f}{s['inf']:9.1f}{cr:>11}")


if __name__ == "__main__":
    main()
