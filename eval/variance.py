#!/usr/bin/env python3
"""Spread of a condition's score across repeated runs — the noise floor.

Point estimates from a single run cannot support a claim that two configurations "agree"
or "differ": both need a scale to be judged against. This reports, per (framework,
condition), the mean over repeats and the sample standard deviation of that mean, so
differences reported elsewhere can be stated as multiples of it.

  python variance.py --runs "results/var-r*" --metric judge

Reads <run>/<framework>/<condition>.jsonl, scoring each repeat exactly the way the paper
does (unweighted mean over benchmarks) before taking the spread.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import statistics
from pathlib import Path


def score(row, metric):
    if metric == "judge":
        v = row.get("judge_correct")
        return None if v is None else (1.0 if v else 0.0)
    return row.get("f1", 0.0)


def condition_mean(fp, metric):
    """Unweighted mean over benchmarks for one condition file, or None."""
    acc = collections.defaultdict(lambda: [0.0, 0])
    for line in Path(fp).open():
        r = json.loads(line)
        if not r.get("ok", True):
            continue
        v = score(r, metric)
        if v is None:
            continue
        a = acc[r["source"]]
        a[0] += v
        a[1] += 1
    per = [s / n for s, n in acc.values() if n]
    return (sum(per) / len(per)) if per else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/var-r*",
                    help="glob over repeat directories")
    ap.add_argument("--metric", choices=["judge", "f1"], default="judge")
    ap.add_argument("--n-probe", type=int, default=None,
                    help="QA count in one repeat (for scaling the noise floor)")
    ap.add_argument("--n-full", type=int, default=None,
                    help="QA count in the reported experiments, e.g. 1049")
    args = ap.parse_args()

    runs = sorted(glob.glob(args.runs))
    if not runs:
        raise SystemExit(f"no run directories match {args.runs}")

    # {(framework, condition): [score per repeat]}
    cells = collections.defaultdict(list)
    for run in runs:
        for fp in sorted(Path(run).glob("*/*.jsonl")):
            if fp.stem == "all":
                continue
            m = condition_mean(fp, args.metric)
            if m is not None:
                cells[(fp.parent.name, fp.stem)].append(m)

    if not cells:
        raise SystemExit("no scored rows found — was rejudge run on the repeat dirs?")

    fmt = (lambda x: f"{100*x:.1f}") if args.metric == "judge" else (lambda x: f"{x:.3f}")
    print(f"metric = {args.metric}   repeats found: {len(runs)}\n")
    print(f"{'framework':11}{'condition':20}{'n':>3}{'mean':>9}{'sd':>8}{'range':>16}")
    sds = []
    for (fw, cond), vals in sorted(cells.items()):
        mean = statistics.fmean(vals)
        sd = statistics.stdev(vals) if len(vals) > 1 else float("nan")
        rng = f"{fmt(min(vals))}–{fmt(max(vals))}"
        if len(vals) > 1:
            sds.append(sd)
        print(f"{fw:11}{cond:20}{len(vals):3d}{fmt(mean):>9}"
              f"{(fmt(sd) if len(vals) > 1 else '–'):>8}{rng:>16}")

    if sds:
        pooled = statistics.fmean(sds)
        unit = "points" if args.metric == "judge" else "F1"
        print(f"\nPooled SD across cells (on the probe subset): {fmt(pooled)} {unit}.")

        # The probe runs a SMALLER question set than the reported experiments, and
        # per-question noise averages down as 1/sqrt(n). Quoting the probe's SD directly
        # against a full-sample comparison would overstate the noise several-fold and
        # could bury a real difference, so scale it to the size actually being compared.
        if args.n_probe and args.n_full:
            factor = (args.n_probe / args.n_full) ** 0.5
            scaled = pooled * factor
            print(f"Scaled to the reported sample ({args.n_probe} -> {args.n_full} QA, "
                  f"x{factor:.2f}): {fmt(scaled)} {unit}.")
            print(f"  A gap under ~{fmt(2*scaled)} {unit} on the full sample is within twice "
                  f"the run-to-run spread; one several times larger is a difference.")
        else:
            print(f"  A gap under ~{fmt(2*pooled)} {unit} is within twice the spread on this "
                  f"subset. Pass --n-probe/--n-full to scale it to the reported sample.")

        if len(runs) < 5:
            print(f"NOTE: an SD from {len(runs)} repeats is itself imprecise (roughly "
                  f"±{100/(2*(len(runs)-1))**0.5:.0f}% relative). More repeats tighten it far "
                  f"more than a larger subset does — the question set is fixed across "
                  f"repeats, so it contributes no variance of its own.")


if __name__ == "__main__":
    main()
