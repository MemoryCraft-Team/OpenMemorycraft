#!/usr/bin/env python3
"""Turn the token-proxy log into C_ingest, and solve the break-even N*.

Write-side cost is what a memory system pays once per history; query-side cost is what it
pays per question. The practitioner's question -- at how many queries does materialising
memory beat re-scanning the full history -- is the ratio of the two:

    N* = C_ingest(M) / [ C_query(full-context) - C_query(M) ]

with every term in cache-miss-equivalent tokens, so the answer is provider-independent and
can be re-weighted for another price vector without re-running anything. A negative or
undefined N* is itself a result: the memory system never pays for itself against long
context on that workload.

  python ingest_cost.py --proxy-log logs/ingest_tokens.jsonl \
                        --gather ~/mc-gather/results [--per-instance]
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
from pathlib import Path

P_MISS, P_HIT, P_OUT = 0.27, 0.07, 1.10          # $/M tokens, backbone list price
R_HIT, R_OUT = P_HIT / P_MISS, P_OUT / P_MISS
FULLCTX = "baseline-fullcontext"


def teff(miss, hit, out):
    return miss + R_HIT * hit + R_OUT * out


def load_proxy(path):
    """{condition: {instance: (miss, hit, out, n_calls)}} for ingest-phase rows only."""
    acc = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0, 0, 0]))
    for line in Path(path).open():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        phase = r.get("phase") or ""
        if not phase.startswith("ingest:"):       # skip post-ingest and untagged traffic
            continue
        if "error" in r:                          # failed call (429/402/5xx): no tokens, not a call
            continue
        a = acc[phase.split(":", 1)[1]][r.get("tag") or "?"]
        a[0] += r.get("tokens_in_cache_miss") or 0
        a[1] += r.get("tokens_in_cache_hit") or 0
        a[2] += r.get("tokens_out") or 0
        a[3] += 1
    return acc


def unweighted(per_src):
    v = [s / n for s, n in per_src.values() if n]
    return sum(v) / len(v) if v else None


CHUNK = 8000          # the harness chunks session text at this width before ingesting


def covariates(sample_path):
    """{uid: {"chars":…, "sessions":…, "chunks":…}} — all three are known exactly for
    every instance in the sample and measured for none, which is what makes them usable
    to extrapolate a metered probe.

    Input size is the obvious covariate and is the wrong one. Measured against it the fit
    is R²=0.03 (Mem0) and R²=0.001 (Hindsight) -- not a weak relationship but a wrong
    variable. Extraction is invoked per unit of structure, not per character: Mem0 issues
    almost exactly one call per session, Hindsight one per chunk. Against call count the
    same data gives R²=0.87 and R²=0.98. So the covariate is offered as a choice and the
    fit reports which one the data actually supports."""
    out = {}
    for line in Path(sample_path).open():
        r = json.loads(line)
        chars = chunks = 0
        for s in r["sessions"]:
            n = sum(len(t.get("content") or "") for t in s["turns"])
            chars += n
            chunks += max(1, -(-n // CHUNK))
        out[r["uid"]] = {"chars": chars, "sessions": len(r["sessions"]), "chunks": chunks}
    return out


def fit_linear(xs, ys):
    """Least-squares y = a*x + b with R². Averaging a handful of instances would let one
    huge history dominate and says nothing about the rest of the sample; fitting against
    input size states the model explicitly and exposes how well it holds."""
    n = len(xs)
    if n < 3:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return None
    a = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    b = my - a * mx
    ss_res = sum((y - (a * x + b)) ** 2 for x, y in zip(xs, ys))
    ss_tot = sum((y - my) ** 2 for y in ys)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return a, b, r2


def _median(v):
    v = sorted(v)
    n = len(v)
    if not n:
        return None
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2


def query_cost(fp, stat="median", keep_uids=None):
    """Per-question T_eff for one condition file, unweighted over benchmarks.

    MEDIAN, not mean. A cold-cache call bills the runtime's whole resident prefix as
    cache-miss, so full-context's mean miss is 8,622 against a median of 896 -- an order of
    magnitude, and T_eff is linear in miss, so a handful of cold calls decide the mean.
    N* divides by a difference of two such numbers, which makes the choice of statistic
    load-bearing rather than cosmetic: means can flip its sign."""
    per_src = collections.defaultdict(lambda: ([], [], []))
    for line in Path(fp).open():
        r = json.loads(line)
        t = r.get("trace") or {}
        if not t.get("usage_found"):
            continue
        # Both halves of the denominator must describe the SAME questions, not merely the
        # same host. The full-context reference was measured on a size-stratified subset
        # far heavier than the sample average (median T_eff ~69k against ~22k); pairing it
        # with a memory system's whole-sample cost would put a subset difference into N*
        # and report it as a system difference. Restricting both to the subset's instances
        # reuses the runs that already exist instead of re-ingesting anything.
        if keep_uids is not None and r.get("uid") not in keep_uids:
            continue
        a = per_src[r["source"]]
        a[0].append(t.get("tokens_in_cache_miss") or 0)
        a[1].append(t.get("tokens_in_cache_hit") or 0)
        a[2].append(t.get("tokens_out") or 0)
    if not per_src:
        return None
    agg = _median if stat == "median" else (lambda v: sum(v) / len(v) if v else None)
    # Aggregate within a benchmark first, then unweighted across benchmarks -- the same
    # rule the rest of the paper uses, so cost and accuracy are aggregated alike.
    vals = [teff(agg(a[0]), agg(a[1]), agg(a[2])) for a in per_src.values()
            if a[0] and agg(a[0]) is not None]
    return sum(vals) / len(vals) if vals else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proxy-log", default=None,
                    help="token-proxy log from a metered probe. Omit for systems whose "
                         "gate showed no write-time model call at all (C_ingest = 0 by "
                         "construction) and use --zero-ingest instead.")
    ap.add_argument("--zero-ingest", default="",
                    help="comma-separated conditions whose gate showed the ingest path "
                         "stores text verbatim -- no extraction, no API call, so nothing "
                         "to meter. Their numerator is 0, but N* is still not automatically "
                         "0: if a memory system costs MORE per query than re-reading the "
                         "history (retrieved text busts the prompt cache), it never pays "
                         "off even when it is free to build. That distinction is exactly "
                         "what the denominator decides.")
    ap.add_argument("--gather", default="~/mc-gather/results")
    ap.add_argument("--sample", default="sample_e1.jsonl",
                    help="sample whose instances the metered probe is extrapolated to")
    ap.add_argument("--per-instance", action="store_true",
                    help="also list C_ingest for each metered instance")
    ap.add_argument("--stat", choices=["median", "mean"], default="median",
                    help="statistic for per-question query cost (median: see query_cost)")
    ap.add_argument("--fullctx-file", default=None,
                    help="baseline-fullcontext.jsonl measured ON THIS HOST (e.g. the "
                         "costref run). Both query costs in N* must come from one host: "
                         "cache-hit is a per-host constant, so subtracting across hosts "
                         "compares scheduling regimes rather than memory systems. Only "
                         "one host ever ran full-context originally, which left four of "
                         "the five systems with no denominator at all.")
    ap.add_argument("--cond-file", default=None,
                    help="the memory condition's own E0 jsonl, if not under --gather")
    ap.add_argument("--host", default="",
                    help="label for the host these numbers were measured on. N* is NOT "
                         "comparable across hosts even on identical questions: on the same "
                         "20-instance subset full-context costs 24,391 miss-equivalent "
                         "tokens on one host and ~69,000 on two others, which moves N* by "
                         "roughly 3x. The ratio column is the cross-host quantity.")
    ap.add_argument("--restrict-to", default=None,
                    help="a sample jsonl (e.g. sample_costref.jsonl); both query costs are "
                         "computed only on its instances so numerator and denominator "
                         "describe the same questions")
    args = ap.parse_args()

    ing = load_proxy(args.proxy_log) if args.proxy_log else collections.defaultdict(dict)
    if args.proxy_log and not ing:
        raise SystemExit(f"no ingest-phase rows in {args.proxy_log} — was MC_TOKEN_PROXY set, "
                         f"and were the backends' LLM base URLs pointed at the proxy?")
    zero = [c.strip() for c in args.zero_ingest.split(",") if c.strip()]
    if not ing and not zero:
        raise SystemExit("nothing to report: pass --proxy-log, --zero-ingest, or both.")

    g = Path(args.gather).expanduser()
    e0 = sorted(glob.glob(str(g / "e0-openclaw-*")))
    e0dir = Path(e0[0]) if e0 else None
    if e0dir and (e0dir / "aligned_full").exists():
        e0dir = e0dir / "aligned_full"

    print(f"price ratios: rho_hit={R_HIT:.3f} rho_out={R_OUT:.3f}   "
          f"(all costs in cache-miss-equivalent tokens)\n")
    print(f"{'condition':22}{'inst':>6}{'calls':>7}{'C_ingest':>12}{'C_query':>10}"
          f"{'C_q(full)':>11}{'saving':>8}{'ratio':>7}{'N*':>7}  host")

    keep = None
    if args.restrict_to:
        keep = {json.loads(l)["uid"] for l in Path(args.restrict_to).open()}
        print(f"query costs restricted to the {len(keep)} instances in "
              f"{args.restrict_to}\n")

    if args.fullctx_file:
        cq_full = query_cost(Path(args.fullctx_file), args.stat, keep)
        print(f"full-context query cost from {args.fullctx_file} (this host)\n")
    else:
        cq_full = query_cost(e0dir / f"{FULLCTX}.jsonl", args.stat, keep) if e0dir else None

    cov = covariates(args.sample) if args.sample else {}
    fits = {}
    for cond in sorted(ing):
        per = ing[cond]
        vals = [teff(*a[:3]) for a in per.values()]
        calls = sum(a[3] for a in per.values()) / len(per)

        # Extrapolate rather than average, and let the data pick the covariate. The
        # probe spans the range by construction (run_ingest_probe.sh), so applying the
        # fit to the full sample interpolates rather than guesses.
        best = None
        if len(per) >= 3 and cov:
            for name in ("chunks", "sessions", "chars"):
                xy = [(cov[u][name], teff(*a[:3])) for u, a in per.items() if u in cov]
                f = fit_linear([x for x, _ in xy], [y for _, y in xy]) if len(xy) >= 3 else None
                if f and (best is None or f[2] > best[1][2]):
                    best = (name, f)
        if best:
            name, (a_, b_, r2) = best
            fits[cond] = best
            c_ing = sum(a_ * cov[u][name] + b_ for u in cov) / len(cov)
        else:
            c_ing = sum(vals) / len(vals)

        base = cond[:-3] if cond.endswith("-e1") else cond
        cq = None
        if args.cond_file and Path(args.cond_file).exists():
            cq = query_cost(Path(args.cond_file), args.stat, keep)
        elif e0dir and (e0dir / f"{base}.jsonl").exists():
            cq = query_cost(e0dir / f"{base}.jsonl", args.stat, keep)

        # Three outcomes, and only one of them is a number.
        #   denominator <= 0  the memory system costs at least as much per query as full
        #                     context does, so it never amortises. With prompt caching
        #                     collapsing full context's marginal cost ~29x this is a real
        #                     possibility and a result in its own right -- not an error,
        #                     and not something to report as a negative N*.
        #   C_ingest == 0     nothing is spent at write time (embed-and-store), so the
        #                     memory is worth building from the first query.
        if cq is None or cq_full is None:
            nstar = "–"
        elif c_ing <= 0:
            nstar = "0"
        elif cq_full - cq <= 0:
            nstar = "never"
        else:
            nstar = f"{c_ing / (cq_full - cq):,.0f}"


        # The ratio is the number to compare across hosts; N* is not. Both are printed
        # because the ratio answers "how much cheaper is a query" and N* answers "after how
        # many queries has that paid for the build" -- and only the second needs an
        # absolute cost scale, which is exactly what differs by host.
        if cq is not None and cq_full:
            ratio, saving = cq / cq_full, f"{100 * (cq_full - cq) / cq_full:.0f}%"
            s_ratio = f"{ratio:.2f}"
        else:
            saving = s_ratio = "–"
        s_cq = f"{cq:,.0f}" if cq is not None else "–"
        s_cqf = f"{cq_full:,.0f}" if cq_full is not None else "–"
        print(f"{cond:22}{len(per):6d}{calls:7.1f}{c_ing:12,.0f}{s_cq:>10}{s_cqf:>11}"
              f"{saving:>8}{s_ratio:>7}{nstar:>7}  {args.host}")

        if args.per_instance:
            for inst, a in sorted(per.items()):
                print(f"    {inst:34}{teff(*a[:3]):12,.0f}  ({a[3]} calls)")

    for cond in zero:
        cq = None
        if args.cond_file and Path(args.cond_file).exists():
            cq = query_cost(Path(args.cond_file), args.stat, keep)
        elif e0dir and (e0dir / f"{cond}.jsonl").exists():
            cq = query_cost(e0dir / f"{cond}.jsonl", args.stat, keep)
        if cq is None or cq_full is None:
            nstar = "–"
        elif cq_full - cq <= 0:
            nstar = "never"        # free to build, still not worth it: per-query cost is higher
        else:
            nstar = "0"            # free to build and cheaper per query: worth it immediately
        if cq is not None and cq_full:
            saving = f"{100 * (cq_full - cq) / cq_full:.0f}%"
            s_ratio = f"{cq / cq_full:.2f}"
        else:
            saving = s_ratio = "–"
        s_cq = f"{cq:,.0f}" if cq is not None else "–"
        s_cqf = f"{cq_full:,.0f}" if cq_full is not None else "–"
        print(f"{cond:22}{'—':>6}{'—':>7}{0:12,}{s_cq:>10}{s_cqf:>11}"
              f"{saving:>8}{s_ratio:>7}{nstar:>7}  {args.host}")

    if fits:
        print("\nFit used for extrapolation  (C_ingest = a x COVARIATE + b), best of "
              "chunks / sessions / chars:")
        for cond, (name, (a_, b_, r2)) in sorted(fits.items()):
            flag = "" if r2 >= 0.8 else "   <-- weak: report the distribution, do not extrapolate"
            print(f"  {cond:20} {name:9} a={a_:12,.1f}  b={b_:>12,.0f}  R2={r2:.3f}{flag}")
        print("  C_ingest above is the fit applied to every instance in the sample, not the "
              "mean of the metered ones.")

    print(f"\nN* = queries against one history before materialising memory beats "
          f"re-scanning full context.\n"
          f"  'never' = the memory system's per-query cost is not below full context's, so "
          f"it never amortises\n"
          f"            on this workload. That is a result, not a failure.\n"
          f"  '0'     = nothing is spent at write time, so it is worth building immediately.\n"
          f"  '-'     = one of the two query costs is missing. Both must come from the SAME "
          f"host:\n"
          f"            cache-hit is a per-host constant, so subtracting across hosts "
          f"compares\n"
          f"            scheduling regimes, not memory systems.\n"
          f"Per-question cost uses the {args.stat}.\n"
          f"\nsaving / ratio = how much cheaper one question is against re-reading the "
          f"history.\n"
          f"COMPARE THESE ACROSS SYSTEMS, NOT N*. On one identical 20-instance subset, "
          f"full-context\n"
          f"costs 24,391 miss-equivalent tokens on one host and 68,601 / 70,457 on two "
          f"others -- the\n"
          f"latter two agree to 2.6%, so the gap is the host's resident context, not the "
          f"questions.\n"
          f"N* divides C_ingest by an absolute difference and therefore inherits that "
          f"scale: the same\n"
          f"system measured on the cheaper host would report an N* about 3x larger. The "
          f"ratio does not.")
    if cq_full is not None:
        print(f"\nNote: C_query(full-context) = {cq_full:,.0f} miss-equivalent tokens is the "
              f"{args.stat} over questions that SHARE a history, so it already reflects prompt "
              f"caching;\nthe first question against a history costs far more (median "
              f"cache-miss 14,020 -> 480 thereafter).")


if __name__ == "__main__":
    main()
