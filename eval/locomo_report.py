#!/usr/bin/env python3
"""LoCoMo-focused report. Computes, per condition, the lancedb/locomo-eval style
**success rate** (a.k.a. completion rate = judge-correct / total) plus a
per-category breakdown (the 5 LoCoMo question types), EM, token-F1, latency, and
correct/wrong/error counts.

  python locomo_report.py                      # report from existing rows (EM/F1/latency; success rate if already judged)
  python locomo_report.py --judge              # first judge the locomo rows (DeepSeek), then report success rate
  python locomo_report.py --judge --workers 16 --out results

Notes:
- "success" = LLM judge marks the prediction correct (abstention/adversarial: a
  refusal counts as correct). Agent-call failures (ok=false) count as wrong.
- --judge only (re)judges the LOCOMO rows; it preserves non-locomo rows untouched.
"""
from __future__ import annotations
import argparse, json, os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import harness  # reuse run_judge

HERE = Path(__file__).resolve().parent
CATS = ["single_hop", "multi_hop", "temporal", "open_domain", "adversarial"]


def judge_cfg(provider):
    if provider == "deepseek":
        return {"provider": "openai", "model": "deepseek-chat",
                "api_key": os.environ.get("DEEPSEEK_API_KEY"),
                "base_url": "https://api.deepseek.com/v1"}
    if provider in ("openai", "chatgpt"):
        return {"provider": "openai", "model": "gpt-4o-mini",
                "api_key": os.environ.get("OPENAI_API_KEY"),
                "base_url": "https://api.openai.com/v1"}
    return {"provider": "anthropic", "model": "claude-haiku-4-5",
            "api_key": os.environ.get("ANTHROPIC_API_KEY"), "base_url": None}


def judge_locomo(out_dir, jcfg, workers):
    for fp in sorted(Path(out_dir).glob("*.jsonl")):
        if fp.name == "all.jsonl":
            continue
        rows = [json.loads(l) for l in fp.open()]
        todo = [r for r in rows if r.get("source") == "locomo"
                and r.get("ok", True) and r.get("judge_correct") is None]
        if not todo:
            continue

        def do(r):
            v = harness.run_judge(r["question"], r.get("gold", []), r.get("prediction", ""),
                                  r.get("abstention", False), jcfg, None)
            r["judge_correct"] = v.get("correct")
            r["judge_reason"] = v.get("reason")
            return v.get("correct") is not None

        with ThreadPoolExecutor(max_workers=workers) as ex:
            n = sum(ex.map(do, todo))
        with fp.open("w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[judge] {fp.name}: judged {n}/{len(todo)} locomo rows")


def report(out_dir):
    files = [fp for fp in sorted(Path(out_dir).glob("*.jsonl")) if fp.name != "all.jsonl"]
    conds = {}
    for fp in files:
        loco = [json.loads(l) for l in fp.open() if json.loads(l).get("source") == "locomo"]
        # (re-read once for speed)
        loco = [r for r in (json.loads(l) for l in fp.open()) if r.get("source") == "locomo"]
        if loco:
            conds[fp.stem] = loco
    if not conds:
        print("no locomo rows found in", out_dir); return

    def succ(rows):
        n = len(rows)
        correct = sum(1 for r in rows if r.get("judge_correct"))
        return correct, n

    # headline table
    print("\n## LoCoMo — success rate (completion rate = judge-correct / total)\n")
    print("| condition | success | correct | wrong | error | EM | F1 | latency (s) | judged? |")
    print("|---|---|---|---|---|---|---|---|---|")
    for c, rows in conds.items():
        n = len(rows)
        err = sum(1 for r in rows if not r.get("ok", True))
        judged = sum(1 for r in rows if r.get("judge_correct") is not None)
        correct, _ = succ(rows)
        wrong = n - correct - err if judged else 0
        em = sum(r.get("em", 0) for r in rows) / n
        f1 = sum(r.get("f1", 0) for r in rows) / n
        lat = sum(r.get("latency", 0) for r in rows) / n
        sr = f"{correct/n:.1%}" if judged else "— (run --judge)"
        print(f"| {c} | {sr} | {correct} | {wrong if judged else '—'} | {err} | "
              f"{em:.3f} | {f1:.3f} | {lat:.1f} | {judged}/{n} |")

    # per-category success rate
    print("\n## LoCoMo — success rate by category\n")
    print("| condition | " + " | ".join(CATS) + " | overall |")
    print("|" + "---|" * (len(CATS) + 2))
    for c, rows in conds.items():
        by = defaultdict(list)
        for r in rows:
            by[r.get("question_type")].append(r)
        cells = []
        anyjudged = any(r.get("judge_correct") is not None for r in rows)
        for cat in CATS:
            g = by.get(cat, [])
            if not g:
                cells.append("–")
            elif not anyjudged:
                cells.append(f"F1 {sum(r.get('f1',0) for r in g)/len(g):.2f}")
            else:
                cells.append(f"{sum(1 for r in g if r.get('judge_correct'))/len(g):.0%} (n={len(g)})")
        ov = (f"{sum(1 for r in rows if r.get('judge_correct'))/len(rows):.0%}"
              if anyjudged else f"F1 {sum(r.get('f1',0) for r in rows)/len(rows):.2f}")
        print(f"| {c} | " + " | ".join(cells) + f" | {ov} |")
    if not any(r.get("judge_correct") is not None for rows in conds.values() for r in rows):
        print("\n(rows not judged yet — cells show token-F1; run with --judge for success rate.)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", action="store_true", help="judge the locomo rows first (DeepSeek)")
    ap.add_argument("--judge-provider", default="deepseek")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--out", default=str(HERE / "results"))
    args = ap.parse_args()
    if args.judge:
        judge_locomo(args.out, judge_cfg(args.judge_provider), args.workers)
    report(args.out)


if __name__ == "__main__":
    main()
