#!/usr/bin/env python3
"""Re-run only the AGENT-FAIL rows of a finished condition and merge them back.

Why: some `baseline-fullcontext` rows fail with openclaw's `cli_budget` /
"Already compacted" error — the (already truncated) history is still too big for
DeepSeek's context budget and openclaw can't compact a single huge message. The
fix is to re-truncate harder (a smaller --char-budget) so the prompt fits and
produces a (truncated) answer instead of a hard failure.

This:
  1) reads results/<cond>.jsonl, finds rows with ok == false,
  2) builds a sub-sample of just those instances,
  3) re-runs the harness on that subset into a temp dir (smaller --char-budget),
  4) rewrites results/<cond>.jsonl, replacing ONLY the previously-failed qa_ids
     with the fresh rows (good rows are left untouched).

Run it AFTER the main run for that condition has finished (the harness writes
results/<cond>.jsonl live; don't retry while it's still being written).

  python retry_failures.py --cond baseline-fullcontext --char-budget 60000 --workers 16
  # then re-judge everything:
  python harness.py --rejudge --judge-provider deepseek --workers 32 --summary-name result_all.md
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", default="baseline-fullcontext", help="condition file to repair")
    ap.add_argument("--sample", default=str(HERE / "sample.jsonl"))
    ap.add_argument("--out", default=str(HERE / "results"))
    ap.add_argument("--char-budget", type=int, default=60_000,
                    help="smaller history cap for the retry (default 60k; lower to 40k if some still fail)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--agent", default="mc-eval")
    ap.add_argument("--agent-model", default="deepseek/deepseek-chat")
    ap.add_argument("--dry-run", action="store_true", help="just report what would be retried")
    args = ap.parse_args()

    res_fp = Path(args.out) / f"{args.cond}.jsonl"
    if not res_fp.exists():
        sys.exit(f"no results file: {res_fp}")
    rows = [json.loads(l) for l in res_fp.open()]
    failed_qa = {r["qa_id"] for r in rows if not r.get("ok", True)}
    failed_uids = {r["uid"] for r in rows if not r.get("ok", True)}
    print(f"{res_fp.name}: {len(rows)} rows, {len(failed_qa)} failed QA across {len(failed_uids)} instances")
    if not failed_qa:
        print("nothing to retry.")
        return

    # 1) sub-sample of the failed instances
    subset = [l for l in Path(args.sample).open() if json.loads(l)["uid"] in failed_uids]
    print(f"re-running {len(subset)} instances with --char-budget {args.char_budget}")
    if args.dry_run:
        print("dry-run: not executing.")
        return

    tmp = Path(tempfile.mkdtemp(prefix="retry_"))
    sub_fp = tmp / "subset.jsonl"
    sub_fp.write_text("".join(subset))

    # 2) re-run the harness on just those instances (no judge; rejudge later)
    cmd = [sys.executable, str(HERE / "harness.py"),
           "--conditions", args.cond, "--sample", str(sub_fp),
           "--all-qa", "--workers", str(args.workers), "--no-judge",
           "--char-budget", str(args.char_budget), "--timeout", str(args.timeout),
           "--agent", args.agent, "--agent-model", args.agent_model,
           "--out", str(tmp)]
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True)

    # 3) index fresh rows by qa_id, then merge back (replace only failed qa_ids)
    fresh = {json.loads(l)["qa_id"]: json.loads(l)
             for l in (tmp / f"{args.cond}.jsonl").open()}
    fixed = still = 0
    merged = []
    for r in rows:
        if r["qa_id"] in failed_qa and r["qa_id"] in fresh:
            nr = fresh[r["qa_id"]]
            merged.append(nr)
            if nr.get("ok", True):
                fixed += 1
            else:
                still += 1
        else:
            merged.append(r)
    with res_fp.open("w") as f:
        for r in merged:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"merged into {res_fp.name}: {fixed} now OK, {still} still failing "
          f"(lower --char-budget and re-run if >0)")


if __name__ == "__main__":
    main()
