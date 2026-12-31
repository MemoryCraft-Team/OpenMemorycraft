#!/usr/bin/env python3
"""Mark instances whose INGEST partially failed (HTTP 500 etc.) as ok=False in
results/<cond>.jsonl, so rerun_failures.sh / --resume re-runs them.

Why: ingest is per-instance; a failed session => incomplete memory => degraded
recall, but the harness still writes the QA rows as ok=True (the agent answered).
Those rows therefore look fine to --resume. This scans the run log for
"ingest failed for session <id>", maps each session to its instance (uid) via
sample.jsonl, and flips that instance's rows to ok=False.

  python mark_ingest_failures.py <condition> [logfile ...]
  # default logfile: logs/<condition>-run.log  (also try logs/<condition>-rerun.log)
then:
  bash rerun_failures.sh <condition>      # re-ingests + re-answers the marked instances
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main(argv):
    if not argv:
        sys.exit("usage: mark_ingest_failures.py <condition> [logfile ...]")
    cond = argv[0]
    logs = argv[1:] or [f"logs/{cond}-run.log", f"logs/{cond}-rerun.log"]
    res = HERE / "results" / f"{cond}.jsonl"
    sample = HERE / "sample.jsonl"
    if not res.exists():
        sys.exit(f"no {res}")

    # 1) failed session ids from the log(s)
    failed_sessions = set()
    pat = re.compile(r"ingest failed for session (\S+?):")
    for lg in logs:
        p = HERE / lg if not Path(lg).is_absolute() else Path(lg)
        if p.exists():
            failed_sessions |= set(pat.findall(p.read_text(errors="ignore")))
    print(f"failed-ingest sessions found: {len(failed_sessions)}")
    if not failed_sessions:
        print("nothing to mark (no 'ingest failed for session' lines in the log).")
        return

    # 2) session_id -> uid
    sess2uid = {}
    for line in sample.open():
        r = json.loads(line)
        for s in r["sessions"]:
            sess2uid[s["session_id"]] = r["uid"]
    failed_uids = {sess2uid[s] for s in failed_sessions if s in sess2uid}
    unmapped = [s for s in failed_sessions if s not in sess2uid]
    print(f"-> {len(failed_uids)} instances affected"
          + (f" ({len(unmapped)} sessions not found in sample — ignored)" if unmapped else ""))

    # 3) flip those instances' rows to ok=False
    rows = [json.loads(l) for l in res.open()]
    n = 0
    for r in rows:
        if r["uid"] in failed_uids and r.get("ok", True):
            r["ok"] = False
            r["error"] = "ingest failed (rerun)"
            n += 1
    with res.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"marked {n} rows ok=False in {res.name}")
    print(f"now run:  bash rerun_failures.sh {cond}")


if __name__ == "__main__":
    main(sys.argv[1:])
