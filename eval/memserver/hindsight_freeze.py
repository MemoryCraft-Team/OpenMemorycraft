#!/usr/bin/env python3
"""Freeze Hindsight's background consolidation on the E1 banks, so every later cell that
reuses them (Hermes E0/E1, OpenClaw E0 on the shared stores) reads the SAME bank state,
and the server stops spending on banks whose questions are already answered.

Why (21 Nov): consolidation turns raw facts into "observations" in 100-memory rounds that
re-queue themselves. On the big MemoryAgentBench banks it lags by many hours after the
instance is answered (Conflict_Resolution__3: 12,305 memories left = ~13 h), and it was
93% of hostC's LLM input tokens. Left running, a bank's observation layer keeps changing
between the cells that read it.

Mechanism: hindsight-api 1.2.3 resolves `enable_auto_consolidation` per bank (global ->
tenant -> bank). With it false on a bank: retain no longer triggers consolidation, the
maintenance reconcile skips the bank, and a running chain finishes its current round and
does not re-queue ("auto-consolidation is disabled; not re-queuing" in mc0.log). Facts and
the observations already made stay recallable. Undo removes the bank override (--undo).

Which banks: every `bank-mc-hindsight-e1-i<k>-<tag>` EXCEPT the current run's banks of
instances not finished yet (the one E5 is ingesting): freezing that would change E5's
own protocol mid-run. Banks created after this run still consolidate (server default).
Run it again with --all once E5 has finished. Other banks (paper E0 `mc-hindsight-i*`)
are left alone.

    python memserver/hindsight_freeze.py                       # dry run: what would change
    python memserver/hindsight_freeze.py --apply               # freeze answered banks
    python memserver/hindsight_freeze.py --all --apply         # after E5: freeze everything
    python memserver/hindsight_freeze.py --undo --apply        # remove the overrides
"""
import argparse
import collections
import json
import re
import sys
import urllib.error
import urllib.request

BANK_RE = re.compile(r"^bank-mc-hindsight-e1-i(\d+)-(r[0-9a-f]+)$")
KEY = "enable_auto_consolidation"


def call(base, method, path, body=None, timeout=60):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(base.rstrip("/") + path, data=data, method=method,
                                 headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def list_banks(base):
    ids, off = [], 0
    while True:
        d = call(base, "GET", f"/v1/default/banks?limit=100&offset={off}")
        ids += [b["bank_id"] for b in d.get("banks", [])]
        off += 100
        if off >= d.get("total", 0) or not d.get("banks"):
            return ids


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", default="http://127.0.0.1:9100")
    ap.add_argument("--rows", default="results/rev1-e1/hindsight-e1.jsonl")
    ap.add_argument("--sample", default="sample_e1_rev1.jsonl")
    ap.add_argument("--all", action="store_true", help="also the running/unfinished instances")
    ap.add_argument("--undo", action="store_true", help="remove the override (inherit again)")
    ap.add_argument("--apply", action="store_true", help="without it: dry run")
    a = ap.parse_args()

    sample = [json.loads(l) for l in open(a.sample)]
    nqa = [len(s.get("qa") or s.get("qas") or []) for s in sample]
    uid_of = [s.get("uid") or s.get("id") for s in sample]
    rows = [json.loads(l) for l in open(a.rows)]
    done = collections.Counter(r["uid"] for r in rows)
    cur_tag = rows[-1].get("run_tag") if rows else None
    complete = {i for i, u in enumerate(uid_of) if done[u] >= nqa[i]}

    plan, kept, other = [], [], 0
    for b in list_banks(a.base):
        m = BANK_RE.match(b)
        if not m:
            other += 1
            continue
        k, tag = int(m.group(1)), m.group(2)
        running = tag == cur_tag and k not in complete
        if running and not a.all and not a.undo:
            kept.append(b)
        else:
            plan.append(b)
    print(f"current run tag {cur_tag}; {len(complete)}/{len(sample)} instances complete; "
          f"{other} non-E1 banks untouched")
    for b in kept:
        print(f"  keep consolidating (instance still running): {b}")
    verb = "unfreeze" if a.undo else "freeze"
    print(f"{verb} {len(plan)} E1 banks" + ("" if a.apply else "  (dry run: add --apply)"))
    if not a.apply:
        return

    changed = already = failed = 0
    for b in plan:
        path = f"/v1/default/banks/{b}/config"
        try:
            st = call(a.base, "GET", path)
            ov = st.get("overrides") or {}
            if a.undo:
                if KEY not in ov:
                    already += 1
                    continue
                if set(ov) - {KEY}:
                    print(f"  [skip] {b}: has other overrides {sorted(set(ov) - {KEY})}; "
                          f"PATCH {KEY} back by hand")
                    failed += 1
                    continue
                call(a.base, "DELETE", path)
            else:
                if ov.get(KEY) is False:
                    already += 1
                    continue
                st = call(a.base, "PATCH", path, {"updates": {KEY: False}})
                if (st.get("config") or {}).get(KEY) is not False:
                    print(f"  [FAIL] {b}: reads back {KEY}={(st.get('config') or {}).get(KEY)!r}")
                    failed += 1
                    continue
            changed += 1
        except urllib.error.HTTPError as e:
            print(f"  [FAIL] {b}: HTTP {e.code} {e.read()[:200]!r}")
            failed += 1
        except Exception as e:
            print(f"  [FAIL] {b}: {e}")
            failed += 1
    print(f"{verb}: {changed} changed, {already} already so, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
