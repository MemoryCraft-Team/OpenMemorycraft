"""Read-only snapshot of every Hindsight bank's fact count and last write time.

Multi-turn (E1) agents keep their memory write tools, so each E1 run can change the banks
that later runs reuse. run_backbone_eq.sh takes a snapshot before and after each
hindsight-e1 cell; diffing two snapshots gives that run's store drift (the drift is
accepted and reported; the pre-DeepSeek state has no backup).

  python hs_bank_snapshot.py http://127.0.0.1:9100 > snap.json
  python hs_bank_snapshot.py --diff before.json after.json
"""
import json
import re
import sys
import time
import urllib.request


def snapshot(base):
    with urllib.request.urlopen(f"{base.rstrip('/')}/v1/default/banks?limit=5000", timeout=120) as r:
        banks = json.load(r)["banks"]
    return {"ts": time.time(), "base": base,
            "banks": {b["bank_id"]: {k: b.get(k) for k in ("fact_count", "last_write_at")}
                      for b in banks}}


def diff(fa, fb):
    a, b = json.load(open(fa))["banks"], json.load(open(fb))["banks"]
    key = lambda v: (v.get("fact_count"), v.get("last_write_at"))   # older snapshots carry more fields
    changed = sorted(k for k in b if k in a and key(b[k]) != key(a[k]))
    net = sum((b[k]["fact_count"] or 0) - (a[k]["fact_count"] or 0) for k in changed)
    idx = sorted({int(m.group(1)) for k in changed if (m := re.search(r"-i(\d+)-", k))})
    print(f"banks {len(a)} -> {len(b)} (new {len(set(b) - set(a))}, gone {len(set(a) - set(b))}); "
          f"changed {len(changed)}, net facts {net:+d}; instances {idx}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--diff"]:
        diff(sys.argv[2], sys.argv[3])
    else:
        json.dump(snapshot(sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:9100"), sys.stdout)
