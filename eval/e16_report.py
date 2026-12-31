#!/usr/bin/env python3
"""E16 (matched tool) checks and summary. Read-only over result files.

  python3 e16_report.py --smoke  OUT_DIR CELL [CELL ...]   # verdict; exit 1 on any FAIL
  python3 e16_report.py --report OUT_DIR CELL [CELL ...]   # per-cell summary

OUT_DIR holds <cell>.jsonl rows and matched_calls/<cell>.jsonl (one line per tool call
the harness served). --e0-dir (default results/eq-e0) holds the single-turn cells whose
per-question injected_chars the tool's result size is compared with.
"""
import argparse
import json
import statistics as st
import sys
from pathlib import Path

ALLOWED = {"search_memory", "session_status"}
E0_FILE = {"mem0-e1m": "mem0", "supermemory-e1m": "supermemory", "memos-e1m": "memos",
           "hindsight-e1m": "hindsight", "memgpt-e1m": "memgpt-e0"}
# OpenRouter list prices of the agent backbone (deepseek-v4-flash), $ per M tokens
PRICE = {"miss": 0.09, "hit": 0.018, "out": 0.18}


def load(fp):
    fp = Path(fp)
    return [json.loads(l) for l in fp.open() if l.strip()] if fp.exists() else []


def med(xs):
    return st.median(xs) if xs else None


def cell_numbers(out, cell, e0_dir):
    rows = load(out / f"{cell}.jsonl")
    calls = load(out / "matched_calls" / f"{cell}.jsonl")
    tr = [r.get("trace") or {} for r in rows]
    ok = [r for r in rows if r.get("ok")]
    offered = [set(t.get("offered_tools") or []) if t.get("offered_tools") is not None else None
               for t in tr]
    other = {}
    for t in tr:
        for k, v in (t.get("other_tool_calls") or {}).items():
            other[k] = other.get(k, 0) + v
    n_tc = sum(t.get("tool_call_count") or 0 for t in tr)
    n_ok = sum(t.get("tool_call_success_count") or 0 for t in tr)
    served = [c for c in calls if not c.get("error")]
    keys = {(r.get("uid"), r.get("qa_id")) for r in rows}
    e0 = [r for r in load(Path(e0_dir) / f"{E0_FILE.get(cell, '')}.jsonl")
          if (r.get("uid"), r.get("qa_id")) in keys and r.get("injected_chars") is not None]
    return {
        "rows": len(rows), "ok": len(ok),
        "f1": 100 * st.mean([r.get("f1") or 0 for r in ok]) if ok else None,
        "offered_bad": sum(1 for o in offered if o is None or not o <= ALLOWED
                           or "search_memory" not in o),
        "offered_all": sorted(set().union(*[o for o in offered if o])) if any(offered) else [],
        "other": other,
        "tool_success": n_ok / n_tc if n_tc else None,
        "retrievals": sum(t.get("retrieval_call_count") or 0 for t in tr),
        "rows_searched": sum(1 for t in tr if (t.get("retrieval_call_count") or 0) > 0),
        "turns": st.mean([t.get("n_turns") or 0 for t in tr]) if tr else None,
        "usd_q": (st.mean([((t.get("tokens_in_cache_miss") or 0) * PRICE["miss"]
                            + (t.get("tokens_in_cache_hit") or 0) * PRICE["hit"]
                            + (t.get("tokens_out") or 0) * PRICE["out"]) / 1e6 for t in tr])
                  if tr else None),
        "calls": len(calls), "call_errors": len(calls) - len(served),
        "unattributed": sum(1 for c in calls if not c.get("session_id")),
        "filed": sum((r.get("matched_recall") or {}).get("calls", 0) for r in rows),
        "items_med": med([c["n_items"] for c in served]),
        "chars_med": med([c["items_chars"] for c in served]),
        "e0_rows": len(e0),
        "e0_chars_med": med([r["injected_chars"] for r in e0]),
        "e0_items_med": med([r.get("injected_items") or 0 for r in e0]),
        "error_examples": [c.get("error") for c in calls if c.get("error")][:2],
    }


def size_ok(n):
    a, b = n["chars_med"], n["e0_chars_med"]
    if a is None or b is None:
        return None
    if a == 0 and b == 0:
        return True
    if a == 0 or b == 0:
        return False
    return 1 / 3 <= a / b <= 3


def smoke(out, cells, e0_dir, want_rows):
    bad = False
    for cell in cells:
        n = cell_numbers(out, cell, e0_dir)
        ts = "—" if n["tool_success"] is None else f"{100 * n['tool_success']:.0f}%"
        checks = [
            (f"rows answered            ({n['ok']} ok of {n['rows']}, want {want_rows})",
             n["rows"] == want_rows and n["ok"] == n["rows"]),
            (f"offered tools            (only search_memory + session_status; seen {n['offered_all']})",
             n["rows"] > 0 and n["offered_bad"] == 0),
            (f"no other tools           (non-memory calls: {n['other'] or 'none'})",
             not any(k != "session_status" for k in n["other"])),
            (f"agent searched           ({n['rows_searched']} of {n['rows']} rows, {n['retrievals']} calls)",
             n["retrievals"] > 0 and n["rows_searched"] >= max(1, n["rows"] - 1)),
            (f"tool success >= 90%      ({ts})",
             (n["tool_success"] or 0) >= 0.9),
            (f"backend answered         ({n['call_errors']} of {n['calls']} served calls failed"
             + (f", e.g. {n['error_examples'][0][:120]!r}" if n["error_examples"] else "") + ")",
             n["calls"] > 0 and n["call_errors"] == 0),
        ]
        warn = []
        if n["unattributed"] or n["filed"] != n["calls"]:
            warn.append(f"{n['unattributed']} calls came without a session id; {n['filed']} of "
                        f"{n['calls']} filed under rows (rows keep the trace's counts either way)")
        if n["calls"] != n["retrievals"]:
            warn.append(f"endpoint served {n['calls']} calls, the traces count {n['retrievals']}")
        s = size_ok(n)
        size = (f"memory per call: median {n['items_med']} items / {n['chars_med']} chars; "
                f"single-turn on the same questions: {n['e0_items_med']} items / "
                f"{n['e0_chars_med']} chars ({n['e0_rows']} rows)")
        if s is not None:
            checks.append((f"same size as single-turn ({size})", s))
        else:
            warn.append(size + " (no single-turn file to compare: set --e0-dir)")
        print(f"\n=== {cell} ===")
        for name, ok in checks:
            bad |= not ok
            print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        for w in warn:
            print(f"  [warn] {w}")
    print("\n" + ("SMOKE FAILED: fix before the full run." if bad else "SMOKE ALL PASS"))
    return 1 if bad else 0


def report(out, cells, e0_dir):
    for cell in cells:
        n = cell_numbers(out, cell, e0_dir)
        if not n["rows"]:
            print(f"  {cell:16s} no rows")
            continue
        flag = "" if (n["tool_success"] or 0) >= 0.9 else "  !! tool success < 90%: out of the main results"
        print(f"  {cell:16s} rows {n['rows']:5d} ok {n['ok']:5d}  F1 {n['f1']:5.1f}  "
              f"tool success {100 * (n['tool_success'] or 0):5.1f}%  "
              f"searches/q {n['retrievals'] / n['rows']:.2f}  no search {n['rows'] - n['rows_searched']}  "
              f"turns {n['turns']:.2f}  $/q {n['usd_q']:.5f}  "
              f"chars/call {n['chars_med']} (single-turn {n['e0_chars_med']})  "
              f"failed calls {n['call_errors']}  unattributed {n['unattributed']}  "
              f"other tools {n['other'] or 'none'}{flag}")


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--smoke", action="store_true")
    g.add_argument("--report", action="store_true")
    ap.add_argument("out")
    ap.add_argument("cells", nargs="+")
    ap.add_argument("--e0-dir", default="results/eq-e0")
    ap.add_argument("--rows", type=int, default=5, help="--smoke: questions per cell")
    a = ap.parse_args()
    if a.smoke:
        sys.exit(smoke(Path(a.out), a.cells, a.e0_dir, a.rows))
    report(Path(a.out), a.cells, a.e0_dir)


if __name__ == "__main__":
    main()
