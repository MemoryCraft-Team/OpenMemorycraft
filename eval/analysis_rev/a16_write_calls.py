"""A16: do the questions on which an agent called a writing tool carry the two main statements on the regime?

Under agent-issued retrieval the agent keeps each memory system's own tools, the writing ones included, and calls one
on a small share of the questions (the column 'write call' of the supplement's loop table; under the second framework
the count includes its built-in note tool). This script leaves those questions out and recomputes
  - the spread between the five systems (highest minus lowest judge accuracy, unweighted over benchmarks) under
    harness-issued and agent-issued retrieval, and its reduction;
  - the regime effect (agent-issued minus harness-issued) of every system.
In each configuration a question is left out of BOTH regimes and ALL five systems when the trace of any of the
configuration's five agent-issued cells records a write call on it (trace field write_call_count).

The check changes the sample; it cannot show that an item written on one question was not returned to a later
question of the same history, since the written items are not followed.

Intervals: 95%, 4,000 resamples of histories within each benchmark, the draws of a1b_stats.py (its helper section is
executed here); each resample selects the highest and the lowest system again, as a11_spread_interaction.py does.

  export MC_BUNDLE_EXTRACT=<root of the results>
  python3 a16_write_calls.py > a16_write_calls.out        (also writes a16_write_calls.json)"""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
_src = open(os.path.join(HERE, "a1b_stats.py"), encoding="utf-8").read()
exec(_src[:_src.index('\nOUT = {"meta"')])            # cell(), L(), ok, VAL, diff(), KEYS, BEN, SYS, NAME, COLS, UIDS, UIX, BY_UID, BIX, DRAWS_U

CONF = {"oc": "DeepSeek, OpenClaw", "hermes": "DeepSeek, Hermes", "luna": "gpt-5.6-luna, OpenClaw", "hluna": "gpt-5.6-luna, Hermes", "qwen": "Qwen3.8-27B", "gemma": "Gemma-4-26B"}
ORDER = ["oc", "hermes", "luna", "hluna", "qwen", "gemma"]; assert sorted(ORDER) == sorted(COLS)
def wrote(p):
    """The questions of the sample on which the cell's trace records at least one call to a writing tool."""
    R = L(p); return {k for k in KEYS if ((R.get(k) or {}).get("trace") or {}).get("write_call_count") or 0}
def boot_u(p, keys):
    """Unweighted score of a cell on its answered rows among `keys`: (observed, 4,000 resampled values)."""
    R = L(p); v = VAL["judge"]; S = np.zeros(len(UIDS)); N = np.zeros(len(UIDS))
    for u in UIDS:
        x = [v(R[k]) for k in BY_UID[u] if k in keys and ok(R.get(k))]
        if x: S[UIX[u]] = sum(x); N[UIX[u]] = len(x)
    obs = float(np.mean([S[BIX[b]].sum() / N[BIX[b]].sum() for b in BEN])); parts = []
    for b in BEN:
        den = N[DRAWS_U[b]].sum(1); parts.append(np.where(den > 0, S[DRAWS_U[b]].sum(1) / np.maximum(den, 1), np.nan))
    return obs, np.nanmean(np.array(parts), axis=0)
def ci(obs, bs):
    bs = np.sort(bs); return [round(float(obs), 4), round(float(bs[int(.025 * len(bs))]), 4), round(float(bs[int(.975 * len(bs)) - 1]), 4)]
def spread(col, keys):
    H = [boot_u(cell(col, "single", s), keys) for s in SYS]; A = [boot_u(cell(col, "multi", s), keys) for s in SYS]
    sp = lambda X: (max(o for o, _ in X) - min(o for o, _ in X), np.max(np.array([b for _, b in X]), axis=0) - np.min(np.array([b for _, b in X]), axis=0))
    (oh, bh), (oa, ba) = sp(H), sp(A)
    return {"harness": ci(oh, bh), "agent": ci(oa, ba), "reduction": ci(oh - oa, bh - ba)}
u = lambda t: f"{t[0]:.1f} [{t[1]:.1f}, {t[2]:.1f}]"
ALL = set(KEYS); OUT = {}
A11 = os.path.join(HERE, "a11_spread_interaction.json"); A11 = json.load(open(A11))["spread"] if os.path.exists(A11) else None

print("Questions with a write call in an agent-issued cell, and the two statements without them")
for col in ORDER:
    per = {s: wrote(cell(col, "multi", s)) for s in SYS}; out = set().union(*per.values()); kept = ALL - out
    r = {"write_call_questions": {s: len(per[s]) for s in SYS}, "left_out": len(out), "kept": len(kept),
         "kept_per_benchmark": {b: sum(1 for k in kept if SRC[k] == b) for b in BEN},
         "spread_all": spread(col, ALL), "spread_kept": spread(col, kept), "regime_effect_all": {}, "regime_effect_kept": {}}
    for s in SYS:
        for name, ks in (("regime_effect_all", None), ("regime_effect_kept", kept)):
            d = diff(cell(col, "single", s), cell(col, "multi", s), "judge", "u", keys=ks); r[name][s] = [round(x, 4) for x in d[:3]]
    if A11:                                    # the reduction on all questions is the one of a11_spread_interaction.py
        c = A11[col]["change"]; assert [-c[0], -c[2], -c[1]] == r["spread_all"]["reduction"], (col, c, r["spread_all"]["reduction"])
    OUT[col] = r
    print(f"\n{CONF[col]}: " + ", ".join(f"{NAME[s]} {len(per[s])}" for s in SYS) + f"; left out {len(out)}, kept {len(kept)} of {len(ALL)} (" + ", ".join(f"{b} {r['kept_per_benchmark'][b]}" for b in BEN) + ")")
    print(f"   spread, all questions:  harness-issued {u(r['spread_all']['harness'])}  agent-issued {u(r['spread_all']['agent'])}  reduction {u(r['spread_all']['reduction'])}")
    print(f"   spread, questions kept: harness-issued {u(r['spread_kept']['harness'])}  agent-issued {u(r['spread_kept']['agent'])}  reduction {u(r['spread_kept']['reduction'])}")
    print("   regime effect, all questions:  " + "  ".join(f"{NAME[s]} {fmt(r['regime_effect_all'][s])}" for s in SYS))
    print("   regime effect, questions kept: " + "  ".join(f"{NAME[s]} {fmt(r['regime_effect_kept'][s])}" for s in SYS))
narrow = sum(1 for c in ORDER if OUT[c]["spread_kept"]["reduction"][1] > 0)
gain = {s: sum(1 for c in ORDER if OUT[c]["regime_effect_kept"][s][1] > 0) for s in ("mem0", "memgpt")}
print(f"\nOn the questions kept: the interval of the reduction is above zero in {narrow} of {len(ORDER)} configurations; "
      f"Mem0 gains (interval above zero) in {gain['mem0']}, MemGPT in {gain['memgpt']}.")
OUT["summary"] = {"reduction_interval_above_zero": narrow, "mem0_gain_interval_above_zero": gain["mem0"], "memgpt_gain_interval_above_zero": gain["memgpt"], "configurations": len(ORDER)}
json.dump(OUT, open(os.path.join(HERE, "a16_write_calls.json"), "w"), indent=1)
