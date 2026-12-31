"""A1 + A2 numbers, from the results bundle (judged rows, aligned 1,209).
Paired cluster bootstrap: histories (uid) are resampled, not questions; 4,000 resamples, seed 0.
Scores are LLM-judge accuracy (%), question-weighted over the questions both cells answered.
  python3 a1_stats.py > a1_stats.out ; also writes a1_stats.json"""
import json, os, random, collections, itertools, statistics as st
A = os.environ.get("MC_BUNDLE_EXTRACT", os.path.dirname(os.path.abspath(__file__))); E = f"{A}/hostA/rev1/e12"; R1 = f"{A}/hostA/rev1"; RES = f"{A}/hostA/results"
def fopen(p):                                  # plain file, or its .gz (the released results are compressed)
    import gzip
    return open(p, encoding="utf-8") if os.path.exists(p) else gzip.open(p + ".gz", "rt", encoding="utf-8")
def rows(p): return {(r["uid"], r["qa_id"]): r for r in (json.loads(l) for l in fopen(p) if l.strip())}
KEYS = sorted(rows(f"{E}/eq-e0/mem0.jsonl")); assert len(KEYS) == 1209
BASE = rows(f"{E}/eq-e0/mem0.jsonl"); SRC = {k: BASE[k]["source"] for k in KEYS}; QT = {k: BASE[k].get("question_type") for k in KEYS}
SYS = ["mem0", "supermemory", "memos", "hindsight", "memgpt"]
NAME = {"mem0": "Mem0", "supermemory": "Supermemory", "memos": "MemOS", "hindsight": "Hindsight", "memgpt": "MemGPT"}
# the main backbone under Hermes: "hermes" is the grid at reasoning effort high (see a1b_stats.py); MC_HERMES_DS=nov
# makes November's grid the reported one
_HD = [d for d in os.environ.get("MC_DS_HIGH", "").split(os.pathsep) if d] or [f"{R1}/e17/eq-hermes-bb-deepseek-v4-flash-high{x}" for x in ("", "-rest", "-rest2")]
def _has(p): return os.path.exists(p) or os.path.exists(p + ".gz")
def hds_file(name):
    for d in _HD:
        if _has(f"{d}/{name}.jsonl"): return f"{d}/{name}.jsonl"
    return f"{_HD[0]}/{name}.jsonl"
HDS_ALL = all(_has(hds_file(n)) for n in ["baseline-fullcontext", "baseline-nohistory", "memgpt-e0", "mem0", "hindsight", "supermemory", "memos"] + [f"{s}-e1" for s in SYS])
HERMES_DS = os.environ.get("MC_HERMES_DS") or "high"
assert HERMES_DS in ("nov", "high") and (HERMES_DS == "nov" or HDS_ALL)
def cell(col, regime, s):
    f1 = {"memgpt": "memgpt-e0"}.get(s, s); fm = f"{s}-e1"
    if col == "hermes" and HERMES_DS == "high": return hds_file(f1 if regime == "single" else fm)
    if col == "oc":
        if regime == "single": return f"{E}/eq-e0/{f1}.jsonl"
        return {"mem0": f"{R1}/e1guard/mem0-e1.jsonl", "supermemory": f"{E}/eq-e1/supermemory-e1.jsonl", "hindsight": f"{E}/eq-e1/hindsight-e1.jsonl",
                "memos": f"{E}/rev1-e1/memos-e1.jsonl", "memgpt": f"{E}/rev1-e1/memgpt-e1.jsonl"}[s]
    if col == "hermes":
        if s == "mem0": return f"{R1}/hermesguard/{'st/mem0' if regime == 'single' else 'mt/mem0-e1'}.jsonl"
        return f"{E}/eq-hermes/{f1 if regime == 'single' else fm}.jsonl"
    m = {"luna": "gpt-5.6-luna", "qwen": "qwen3.8-27b", "gemma": "gemma-4-26b-a4b-it"}[col]
    if s == "mem0" and regime == "single": return f"{RES}/eq-bbfresh-{m}/mem0.jsonl"
    return f"{E}/eq-bb-{m}/{f1 if regime == 'single' else fm}.jsonl"
def base(col, which):
    if col == "hermes" and HERMES_DS == "high": return hds_file(f"baseline-{which}")
    d = {"oc": "rev1-e0", "hermes": "eq-hermes", "luna": "eq-bb-gpt-5.6-luna", "qwen": "eq-bb-qwen3.8-27b", "gemma": "eq-bb-gemma-4-26b-a4b-it"}[col]
    return f"{E}/{d}/baseline-{which}.jsonl"
_cache = {}
def L(p):
    if p not in _cache: _cache[p] = rows(p)
    return _cache[p]
ok = lambda r: bool(r) and r.get("ok") and r.get("judge_correct") is not None
c = lambda r: 1.0 if r["judge_correct"] else 0.0
BY_UID = collections.defaultdict(list)
for k in KEYS: BY_UID[k[0]].append(k)
UIDS = sorted(BY_UID)
random.seed(0)
DRAWS = [[random.choice(UIDS) for _ in UIDS] for _ in range(4000)]
def acc(p, keys=KEYS):
    R = L(p); v = [c(R[k]) for k in keys if ok(R.get(k))]; return 100 * sum(v) / len(v)
def diff(pa, pb, keys=None):
    """mean(b) - mean(a) on questions both answered, with a cluster-bootstrap 95% interval."""
    Ra, Rb = L(pa), L(pb); ks = set(keys) if keys is not None else None
    per = {}                                   # uid -> (sum_diff, n)
    for u in UIDS:
        d = [c(Rb[k]) - c(Ra[k]) for k in BY_UID[u] if (ks is None or k in ks) and ok(Ra.get(k)) and ok(Rb.get(k))]
        if d: per[u] = (sum(d), len(d))
    tot = sum(v[0] for v in per.values()); n = sum(v[1] for v in per.values()); obs = 100 * tot / n
    bs = []
    for dr in DRAWS:
        s = m = 0
        for u in dr:
            v = per.get(u)
            if v: s += v[0]; m += v[1]
        if m: bs.append(100 * s / m)
    bs.sort(); return obs, bs[int(.025 * len(bs))], bs[int(.975 * len(bs)) - 1], n
fmt = lambda t: f"{t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}]"
hu = lambda x: str(int(round(x, 6) + 0.5))     # a percentage as an integer; an exact half goes up (62.5 -> 63), not to the even digit
tie = lambda t: t[1] <= 0 <= t[2]
OUT = {}
print("== A. accuracy per cell (question-weighted, answered rows)")
COLS = ["oc", "hermes", "luna", "qwen", "gemma"]
ACC = {}
for col in COLS:
    for reg in ("single", "multi"):
        for s in SYS: ACC[(col, reg, s)] = acc(cell(col, reg, s))
    ACC[(col, "single", "fullctx")] = acc(base(col, "fullcontext")); ACC[(col, "single", "nohist")] = acc(base(col, "nohistory"))
    print(f"  {col:6s} single: " + "  ".join(f"{NAME[s]} {ACC[(col,'single',s)]:.1f}" for s in SYS) + f" | full {ACC[(col,'single','fullctx')]:.1f} floor {ACC[(col,'single','nohist')]:.1f}")
    print(f"  {col:6s} multi : " + "  ".join(f"{NAME[s]} {ACC[(col,'multi',s)]:.1f}" for s in SYS))
print("\n== B. regime effect (multi - single) per system and column")
REG = {}
for col in COLS:
    for s in SYS:
        REG[(col, s)] = diff(cell(col, "single", s), cell(col, "multi", s))
    print(f"  {col:6s} " + "  ".join(f"{NAME[s]} {fmt(REG[(col, s)])}{'~' if tie(REG[(col, s)]) else ''}" for s in SYS))
print("   (~ = interval includes 0)")
def kendall(a, b):
    n = len(a); s = 0
    for i, j in itertools.combinations(range(n), 2):
        x = (a[i] - a[j]) * (b[i] - b[j]); s += (x > 0) - (x < 0)
    return s / (n * (n - 1) / 2)
print("\n== C. order of the five systems")
for col in COLS:
    so = sorted(SYS, key=lambda s: -ACC[(col, "single", s)]); mo = sorted(SYS, key=lambda s: -ACC[(col, "multi", s)])
    tau = kendall([ACC[(col, "single", s)] for s in SYS], [ACC[(col, "multi", s)] for s in SYS])
    print(f"  {col:6s} single: {' > '.join(NAME[s] for s in so)} | multi: {' > '.join(NAME[s] for s in mo)} | tau {tau:+.2f}")
ref = [ACC[("oc", "single", s)] for s in SYS]
print("  tau of each single-turn order with DeepSeek OpenClaw's:", {col: round(kendall(ref, [ACC[(col, 'single', s)] for s in SYS]), 2) for col in COLS})
print("\n== D. adjacent pairs in each order: which are ties (interval of the difference includes 0)")
TIES = {}
for col in COLS:
    for reg in ("single", "multi"):
        o = sorted(SYS, key=lambda s: -ACC[(col, reg, s)]); parts = []
        for a, b in zip(o, o[1:]):
            d = diff(cell(col, reg, b), cell(col, reg, a)); parts.append(f"{NAME[a]} vs {NAME[b]} {fmt(d)}{' TIE' if tie(d) else ''}")
            TIES[(col, reg, a, b)] = d
        print(f"  {col:6s} {reg:6s} " + "; ".join(parts))
print("  DeepSeek OpenClaw multi, best of top four vs fourth:", fmt(diff(cell("oc", "multi", "supermemory"), cell("oc", "multi", "memgpt"))))
print("  DeepSeek OpenClaw single, Mem0 vs MemGPT:", fmt(diff(cell("oc", "single", "memgpt"), cell("oc", "single", "mem0"))))
print("\n== E. frameworks (DeepSeek): Hermes - OpenClaw")
for reg in ("single", "multi"):
    print(f"  {reg:6s} " + "  ".join(f"{NAME[s]} {fmt(diff(cell('oc', reg, s), cell('hermes', reg, s)))}" for s in SYS))
print("  floor (no history):", fmt(diff(base("oc", "nohistory"), base("hermes", "nohistory"))), " full context:", fmt(diff(base("oc", "fullcontext"), base("hermes", "fullcontext"))))
print("\n== F. gain over no history, range over the 5 systems")
for col in COLS:
    for reg in ("single", "multi"):
        g = [diff(base(col, "nohistory"), cell(col, reg, s)) for s in SYS]
        print(f"  {col:6s} {reg:6s} min {min(x[0] for x in g):+.1f} max {max(x[0] for x in g):+.1f}; lowest lower bound {min(x[1] for x in g):+.1f}")
print("\n== G. full context vs each system, per benchmark (DeepSeek OpenClaw single-turn; system - full context)")
BEN = ["ama_bench", "locomo", "longmemeval", "membench", "memoryagentbench"]
for b in BEN:
    ks = [k for k in KEYS if SRC[k] == b]
    print(f"  {b:17s} full {acc(base('oc','fullcontext'), ks):5.1f} floor {acc(base('oc','nohistory'), ks):5.1f} | " + "  ".join(f"{NAME[s]} {acc(cell('oc','single',s), ks):.1f} ({fmt(diff(base('oc','fullcontext'), cell('oc','single',s), ks))})" for s in SYS))
ks = [k for k in KEYS if SRC[k] == "memoryagentbench"]
for col in ("luna", "qwen", "gemma", "hermes"):
    print(f"  MAB {col:6s} full {acc(base(col,'fullcontext'), ks):5.1f} floor {acc(base(col,'nohistory'), ks):5.1f} | " + "  ".join(f"{NAME[s]} {acc(cell(col,'single',s), ks):.1f}/{acc(cell(col,'multi',s), ks):.1f}" for s in SYS))
print("\n== H. regime effect per benchmark (DeepSeek OpenClaw)")
for b in BEN:
    ks = [k for k in KEYS if SRC[k] == b]
    print(f"  {b:17s} " + "  ".join(f"{NAME[s]} {fmt(diff(cell('oc','single',s), cell('oc','multi',s), ks))}" for s in SYS))
print("\n== I. A2: by question type (DeepSeek OpenClaw): single / multi accuracy per system, and the mean regime effect over the five systems")
GROUPS = collections.OrderedDict()
for b in BEN:
    for t in sorted({QT[k] for k in KEYS if SRC[k] == b}):
        GROUPS[(b, t)] = [k for k in KEYS if SRC[k] == b and QT[k] == t]
A2 = {}
for (b, t), ks in GROUPS.items():
    if len(ks) < 9: continue
    cells = []; effs = []
    for s in SYS:
        a1 = acc(cell("oc", "single", s), ks); a2 = acc(cell("oc", "multi", s), ks); cells.append(f"{hu(a1)}/{hu(a2)}"); effs.append(a2 - a1)
    fc = acc(base("oc", "fullcontext"), ks)
    A2[f"{b}|{t}"] = {"n": len(ks), "full": round(fc, 1), "mean_effect": round(st.mean(effs), 1)}
    print(f"  {b:17s} {t:24s} n={len(ks):3d} full {fc:5.1f} | " + "  ".join(f"{NAME[s]} {x}" for s, x in zip(SYS, cells)) + f" | mean effect {st.mean(effs):+.1f}")
def pooled(types):
    ks = [k for k in KEYS if (SRC[k], QT[k]) in types]
    effs = [diff(cell("oc", "single", s), cell("oc", "multi", s), ks) for s in SYS]
    return len(ks), effs
for label, types in [("single-hop (LoCoMo, LongMemEval, MemBench)", {("locomo", "single_hop"), ("longmemeval", "single_hop"), ("membench", "single_hop")}),
                     ("multi-hop (LoCoMo, LongMemEval, MemBench)", {("locomo", "multi_hop"), ("longmemeval", "multi_hop"), ("membench", "multi_hop")}),
                     ("temporal (LoCoMo, LongMemEval)", {("locomo", "temporal"), ("longmemeval", "temporal")}),
                     ("knowledge update (LongMemEval, MemBench)", {("longmemeval", "knowledge_update"), ("membench", "knowledge_update")})]:
    n, effs = pooled(types)
    ks = [k for k in KEYS if (SRC[k], QT[k]) in types]
    print(f"  POOLED {label} n={n}: " + "  ".join(f"{NAME[s]} {hu(acc(cell('oc','single',s), ks))}->{hu(acc(cell('oc','multi',s), ks))} {fmt(e)}" for s, e in zip(SYS, effs)) + f" | full {hu(acc(base('oc','fullcontext'), ks))}")
print("\n== J. controls")
print("  E16 matched tool - native multi-turn:", "  ".join(f"{NAME[s]} {fmt(diff(cell('oc','multi',s), (f'{R1}/e16guard/mem0-e1m.jsonl' if s == 'mem0' else f'{E}/eq-e1m/{s}-e1m.jsonl')))}" for s in SYS))
e16 = {s: acc(f"{R1}/e16guard/mem0-e1m.jsonl" if s == "mem0" else f"{E}/eq-e1m/{s}-e1m.jsonl") for s in SYS}
print("  E16 accuracies:", {NAME[s]: round(v, 1) for s, v in e16.items()}, "| tau with native multi order:", round(kendall([ACC[('oc','multi',s)] for s in SYS], [e16[s] for s in SYS]), 2))
K8 = sorted(rows(f"{R1}/e8guard/st/mem0.jsonl"))
print("  E8 nomic - default, single:", fmt(diff(cell("oc", "single", "mem0"), f"{R1}/e8guard/st/mem0.jsonl", K8)), " multi:", fmt(diff(cell("oc", "multi", "mem0"), f"{R1}/e8guard/mt/mem0-e1.jsonl", K8)), f"(n={len(K8)})")
print("  E8 regime effect, default:", fmt(diff(cell("oc", "single", "mem0"), cell("oc", "multi", "mem0"), K8)), " nomic:", fmt(diff(f"{R1}/e8guard/st/mem0.jsonl", f"{R1}/e8guard/mt/mem0-e1.jsonl", K8)))
O = rows(f"{R1}/e7/oracle-evidence.jsonl")
print("  oracle rows on the aligned 1,209:", sum(1 for k in KEYS if k in O))
json.dump({"acc": {"|".join(k): round(v, 2) for k, v in ACC.items()}, "regime": {"|".join(k): [round(x, 2) for x in v[:3]] for k, v in REG.items()}, "a2": A2}, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "a1_stats.json"), "w"), indent=1)
