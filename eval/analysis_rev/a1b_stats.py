"""A1b: the paper's numbers under both aggregations and both metrics (the headline is the unweighted mean).

  MC_BUNDLE_EXTRACT=<root> python3 a1b_stats.py > a1b_stats.out        # also writes a1b_stats.json

<root> is the extracted results bundle (hostA/...) or the public results folder (hostA/...).

Metrics: LLM-judge accuracy and token F1, both x100, on answered rows of the 1,209 questions.
Aggregations:
  u  unweighted mean over the five benchmarks (the paper's headline);
  w  question-weighted over the 1,209 (supplement; what a1_stats.py prints).
Intervals: 95% paired cluster bootstrap over histories, 4,000 resamples, seed 0.
  w: histories resampled from all 308 (the same draws as a1_stats.py, so its numbers are reproduced);
  u: histories resampled within each benchmark, the per-benchmark mean differences then averaged.
A difference whose interval includes 0 is a tie."""
import collections, gzip, itertools, json, os, random
import numpy as np
A = os.environ.get("MC_BUNDLE_EXTRACT", os.path.dirname(os.path.abspath(__file__)))
H = "hostA" if os.path.isdir(f"{A}/hostA") else "hostA"
E, R1, RES = f"{A}/{H}/rev1/e12", f"{A}/{H}/rev1", f"{A}/{H}/results"
def fopen(p): return open(p, encoding="utf-8") if os.path.exists(p) else gzip.open(p + ".gz", "rt", encoding="utf-8")
def rows(p): return {(r["uid"], r["qa_id"]): r for r in (json.loads(l) for l in fopen(p) if l.strip())}
BASE = rows(f"{E}/eq-e0/mem0.jsonl"); KEYS = sorted(BASE); assert len(KEYS) == 1209
SRC = {k: BASE[k]["source"] for k in KEYS}; QT = {k: BASE[k].get("question_type") for k in KEYS}
BEN = ["ama_bench", "locomo", "longmemeval", "membench", "memoryagentbench"]
SYS = ["mem0", "supermemory", "memos", "hindsight", "memgpt"]
NAME = {"mem0": "Mem0", "supermemory": "Supermemory", "memos": "MemOS", "hindsight": "Hindsight", "memgpt": "MemGPT"}
COLS = ["oc", "hermes", "luna", "qwen", "gemma", "hluna"]     # hluna: gpt-5.6-luna under Hermes at reasoning effort high (E17)
E17 = f"{R1}/e17/eq-hermes-bb-gpt-5.6-luna-high"; E17_FIRST = f"{R1}/e17/eq-hermes-bb-gpt-5.6-luna"    # the same twelve cells at Hermes's default effort
# The main backbone under Hermes exists twice: the November grid, which Hermes ran at its default reasoning effort
# ("hnov"), and the same twelve cells run again at reasoning effort high, OpenClaw's setting ("hds", 27-29 Dec; three
# folders on the host). The column "hermes" is the reported one: the grid at high (equal effort under both frameworks),
# with November's grid as its control. MC_HERMES_DS=nov makes November's grid the reported column instead;
# MC_DS_HIGH names other folders (separated like PATH), for a test.
_HD = [d for d in os.environ.get("MC_DS_HIGH", "").split(os.pathsep) if d] or [f"{R1}/e17/eq-hermes-bb-deepseek-v4-flash-high{x}" for x in ("", "-rest", "-rest2")]
def _has(p): return os.path.exists(p) or os.path.exists(p + ".gz")
def hds_file(name):
    for d in _HD:
        if _has(f"{d}/{name}.jsonl"): return f"{d}/{name}.jsonl"
    return f"{_HD[0]}/{name}.jsonl"
HDS_NAMES = ["baseline-fullcontext", "baseline-nohistory", "memgpt-e0", "mem0", "hindsight", "supermemory", "memos"] + [f"{s}-e1" for s in SYS]
HDS_ALL = all(_has(hds_file(n)) for n in HDS_NAMES)
HERMES_DS = os.environ.get("MC_HERMES_DS") or "high"
assert HERMES_DS in ("nov", "high") and (HERMES_DS == "nov" or HDS_ALL), "MC_HERMES_DS=high needs all twelve cells at high; missing: " + ", ".join(n for n in HDS_NAMES if not _has(hds_file(n)))
def cell(col, regime, s):
    f1 = {"memgpt": "memgpt-e0"}.get(s, s); fm = f"{s}-e1"
    if col == "hermes": col = "hds" if HERMES_DS == "high" else "hnov"
    if col == "oc":
        if regime == "single": return f"{E}/eq-e0/{f1}.jsonl"
        return {"mem0": f"{R1}/e1guard/mem0-e1.jsonl", "supermemory": f"{E}/eq-e1/supermemory-e1.jsonl", "hindsight": f"{E}/eq-e1/hindsight-e1.jsonl",
                "memos": f"{E}/rev1-e1/memos-e1.jsonl", "memgpt": f"{E}/rev1-e1/memgpt-e1.jsonl"}[s]
    if col == "hnov":
        if s == "mem0": return f"{R1}/hermesguard/{'st/mem0' if regime == 'single' else 'mt/mem0-e1'}.jsonl"
        return f"{E}/eq-hermes/{f1 if regime == 'single' else fm}.jsonl"
    if col == "hds": return hds_file(f1 if regime == "single" else fm)
    if col in ("hluna", "hluna0"): return f"{E17 if col == 'hluna' else E17_FIRST}/{f1 if regime == 'single' else fm}.jsonl"
    m = {"luna": "gpt-5.6-luna", "qwen": "qwen3.8-27b", "gemma": "gemma-4-26b-a4b-it"}[col]
    if s == "mem0" and regime == "single": return f"{RES}/eq-bbfresh-{m}/mem0.jsonl"
    return f"{E}/eq-bb-{m}/{f1 if regime == 'single' else fm}.jsonl"
def base(col, which):
    if col == "hermes": col = "hds" if HERMES_DS == "high" else "hnov"
    if col == "hds": return hds_file(f"baseline-{which}")
    if col in ("hluna", "hluna0"): return f"{E17 if col == 'hluna' else E17_FIRST}/baseline-{which}.jsonl"
    d = {"oc": "rev1-e0", "hnov": "eq-hermes", "luna": "eq-bb-gpt-5.6-luna", "qwen": "eq-bb-qwen3.8-27b", "gemma": "eq-bb-gemma-4-26b-a4b-it"}[col]
    return f"{E}/{d}/baseline-{which}.jsonl"
def e16(s): return f"{R1}/e16guard/mem0-e1m.jsonl" if s == "mem0" else f"{E}/eq-e1m/{s}-e1m.jsonl"
_c = {}
def L(p):
    if p not in _c: _c[p] = rows(p)
    return _c[p]
ok = lambda r: bool(r) and r.get("ok") and r.get("judge_correct") is not None
VAL = {"judge": lambda r: 100.0 if r["judge_correct"] else 0.0, "f1": lambda r: 100.0 * (r.get("f1") or 0.0)}
BY_UID = collections.defaultdict(list)
for k in KEYS: BY_UID[k[0]].append(k)
UIDS = sorted(BY_UID); UIX = {u: i for i, u in enumerate(UIDS)}; UBEN = [SRC[BY_UID[u][0]] for u in UIDS]
random.seed(0)                                   # the draws of a1_stats.py
DRAWS_W = np.array([[UIX[random.choice(UIDS)] for _ in UIDS] for _ in range(4000)])
rs = np.random.RandomState(0); BIX = {b: np.array([i for i, x in enumerate(UBEN) if x == b]) for b in BEN}
DRAWS_U = {b: BIX[b][rs.randint(0, len(BIX[b]), size=(4000, len(BIX[b])))] for b in BEN}

def score(p, metric="judge", agg="u", keys=KEYS):
    R = L(p); v = VAL[metric]
    if agg == "w":
        x = [v(R[k]) for k in keys if ok(R.get(k))]; return sum(x) / len(x)
    per = []
    for b in BEN:
        x = [v(R[k]) for k in keys if SRC[k] == b and ok(R.get(k))]
        if x: per.append(sum(x) / len(x))
    return sum(per) / len(per)
def bench(p, b, metric="judge"):
    R = L(p); x = [VAL[metric](R[k]) for k in KEYS if SRC[k] == b and ok(R.get(k))]; return sum(x) / len(x)
def nok(p): R = L(p); return sum(1 for k in KEYS if ok(R.get(k)))

def diff(pa, pb, metric="judge", agg="u", keys=None):
    """mean(b) - mean(a) on the questions both answered; (estimate, lo, hi, n)."""
    Ra, Rb = L(pa), L(pb); v = VAL[metric]; ks = set(keys) if keys is not None else None
    S = np.zeros(len(UIDS)); N = np.zeros(len(UIDS))
    for u in UIDS:
        d = [v(Rb[k]) - v(Ra[k]) for k in BY_UID[u] if (ks is None or k in ks) and ok(Ra.get(k)) and ok(Rb.get(k))]
        if d: S[UIX[u]] = sum(d); N[UIX[u]] = len(d)
    n = int(N.sum())
    if agg == "w":
        obs = S.sum() / N.sum(); den = N[DRAWS_W].sum(1); bs = S[DRAWS_W].sum(1)[den > 0] / den[den > 0]
    else:
        bens = [b for b in BEN if N[BIX[b]].sum() > 0]
        obs = np.mean([S[BIX[b]].sum() / N[BIX[b]].sum() for b in bens])
        parts = []
        for b in bens:
            den = N[DRAWS_U[b]].sum(1); num = S[DRAWS_U[b]].sum(1)
            parts.append(np.where(den > 0, num / np.maximum(den, 1), np.nan))
        bs = np.nanmean(np.array(parts), axis=0)
    bs = np.sort(bs); return float(obs), float(bs[int(.025 * len(bs))]), float(bs[int(.975 * len(bs)) - 1]), n
fmt = lambda t: f"{t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}]"
tie = lambda t: t[1] <= 0 <= t[2]
def kendall(a, b):
    s = 0
    for i, j in itertools.combinations(range(len(a)), 2):
        x = (a[i] - a[j]) * (b[i] - b[j]); s += (x > 0) - (x < 0)
    return s / (len(a) * (len(a) - 1) / 2)
r1 = lambda x: round(x, 4)   # four decimals since 25 Dec: tables print one, and rounding twice (2, then 1) put 0.1 off about 36 printed values
OUT = {"meta": {"root_host_dir": H, "n_questions": len(KEYS), "n_histories": len(UIDS), "per_benchmark_n": {b: sum(1 for k in KEYS if SRC[k] == b) for b in BEN},
                "histories_per_benchmark": {b: int(len(BIX[b])) for b in BEN}}}
OUT["meta"]["hermes_main_backbone"] = {"reported": HERMES_DS, "cells_at_high": sum(1 for n in HDS_NAMES if _has(hds_file(n)))}

# ---------------- cells: per benchmark and overall, both metrics, both aggregations
CELLS = {}
def add(cid, p):
    CELLS[cid] = {"n_ok": nok(p), **{f"{m}_{b}": r1(bench(p, b, m)) for m in VAL for b in BEN},
                  **{f"{m}_{a}": r1(score(p, m, a)) for m in VAL for a in ("u", "w")}}
for col in COLS:
    add(f"{col}|single|fullctx", base(col, "fullcontext")); add(f"{col}|single|nohist", base(col, "nohistory"))
    for reg in ("single", "multi"):
        for s in SYS: add(f"{col}|{reg}|{s}", cell(col, reg, s))
for s in SYS: add(f"oc|matched|{s}", e16(s))
OUT["cells"] = CELLS
print("== A. cells: judge (F1); unweighted over benchmarks | question-weighted")
for col in COLS:
    for reg in ("single", "multi"):
        ids = ([f"{col}|single|fullctx", f"{col}|single|nohist"] if reg == "single" else []) + [f"{col}|{reg}|{s}" for s in SYS]
        print(f"  {col:6s} {reg:6s} " + "  ".join(f"{i.split('|')[2]} {CELLS[i]['judge_u']:.1f} ({CELLS[i]['f1_u']:.1f}) | {CELLS[i]['judge_w']:.1f} ({CELLS[i]['f1_w']:.1f})" for i in ids))

# ---------------- regime effect
print("\n== B. regime effect, multi - single: judge and F1, unweighted (u) and question-weighted (w)")
REG = {}
for col in COLS:
    for s in SYS:
        REG[f"{col}|{s}"] = {f"{m}_{a}": [r1(x) for x in diff(cell(col, "single", s), cell(col, "multi", s), m, a)[:3]] for m in VAL for a in ("u", "w")}
    for m in VAL:
        for a in ("u", "w"):
            print(f"  {col:6s} {m:5s} {a}: " + "  ".join(f"{NAME[s]} {fmt(REG[f'{col}|{s}'][f'{m}_{a}'])}{'~' if tie(REG[f'{col}|{s}'][f'{m}_{a}']) else ''}" for s in SYS))
OUT["regime"] = REG
print("\n== B2. regime effect per benchmark (judge / F1), DeepSeek OpenClaw and Hermes")
REGB = {}
for col in ("oc", "hermes"):
    for b in BEN:
        ks = [k for k in KEYS if SRC[k] == b]
        for s in SYS:
            REGB[f"{col}|{b}|{s}"] = {m: [r1(x) for x in diff(cell(col, "single", s), cell(col, "multi", s), m, "w", ks)[:3]] for m in VAL}
        print(f"  {col:6s} {b:17s} " + "  ".join(f"{NAME[s]} {fmt(REGB[f'{col}|{b}|{s}']['judge'])}{'~' if tie(REGB[f'{col}|{b}|{s}']['judge']) else ''}" for s in SYS))
OUT["regime_bench"] = REGB

# ---------------- orders and ties (by the judge)
print("\n== C. order of the five systems by the judge, and tied neighbours")
ORD = {}
for a in ("u", "w"):
    for col in COLS:
        for reg in ("single", "multi"):
            o = sorted(SYS, key=lambda s: -CELLS[f"{col}|{reg}|{s}"][f"judge_{a}"]); prs = []
            for x, y in zip(o, o[1:]):
                d = diff(cell(col, reg, y), cell(col, reg, x), "judge", a); prs.append({"a": x, "b": y, "d": [r1(v) for v in d[:3]], "tie": tie(d)})
            ORD[f"{a}|{col}|{reg}"] = {"order": o, "pairs": prs}
        tau = kendall([CELLS[f"{col}|single|{s}"][f"judge_{a}"] for s in SYS], [CELLS[f"{col}|multi|{s}"][f"judge_{a}"] for s in SYS])
        ORD[f"{a}|{col}|tau"] = round(tau, 2)
        for reg in ("single", "multi"):
            e = ORD[f"{a}|{col}|{reg}"]
            print(f"  {a} {col:6s} {reg:6s} " + " > ".join(NAME[s] for s in e["order"]) + " | " + "; ".join(f"{NAME[p['a']]} vs {NAME[p['b']]} {fmt(p['d'])}{' TIE' if p['tie'] else ''}" for p in e["pairs"]))
        print(f"  {a} {col:6s} tau single vs multi {tau:+.2f}")
    ref = [CELLS[f"oc|single|{s}"][f"judge_{a}"] for s in SYS]
    ORD[f"{a}|tau_single_vs_oc"] = {col: round(kendall(ref, [CELLS[f"{col}|single|{s}"][f"judge_{a}"] for s in SYS]), 2) for col in COLS}
    print(f"  {a} tau of each single-turn order with DeepSeek OpenClaw's:", ORD[f"{a}|tau_single_vs_oc"])
    o = ORD[f"{a}|oc|multi"]["order"]; d = diff(cell("oc", "multi", o[3]), cell("oc", "multi", o[0]), "judge", a)
    ORD[f"{a}|oc|multi|top_vs_fourth"] = [r1(v) for v in d[:3]]; print(f"  {a} DeepSeek OpenClaw multi, first vs fourth ({NAME[o[0]]} vs {NAME[o[3]]}): {fmt(d)}")
OUT["orders"] = ORD

# ---------------- frameworks
print("\n== D. frameworks (DeepSeek): Hermes - OpenClaw")
FW = {}
for a in ("u", "w"):
    for reg in ("single", "multi"):
        for s in SYS: FW[f"{a}|{reg}|{s}"] = {m: [r1(x) for x in diff(cell("oc", reg, s), cell("hermes", reg, s), m, a)[:3]] for m in VAL}
        print(f"  {a} {reg:6s} " + "  ".join(f"{NAME[s]} {fmt(FW[f'{a}|{reg}|{s}']['judge'])}{'~' if tie(FW[f'{a}|{reg}|{s}']['judge']) else ''}" for s in SYS))
    for w in ("nohistory", "fullcontext"):
        FW[f"{a}|{w}"] = [r1(x) for x in diff(base("oc", w), base("hermes", w), "judge", a)[:3]]
    print(f"  {a} no history {fmt(FW[f'{a}|nohistory'])}  full context {fmt(FW[f'{a}|fullcontext'])}")
OUT["frameworks"] = FW

print("\n== D2. frameworks (gpt-5.6-luna, equal reasoning effort): Hermes - OpenClaw")
FWL = {}
for a in ("u", "w"):
    for reg in ("single", "multi"):
        for s in SYS: FWL[f"{a}|{reg}|{s}"] = {m: [r1(x) for x in diff(cell("luna", reg, s), cell("hluna", reg, s), m, a)[:3]] for m in VAL}
        print(f"  {a} {reg:6s} " + "  ".join(f"{NAME[s]} {fmt(FWL[f'{a}|{reg}|{s}']['judge'])}{'~' if tie(FWL[f'{a}|{reg}|{s}']['judge']) else ''}" for s in SYS))
    for w in ("nohistory", "fullcontext"):
        FWL[f"{a}|{w}"] = [r1(x) for x in diff(base("luna", w), base("hluna", w), "judge", a)[:3]]
    print(f"  {a} no history {fmt(FWL[f'{a}|nohistory'])}  full context {fmt(FWL[f'{a}|fullcontext'])}")
OUT["frameworks_luna"] = FWL

print("\n== D3. reasoning effort under Hermes, gpt-5.6-luna: high - the framework's default (first run); and the first run - OpenClaw")
EFF = {}
for a in ("u", "w"):
    for w in ("nohistory", "fullcontext"):
        EFF[f"{a}|{w}"] = [r1(x) for x in diff(base("hluna0", w), base("hluna", w), "judge", a)[:3]]
        EFF[f"{a}|{w}|default_vs_oc"] = [r1(x) for x in diff(base("luna", w), base("hluna0", w), "judge", a)[:3]]
    for reg in ("single", "multi"):
        for s in SYS:
            EFF[f"{a}|{reg}|{s}"] = [r1(x) for x in diff(cell("hluna0", reg, s), cell("hluna", reg, s), "judge", a)[:3]]
            EFF[f"{a}|{reg}|{s}|default_vs_oc"] = [r1(x) for x in diff(cell("luna", reg, s), cell("hluna0", reg, s), "judge", a)[:3]]
        print(f"  {a} {reg:6s} high - default: " + "  ".join(f"{NAME[s]} {fmt(EFF[f'{a}|{reg}|{s}'])}{'~' if tie(EFF[f'{a}|{reg}|{s}']) else ''}" for s in SYS))
        print(f"  {a} {reg:6s} default - OpenClaw: " + "  ".join(f"{NAME[s]} {fmt(EFF[f'{a}|{reg}|{s}|default_vs_oc'])}{'~' if tie(EFF[f'{a}|{reg}|{s}|default_vs_oc']) else ''}" for s in SYS))
    print(f"  {a} no history {fmt(EFF[f'{a}|nohistory'])}  full context {fmt(EFF[f'{a}|fullcontext'])}")
OUT["effort"] = EFF

# D4 and D5 run only once the rows exist: the main backbone under Hermes at reasoning effort high (27-28 Dec) against
# November's grid (the framework's default effort) and against OpenClaw. D4: the agent-issued cells that exist. D5: the
# whole grid, once all twelve cells are there, with the cells and regime effects of the grid that is not "hermes".
DSH = [s for s in SYS if _has(hds_file(f"{s}-e1"))]
if DSH:
    print("\n== D4. reasoning effort under Hermes, main backbone, agent-issued cells run again at high: high - OpenClaw; high - the framework's default (November); default - OpenClaw")
    EFD = {"systems": DSH}
    if HERMES_DS == "nov":
        for s in DSH: add(f"hds|multi|{s}", cell("hds", "multi", s))
    for a in ("u", "w"):
        for s in DSH:
            EFD[f"{a}|{s}|high_vs_oc"] = {m: [r1(x) for x in diff(cell("oc", "multi", s), cell("hds", "multi", s), m, a)[:3]] for m in VAL}
            EFD[f"{a}|{s}|high_vs_default"] = {m: [r1(x) for x in diff(cell("hnov", "multi", s), cell("hds", "multi", s), m, a)[:3]] for m in VAL}
            EFD[f"{a}|{s}|default_vs_oc"] = {m: [r1(x) for x in diff(cell("oc", "multi", s), cell("hnov", "multi", s), m, a)[:3]] for m in VAL}
        for key, lab in (("high_vs_oc", "high - OpenClaw"), ("high_vs_default", "high - default"), ("default_vs_oc", "default - OpenClaw")):
            print(f"  {a} {lab:18s} " + "  ".join(f"{NAME[s]} {fmt(EFD[f'{a}|{s}|{key}']['judge'])}{'~' if tie(EFD[f'{a}|{s}|{key}']['judge']) else ''}" for s in DSH))
    OUT["effort_deepseek"] = EFD
HDS_HAVE = [n for n in HDS_NAMES if _has(hds_file(n))]
if HDS_HAVE:
    print(f"\n== D5. main backbone under Hermes at high, {len(HDS_HAVE)} of {len(HDS_NAMES)} cells: high - the framework's default; default - OpenClaw; high - OpenClaw (judge)")
    OTH = "hnov" if HERMES_DS == "high" else "hds"                    # the grid that is not the column "hermes"
    _hn = lambda reg, s: {"memgpt": "memgpt-e0"}.get(s, s) if reg == "single" else f"{s}-e1"      # the file name of a cell
    _hv = lambda g, n: g != "hds" or n in HDS_HAVE                    # does this cell of grid g exist? (only the grid at high can lack one)
    for w, i in (("fullcontext", "fullctx"), ("nohistory", "nohist")):
        if _hv(OTH, f"baseline-{w}"): add(f"{OTH}|single|{i}", base(OTH, w))
    for reg in ("single", "multi"):
        for s in SYS:
            if _hv(OTH, _hn(reg, s)) and f"{OTH}|{reg}|{s}" not in CELLS: add(f"{OTH}|{reg}|{s}", cell(OTH, reg, s))
    for s in SYS:
        if _hv(OTH, _hn("single", s)) and _hv(OTH, _hn("multi", s)):
            REG[f"{OTH}|{s}"] = {f"{m}_{a}": [r1(x) for x in diff(cell(OTH, "single", s), cell(OTH, "multi", s), m, a)[:3]] for m in VAL for a in ("u", "w")}
    EFM = {"reported": HERMES_DS, "other": OTH, "complete": HDS_ALL, "missing": [n for n in HDS_NAMES if n not in HDS_HAVE]}
    T3 = (("", "hnov", "hds"), ("|default_vs_oc", "oc", "hnov"), ("|high_vs_oc", "oc", "hds"))
    _e = lambda k: (fmt(EFM[k]) + ("~" if tie(EFM[k]) else "")) if k in EFM else "--"
    for a in ("u", "w"):
        for w in ("nohistory", "fullcontext"):
            for suf, x, y in T3:
                if _hv(y, f"baseline-{w}"): EFM[f"{a}|{w}{suf}"] = [r1(v) for v in diff(base(x, w), base(y, w), "judge", a)[:3]]
        for reg in ("single", "multi"):
            for s in SYS:
                for suf, x, y in T3:
                    if _hv(y, _hn(reg, s)): EFM[f"{a}|{reg}|{s}{suf}"] = [r1(v) for v in diff(cell(x, reg, s), cell(y, reg, s), "judge", a)[:3]]
            for suf, lab in (("", "high - default"), ("|default_vs_oc", "default - OpenClaw"), ("|high_vs_oc", "high - OpenClaw")):
                print(f"  {a} {reg:6s} {lab:18s} " + "  ".join(f"{NAME[s]} {_e(f'{a}|{reg}|{s}{suf}')}" for s in SYS))
        for suf, lab in (("", "high - default"), ("|default_vs_oc", "default - OpenClaw"), ("|high_vs_oc", "high - OpenClaw")):
            print(f"  {a} baselines {lab:18s} no history {_e(f'{a}|nohistory{suf}')}  full context {_e(f'{a}|fullcontext{suf}')}")
    OUT["effort_main"] = EFM

# ---------------- gain over no history; full context vs systems
print("\n== E. gain over no history (judge)")
GAIN = {}
for a in ("u", "w"):
    for col in COLS:
        for reg in ("single", "multi"):
            for s in SYS: GAIN[f"{a}|{col}|{reg}|{s}"] = [r1(x) for x in diff(base(col, "nohistory"), cell(col, reg, s), "judge", a)[:3]]
            g = [GAIN[f"{a}|{col}|{reg}|{s}"] for s in SYS]
            print(f"  {a} {col:6s} {reg:6s} " + "  ".join(f"{NAME[s]} {x[0]:+.1f}" for s, x in zip(SYS, g)) + f" | min {min(x[0] for x in g):+.1f} max {max(x[0] for x in g):+.1f}; lowest lower bound {min(x[1] for x in g):+.1f}")
OUT["gain"] = GAIN
print("\n== F. system - full context (judge): overall, and per benchmark for DeepSeek OpenClaw single-turn")
FC = {}
for a in ("u", "w"):
    for col in COLS:
        for reg in ("single", "multi"):
            for s in SYS: FC[f"{a}|{col}|{reg}|{s}"] = [r1(x) for x in diff(base(col, "fullcontext"), cell(col, reg, s), "judge", a)[:3]]
            print(f"  {a} {col:6s} {reg:6s} " + "  ".join(f"{NAME[s]} {fmt(FC[f'{a}|{col}|{reg}|{s}'])}{'~' if tie(FC[f'{a}|{col}|{reg}|{s}']) else ''}" for s in SYS))
for col in COLS:
    for b in BEN:
        ks = [k for k in KEYS if SRC[k] == b]
        for reg in ("single", "multi"):
            for s in SYS: FC[f"bench|{col}|{reg}|{b}|{s}"] = [r1(x) for x in diff(base(col, "fullcontext"), cell(col, reg, s), "judge", "w", ks)[:3]]
        FC[f"bench|{col}|floor_vs_full|{b}"] = [r1(x) for x in diff(base(col, "nohistory"), base(col, "fullcontext"), "judge", "w", ks)[:3]]
        if col == "oc":
            print(f"  oc single {b:17s} " + "  ".join(f"{NAME[s]} {fmt(FC[f'bench|oc|single|{b}|{s}'])}{'~' if tie(FC[f'bench|oc|single|{b}|{s}']) else ''}" for s in SYS) + f" | full - floor {fmt(FC[f'bench|oc|floor_vs_full|{b}'])}")
OUT["vs_full"] = FC

# ---------------- without the time questions (session dates never reach the memory systems)
TEMP = {k for k in KEYS if QT[k] == "temporal" and SRC[k] in ("locomo", "longmemeval")}
NOT_T = [k for k in KEYS if k not in TEMP]
print(f"\n== G. without the {len(TEMP)} time questions (LoCoMo {sum(1 for k in TEMP if SRC[k]=='locomo')}, LongMemEval {sum(1 for k in TEMP if SRC[k]=='longmemeval')}): judge, unweighted; DeepSeek OpenClaw")
NT = {}
for reg in ("single", "multi"):
    ids = ([("fullctx", base("oc", "fullcontext")), ("nohist", base("oc", "nohistory"))] if reg == "single" else []) + [(s, cell("oc", reg, s)) for s in SYS]
    for name, p in ids:
        NT[f"oc|{reg}|{name}"] = {"all_u": r1(score(p, "judge", "u")), "no_time_u": r1(score(p, "judge", "u", NOT_T)), "all_w": r1(score(p, "judge", "w")), "no_time_w": r1(score(p, "judge", "w", NOT_T)),
                                   "locomo": r1(bench(p, "locomo")), "locomo_no_time": r1(score(p, "judge", "w", [k for k in NOT_T if SRC[k] == "locomo"])),
                                   "longmemeval": r1(bench(p, "longmemeval")), "longmemeval_no_time": r1(score(p, "judge", "w", [k for k in NOT_T if SRC[k] == "longmemeval"])),
                                   "time_only": r1(score(p, "judge", "w", sorted(TEMP)))}
    print(f"  {reg:6s} " + "  ".join(f"{n} {NT[f'oc|{reg}|{n}']['all_u']:.1f}->{NT[f'oc|{reg}|{n}']['no_time_u']:.1f} (time only {NT[f'oc|{reg}|{n}']['time_only']:.1f})" for n, _ in ids))
    o1 = sorted(SYS, key=lambda s: -NT[f"oc|{reg}|{s}"]["all_u"]); o2 = sorted(SYS, key=lambda s: -NT[f"oc|{reg}|{s}"]["no_time_u"])
    print(f"         order with: {' > '.join(NAME[s] for s in o1)} | without: {' > '.join(NAME[s] for s in o2)}")
OUT["no_time"] = NT

# ---------------- controls
print("\n== H. controls (judge)")
CT = {}
for a in ("u", "w"):
    for s in SYS: CT[f"e16|{a}|{s}"] = [r1(x) for x in diff(cell("oc", "multi", s), e16(s), "judge", a)[:3]]
    print(f"  {a} matched tool - own tool, multi-turn: " + "  ".join(f"{NAME[s]} {fmt(CT[f'e16|{a}|{s}'])}{'~' if tie(CT[f'e16|{a}|{s}']) else ''}" for s in SYS))
K8 = sorted(rows(f"{R1}/e8guard/st/mem0.jsonl"))
for nm, pa, pb in (("e8|single", cell("oc", "single", "mem0"), f"{R1}/e8guard/st/mem0.jsonl"), ("e8|multi", cell("oc", "multi", "mem0"), f"{R1}/e8guard/mt/mem0-e1.jsonl"),
                   ("e8|regime_default", cell("oc", "single", "mem0"), cell("oc", "multi", "mem0")), ("e8|regime_nomic", f"{R1}/e8guard/st/mem0.jsonl", f"{R1}/e8guard/mt/mem0-e1.jsonl")):
    CT[nm] = {m: [r1(x) for x in diff(pa, pb, m, "w", K8)[:3]] for m in VAL}
print(f"  E8 (n={len(K8)}), nomic - own embedder: single {fmt(CT['e8|single']['judge'])}  multi {fmt(CT['e8|multi']['judge'])}; regime effect own {fmt(CT['e8|regime_default']['judge'])} nomic {fmt(CT['e8|regime_nomic']['judge'])}")
OUT["controls"] = CT
json.dump(OUT, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "a1b_stats.json"), "w"), indent=1)
