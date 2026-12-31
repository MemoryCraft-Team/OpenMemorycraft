"""A11: intervals for three statements that compare differences with each other, each from the same paired bootstrap
over histories as the rest (4,000 resamples, 95%, histories resampled within each benchmark for unweighted figures).

  1. The spread between the five systems (best minus worst, unweighted judge accuracy) under harness-issued and under
     agent-issued retrieval, and the change between the two, for each of the five configurations.
  2. Framework by regime: for each system, how much more the two frameworks differ under agent-issued retrieval than
     under harness-issued retrieval, (Hermes - OpenClaw | agent-issued) - (Hermes - OpenClaw | harness-issued).
  3. Question types (main configuration): the regime effect on multi-hop questions and on knowledge updates minus the
     regime effect on single-hop questions, per system (question-level, as the question-type figure).

The cell-to-file mapping, the loader and the resampling draws are those of a1b_stats.py: its helper section is executed
here, so both scripts resample the same histories.

  export MC_BUNDLE_EXTRACT=<root of the results bundle>
  python3 a11_spread_interaction.py > a11_spread_interaction.out        (also writes a11_spread_interaction.json)"""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
_src = open(os.path.join(HERE, "a1b_stats.py"), encoding="utf-8").read()
exec(_src[:_src.index('\nOUT = {"meta"')])            # cell(), base(), L(), ok, VAL, KEYS, SRC, QT, BEN, SYS, NAME, COLS, UIDS, UIX, BY_UID, BIX, DRAWS_U, DRAWS_W

CONF = {"oc": "DeepSeek, OpenClaw", "hermes": "DeepSeek, Hermes", "luna": "gpt-5.6-luna", "qwen": "Qwen3.8-27B", "gemma": "Gemma-4-26B", "hluna": "gpt-5.6-luna, Hermes"}
def uid_sums(p, keys=None):
    R = L(p); v = VAL["judge"]; S = np.zeros(len(UIDS)); N = np.zeros(len(UIDS))
    for u in UIDS:
        x = [v(R[k]) for k in BY_UID[u] if (keys is None or k in keys) and ok(R.get(k))]
        if x: S[UIX[u]] = sum(x); N[UIX[u]] = len(x)
    return S, N
_b = {}
def boot_u(p):
    """Unweighted score of a cell on its own answered rows: (observed, 4,000 resampled values)."""
    if p not in _b:
        S, N = uid_sums(p)
        _b[p] = (float(np.mean([S[BIX[b]].sum() / N[BIX[b]].sum() for b in BEN])), np.mean(np.array([S[DRAWS_U[b]].sum(1) / N[DRAWS_U[b]].sum(1) for b in BEN]), axis=0))
    return _b[p]
def ci(obs, bs):
    bs = np.sort(bs); return [round(float(obs), 4), round(float(bs[int(.025 * len(bs))]), 4), round(float(bs[int(.975 * len(bs)) - 1]), 4)]
f = lambda t: f"{t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}]"
u = lambda t: f"{t[0]:.1f} [{t[1]:.1f}, {t[2]:.1f}]"
OUT = {"spread": {}, "framework_by_regime": {}, "types": {}}

print("1. Spread between the five systems (best minus worst, unweighted judge accuracy, points)")
for col in COLS:
    H = [boot_u(cell(col, "single", s)) for s in SYS]; A = [boot_u(cell(col, "multi", s)) for s in SYS]
    sp = lambda X: (max(o for o, _ in X) - min(o for o, _ in X), np.max(np.array([b for _, b in X]), axis=0) - np.min(np.array([b for _, b in X]), axis=0))
    (oh, bh), (oa, ba) = sp(H), sp(A)
    r = {"harness": ci(oh, bh), "agent": ci(oa, ba), "change": ci(oa - oh, ba - bh), "narrower_in_resamples_pct": round(100 * float(np.mean(ba < bh)), 1)}
    OUT["spread"][col] = r
    print(f"  {CONF[col]:20s} harness-issued {u(r['harness'])}   agent-issued {u(r['agent'])}   change {f(r['change'])}   narrower in {r['narrower_in_resamples_pct']:.1f}% of resamples")

print("\n2. Framework by regime, main backbone: (Hermes - OpenClaw under agent-issued) - (Hermes - OpenClaw under harness-issued)")
for s in SYS:
    (ho, hob), (hh, hhb) = boot_u(cell("oc", "single", s)), boot_u(cell("hermes", "single", s))
    (ao, aob), (ah, ahb) = boot_u(cell("oc", "multi", s)), boot_u(cell("hermes", "multi", s))
    r = {"harness": ci(hh - ho, hhb - hob), "agent": ci(ah - ao, ahb - aob), "interaction": ci((ah - ao) - (hh - ho), (ahb - aob) - (hhb - hob))}
    OUT["framework_by_regime"][s] = r
    print(f"  {NAME[s]:12s} harness-issued {f(r['harness'])}   agent-issued {f(r['agent'])}   difference of the two {f(r['interaction'])}")
ab = lambda X: np.mean(np.abs(np.array(X)), axis=0)
gh = [boot_u(cell("hermes", "single", s))[1] - boot_u(cell("oc", "single", s))[1] for s in SYS]; ga = [boot_u(cell("hermes", "multi", s))[1] - boot_u(cell("oc", "multi", s))[1] for s in SYS]
oh = float(np.mean([abs(boot_u(cell("hermes", "single", s))[0] - boot_u(cell("oc", "single", s))[0]) for s in SYS])); oa = float(np.mean([abs(boot_u(cell("hermes", "multi", s))[0] - boot_u(cell("oc", "multi", s))[0]) for s in SYS]))
OUT["framework_by_regime"]["mean_abs"] = {"harness": round(oh, 4), "agent": round(oa, 4), "change": ci(oa - oh, ab(ga) - ab(gh))}
print(f"  mean absolute framework difference over the five systems: harness-issued {oh:.1f}, agent-issued {oa:.1f}, change {f(OUT['framework_by_regime']['mean_abs']['change'])}")

print("\n2b. Framework by regime, gpt-5.6-luna at equal reasoning effort: (Hermes - OpenClaw under agent-issued) - (Hermes - OpenClaw under harness-issued)")
OUT["framework_by_regime_luna"] = {}
for s in SYS:
    (ho, hob), (hh, hhb) = boot_u(cell("luna", "single", s)), boot_u(cell("hluna", "single", s))
    (ao, aob), (ah, ahb) = boot_u(cell("luna", "multi", s)), boot_u(cell("hluna", "multi", s))
    r = {"harness": ci(hh - ho, hhb - hob), "agent": ci(ah - ao, ahb - aob), "interaction": ci((ah - ao) - (hh - ho), (ahb - aob) - (hhb - hob))}
    OUT["framework_by_regime_luna"][s] = r
    print(f"  {NAME[s]:12s} harness-issued {f(r['harness'])}   agent-issued {f(r['agent'])}   difference of the two {f(r['interaction'])}")
gh2 = [boot_u(cell("hluna", "single", s))[1] - boot_u(cell("luna", "single", s))[1] for s in SYS]; ga2 = [boot_u(cell("hluna", "multi", s))[1] - boot_u(cell("luna", "multi", s))[1] for s in SYS]
oh2 = float(np.mean([abs(boot_u(cell("hluna", "single", s))[0] - boot_u(cell("luna", "single", s))[0]) for s in SYS])); oa2 = float(np.mean([abs(boot_u(cell("hluna", "multi", s))[0] - boot_u(cell("luna", "multi", s))[0]) for s in SYS]))
OUT["framework_by_regime_luna"]["mean_abs"] = {"harness": round(oh2, 4), "agent": round(oa2, 4), "change": ci(oa2 - oh2, ab(ga2) - ab(gh2))}
print(f"  mean absolute framework difference over the five systems: harness-issued {oh2:.1f}, agent-issued {oa2:.1f}, change {f(OUT['framework_by_regime_luna']['mean_abs']['change'])}")

print("\n2c. Mean signed framework difference over the five systems (Hermes - OpenClaw), per regime")
OUT["framework_mean_signed"] = {}
for nm, a, b in ((f"DeepSeek V4 Flash ({'equal' if HERMES_DS == 'high' else 'unequal'} reasoning effort)", "oc", "hermes"), ("gpt-5.6-luna (equal reasoning effort)", "luna", "hluna")):
    r = {}
    for reg, rn in (("single", "harness"), ("multi", "agent")):
        o = float(np.mean([boot_u(cell(b, reg, s))[0] - boot_u(cell(a, reg, s))[0] for s in SYS])); bs = np.mean(np.array([boot_u(cell(b, reg, s))[1] - boot_u(cell(a, reg, s))[1] for s in SYS]), axis=0)
        r[rn] = ci(o, bs)
    OUT["framework_mean_signed"][b] = r
    print(f"  {nm:46s} harness-issued {f(r['harness'])}   agent-issued {f(r['agent'])}")

_dsh = [s for s in SYS if _has(hds_file(f"{s}-e1"))]; _hp = lambda s: cell("hds", "multi", s)      # the agent-issued cells at high that exist
if _dsh:
    print("\n2d. Main backbone, agent-issued cells run again under Hermes at reasoning effort high: Hermes - OpenClaw, per system and their mean")
    r = {"systems": _dsh}
    for s in _dsh:
        (o1, b1), (o2, b2) = boot_u(cell("oc", "multi", s)), boot_u(_hp(s)); r[s] = ci(o2 - o1, b2 - b1)
        print(f"  {NAME[s]:12s} {f(r[s])}")
    o = float(np.mean([boot_u(_hp(s))[0] - boot_u(cell("oc", "multi", s))[0] for s in _dsh])); bs = np.mean(np.array([boot_u(_hp(s))[1] - boot_u(cell("oc", "multi", s))[1] for s in _dsh]), axis=0)
    r["mean_signed"] = ci(o, bs); OUT["framework_high_deepseek"] = r
    print(f"  mean of the {len(_dsh)} systems {f(r['mean_signed'])}")

_hh = [n for n in HDS_NAMES if _has(hds_file(n))]
if _hh:
    print(f"\n2e. Main backbone, both Hermes grids against OpenClaw (hnov = Hermes at its default effort, November; hds = at high, {len(_hh)} of {len(HDS_NAMES)} cells): per system, and the mean signed difference")
    _nm = lambda reg, s: {"memgpt": "memgpt-e0"}.get(s, s) if reg == "single" else f"{s}-e1"
    for g in ("hnov", "hds"):
        _okc = lambda reg, s: g != "hds" or _nm(reg, s) in _hh          # only the grid at high can lack a cell
        blk = {}
        for s in SYS:
            e = {}
            if _okc("single", s):
                (ho, hob), (hh, hhb) = boot_u(cell("oc", "single", s)), boot_u(cell(g, "single", s)); e["harness"] = ci(hh - ho, hhb - hob)
            if _okc("multi", s):
                (ao, aob), (ah, ahb) = boot_u(cell("oc", "multi", s)), boot_u(cell(g, "multi", s)); e["agent"] = ci(ah - ao, ahb - aob)
            if "harness" in e and "agent" in e: e["interaction"] = ci((ah - ao) - (hh - ho), (ahb - aob) - (hhb - hob))
            blk[s] = e
            print(f"  {g:5s} {NAME[s]:12s} " + "   ".join(f"{lab} {f(e[k]) if k in e else '--'}" for k, lab in (("harness", "harness-issued"), ("agent", "agent-issued"), ("interaction", "difference of the two"))))
        if all(_okc(reg, s) for reg in ("single", "multi") for s in SYS):
            ghx = [boot_u(cell(g, "single", s))[1] - boot_u(cell("oc", "single", s))[1] for s in SYS]; gax = [boot_u(cell(g, "multi", s))[1] - boot_u(cell("oc", "multi", s))[1] for s in SYS]
            ohx = float(np.mean([abs(boot_u(cell(g, "single", s))[0] - boot_u(cell("oc", "single", s))[0]) for s in SYS])); oax = float(np.mean([abs(boot_u(cell(g, "multi", s))[0] - boot_u(cell("oc", "multi", s))[0]) for s in SYS]))
            blk["mean_abs"] = {"harness": round(ohx, 4), "agent": round(oax, 4), "change": ci(oax - ohx, ab(gax) - ab(ghx))}
        OUT["framework_by_regime_" + g] = blk; r = {}
        for reg, rn in (("single", "harness"), ("multi", "agent")):
            ss = [s for s in SYS if _okc(reg, s)]
            if not ss: continue
            o = float(np.mean([boot_u(cell(g, reg, s))[0] - boot_u(cell("oc", reg, s))[0] for s in ss])); bs = np.mean(np.array([boot_u(cell(g, reg, s))[1] - boot_u(cell("oc", reg, s))[1] for s in ss]), axis=0)
            r[rn] = ci(o, bs); r[rn + "_systems"] = ss
        OUT["framework_mean_signed"][g] = r
        print(f"  {g:5s} mean signed difference: " + "   ".join(f"{lab} {f(r[k])} ({len(r[k + '_systems'])} systems)" for k, lab in (("harness", "harness-issued"), ("agent", "agent-issued")) if k in r))

print("\n3. Question types, main configuration: regime effect on a type minus the regime effect on single-hop questions (question-level)")
TYPES = {"single-hop": {("locomo", "single_hop"), ("longmemeval", "single_hop"), ("membench", "single_hop")},
         "multi-hop": {("locomo", "multi_hop"), ("longmemeval", "multi_hop"), ("membench", "multi_hop")},
         "knowledge update": {("longmemeval", "knowledge_update"), ("membench", "knowledge_update")}}
def eff(s, t):
    ks = {k for k in KEYS if (SRC[k], QT[k]) in TYPES[t]}; Ra, Rb = L(cell("oc", "single", s)), L(cell("oc", "multi", s)); v = VAL["judge"]
    S = np.zeros(len(UIDS)); N = np.zeros(len(UIDS))
    for uid in UIDS:
        d = [v(Rb[k]) - v(Ra[k]) for k in BY_UID[uid] if k in ks and ok(Ra.get(k)) and ok(Rb.get(k))]
        if d: S[UIX[uid]] = sum(d); N[UIX[uid]] = len(d)
    den = N[DRAWS_W].sum(1); return S.sum() / N.sum(), np.where(den > 0, S[DRAWS_W].sum(1) / np.maximum(den, 1), np.nan), int(N.sum())
for s in SYS:
    e = {t: eff(s, t) for t in TYPES}; r = {}
    for t in ("multi-hop", "knowledge update"):
        d = e[t][1] - e["single-hop"][1]; d = d[~np.isnan(d)]; r[t] = {"effect": round(float(e[t][0]), 4), "minus_single_hop": ci(e[t][0] - e["single-hop"][0], d), "n": e[t][2]}
    r["single-hop"] = {"effect": round(float(e["single-hop"][0]), 4), "n": e["single-hop"][2]}
    OUT["types"][s] = r
    print(f"  {NAME[s]:12s} single-hop {e['single-hop'][0]:+5.1f} | multi-hop {e['multi-hop'][0]:+5.1f}, minus single-hop {f(r['multi-hop']['minus_single_hop'])} | update {e['knowledge update'][0]:+5.1f}, minus single-hop {f(r['knowledge update']['minus_single_hop'])}")
json.dump(OUT, open(os.path.join(HERE, "a11_spread_interaction.json"), "w"), indent=1)
