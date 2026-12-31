"""All ten pairwise differences among the five systems, per column and regime (judge, unweighted), with the
a1b_stats.py bootstrap (its code up to the cells section is executed unchanged, so the draws are the same).

    MC_BUNDLE_EXTRACT=<root> python3 pairs_all.py > pairs_all.out        # also writes pairs_all.json"""
import itertools, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(f"{HERE}/a1b_stats.py", encoding="utf-8").read()
head = src[:src.index("# ---------------- cells: per benchmark and overall")]
g = {"__file__": f"{HERE}/a1b_stats.py", "__name__": "a1b_head"}
exec(compile(head, "a1b_head", "exec"), g)
cell, diff, score, SYS, NAME, COLS, tie = g["cell"], g["diff"], g["score"], g["SYS"], g["NAME"], g["COLS"], g["tie"]
out = {}
for col in COLS:
    for reg in ("single", "multi"):
        o = sorted(SYS, key=lambda s: -score(cell(col, reg, s)))
        res = []
        for i, j in itertools.combinations(range(5), 2):
            d = diff(cell(col, reg, o[j]), cell(col, reg, o[i]))            # higher-ranked minus lower-ranked
            res.append({"a": o[i], "b": o[j], "pa": i + 1, "pb": j + 1, "d": [round(x, 2) for x in d[:3]], "tie": tie(d)})
        out[f"{col}|{reg}"] = {"order": o, "pairs": res}
        sep = [f"{r['pa']}-{r['pb']} {NAME[r['a']]}>{NAME[r['b']]} {r['d'][0]:+.1f} [{r['d'][1]:+.1f}, {r['d'][2]:+.1f}]" for r in res if not r["tie"]]
        print(f"{col:6s} {reg:6s} order {' > '.join(NAME[s] for s in o)} | separated {len(sep)}/10: " + "; ".join(sep))
json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else f"{HERE}/pairs_all.json", "w"), indent=1)
