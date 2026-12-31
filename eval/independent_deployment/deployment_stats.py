"""An independent deployment of the platform on a third stack (the supplement's section on it): its single-call rows,
scored by the paper's judge and by the deployment's own judge, on the paper's 1,209 questions.

  MC_BUNDLE_EXTRACT=<root> python3 deployment_stats.py > deployment_stats.out      (also writes deployment_stats.json)

Rows: <root>/independent_deployment/single_call/<model>_s<seed>/<condition>.jsonl[.gz], three seeds per model. Each row
carries the paper's judge's verdict (judge_correct), the deployment's judge's verdict (deployment_judge_correct, Phi-4),
token F1, and `refusal` (the answer says "I don't know"), which stands in for the answer's text where the release
withholds it. Scores are means over answered rows; the four-benchmark figures leave MemBench out."""
import gzip, json, os, statistics as st
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("MC_DEPLOYMENT_ROWS") or os.path.join(os.environ.get("MC_BUNDLE_EXTRACT", HERE), "independent_deployment")
BEN = ["ama_bench", "locomo", "longmemeval", "membench", "memoryagentbench"]; FOUR = [b for b in BEN if b != "membench"]
COND = [("baseline-fullcontext", "Full context"), ("baseline-nohistory", "No history"), ("letta", "Letta"), ("memos", "MemOS")]
def load(model, seed, cond):
    p = f"{ROOT}/single_call/{model}_s{seed}/{cond}.jsonl"
    f = open(p, encoding="utf-8") if os.path.exists(p) else gzip.open(p + ".gz", "rt", encoding="utf-8") if os.path.exists(p + ".gz") else None
    return [json.loads(l) for l in f if l.strip()] if f else None
def acc(rows, key, bens, agg):
    R = [r for r in rows if r["ok"] and r["source"] in bens and r.get(key) is not None]
    if agg == "w": return 100 * sum(bool(r[key]) for r in R) / len(R)
    per = [100 * sum(bool(r[key]) for r in R if r["source"] == b) / max(1, sum(1 for r in R if r["source"] == b)) for b in bens]
    return sum(per) / len(per)
OUT = {}; P, DJ = "judge_correct", "deployment_judge_correct"
d1 = lambda v: [round(x, 1) for x in v] if isinstance(v, list) else (v if v is None else round(v, 1))      # printed with one decimal; the json keeps four
print("cell: the paper's judge / the deployment's judge / F1, mean over seeds [per seed]; unweighted mean over the benchmarks named")
for model, mn in (("q35_9b", "Qwen3.5-9B"), ("q35_27b", "Qwen3.5-27B")):
    for cond, cn in COND:
        seeds = [s for s in (0, 1, 2) if load(model, s, cond)]
        rows = {s: load(model, s, cond) for s in seeds}
        o = {"seeds": seeds, "unjudged": sum(1 for s in seeds for r in rows[s] if r["ok"] and r.get(P) is None)}
        for tag, bens in (("five", BEN), ("four", FOUR)):
            for agg in ("u", "w"):
                a = [acc(rows[s], P, bens, agg) for s in seeds]; b = [acc(rows[s], DJ, bens, agg) for s in seeds]
                o[f"paper_{tag}_{agg}"] = round(st.mean(a), 4); o[f"deployment_{tag}_{agg}"] = round(st.mean(b), 4)
                o[f"paper_{tag}_{agg}_seeds"] = [round(x, 4) for x in a]; o[f"paper_{tag}_{agg}_sd"] = round(st.stdev(a), 4) if len(a) > 1 else None
        f1 = [100 * st.mean(r["f1"] for r in rows[s] if r["ok"] and r["source"] in FOUR) for s in seeds]; o["f1_four_w"] = round(st.mean(f1), 4)
        for b in BEN:
            o[f"paper_{b}"] = round(st.mean(acc(rows[s], P, [b], "w") for s in seeds), 4); o[f"deployment_{b}"] = round(st.mean(acc(rows[s], DJ, [b], "w") for s in seeds), 4)
        f1b = lambda s, b: 100 * st.mean(r["f1"] for r in rows[s] if r["ok"] and r["source"] == b)
        for b in BEN: o[f"f1_{b}"] = round(st.mean(f1b(s, b) for s in seeds), 4)
        o["f1_five_u"] = round(st.mean(st.mean(f1b(s, b) for b in BEN) for s in seeds), 4)
        o["n_ok"] = [sum(1 for r in rows[s] if r["ok"]) for s in seeds]; o["n_rows"] = [len(rows[s]) for s in seeds]
        # "I don't know" on answerable questions: the share each judge counts as correct (first seed)
        ab = [r for r in rows[seeds[0]] if r["ok"] and not r["abstention"] and r.get("refusal")]
        o["idk_n"] = len(ab); o["idk_paper"] = round(100 * sum(bool(r[P]) for r in ab) / max(1, len(ab)), 4); o["idk_deployment"] = round(100 * sum(bool(r[DJ]) for r in ab) / max(1, len(ab)), 4)
        agree = [r for s in seeds for r in rows[s] if r["ok"] and r.get(P) is not None]
        o["agreement"] = round(100 * sum(bool(r[P]) == bool(r[DJ]) for r in agree) / len(agree), 4)
        OUT[f"{model}|{cond}"] = o
        print(f"  {mn:12s} {cn:13s} seeds {seeds}: four benchmarks, question-weighted: paper's judge {d1(o['paper_four_w'])} {d1(o['paper_four_w_seeds'])} sd {d1(o['paper_four_w_sd'])} | deployment's judge {d1(o['deployment_four_w'])} | F1 {d1(o['f1_four_w'])}"
              f" || five, unweighted: paper's judge {d1(o['paper_five_u'])} deployment's judge {d1(o['deployment_five_u'])} | 'I don't know' on answerable (n={o['idk_n']}): counted correct by the paper's judge {d1(o['idk_paper'])}%, by the deployment's {d1(o['idk_deployment'])}% | verdicts agree {d1(o['agreement'])}% | unjudged {o['unjudged']}")
    print("   per benchmark, paper's judge (deployment's judge): " + "; ".join(f"{cn}: " + ", ".join(f"{b[:6]} {d1(OUT[f'{model}|{c}'][f'paper_{b}'])} ({d1(OUT[f'{model}|{c}'][f'deployment_{b}'])})" for b in BEN) for c, cn in COND))
json.dump(OUT, open(f"{HERE}/deployment_stats.json", "w"), indent=1)
