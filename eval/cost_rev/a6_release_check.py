"""Does the framework release change the cost comparison? (paper, cost section: "The full-context reference depends on
the framework release")

The study spans two releases of the first framework: 2026.5.28 ("older": Mem0, both baselines) and 2026.7.1-2 ("newer":
the other four systems). Three cells were run under BOTH: full context, no history and Mem0 (harness- and agent-issued;
the newer-release runs are the version-check runs E13b/E13c). This script compares their query cost per question on the
same 1,209 questions, in uncached-input-token equivalents (rho_hit 0.20, rho_out 2.0), and gives the other four systems
against the cheaper full-context reference as a sensitivity check.

  python3 a6_release_check.py            -> a6_release_check.json (+ prints the table)

Inputs: a6_costs.json (the paper's cells) and usage_release_check/*.jsonl.gz (per-question tokens of the newer-release
cells), read from the results folder (MC_BUNDLE_EXTRACT=<root>) or, if it is not there, from next to this script; with them
comes system_prompt_check.json (how many distinct system prompts the newer release produced for the 1,209 questions).
a6_costs.py must have run before. The usage files are rebuilt from the saved sessions when MC_HOSTC_RESULTS points at the extracted
hostC/results folder of the results bundle (e13b-deepseek-v4-flash, e13c-deepseek-v4-flash); otherwise they are read.
Why the releases differ: under the newer release every question has a different system prompt (its length is a
constant plus twice the length of the session identifier; 1,209 distinct hashes for 1,209 questions), so the provider's
prefix cache stops there and never serves the history; under the older release the system prompt is identical for
every question (one hash), and the history is served from cache for every later question on the same history."""
import json, os, sys, gzip, glob, collections
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
A = os.environ.get("MC_BUNDLE_EXTRACT")
U = f"{A}/usage_release_check" if (A and os.path.isdir(f"{A}/usage_release_check") and not os.environ.get("MC_HOSTC_RESULTS")) else f"{HERE}/usage_release_check"
os.makedirs(U, exist_ok=True)
RH, RO = 0.20, 2.0
teq = lambda m, h, o: m + RH * h + RO * o
C = json.load(open(f"{HERE}/a6_costs.json"))["cells"]
def rows(p): return {(r["uid"], r["qa_id"]): r for r in (json.loads(l) for l in open(p) if l.strip())}
def dump(name, D):
    with gzip.open(f"{U}/{name}.jsonl.gz", "wt") as f:
        for k in sorted(D): f.write(json.dumps({"uid": k[0], "qa_id": k[1], "miss": D[k][0], "hit": D[k][1], "out": D[k][2], "turns": D[k][3]}) + "\n")
def read(name):
    return {(u["uid"], u["qa_id"]): (u["miss"], u["hit"], u["out"], u.get("turns", 1)) for u in map(json.loads, gzip.open(f"{U}/{name}.jsonl.gz", "rt"))}
X = os.environ.get("MC_HOSTC_RESULTS")
prompt_check = None
if X:
    import e1_trace
    def sess(run, cond):
        out = {}
        for k, r in rows(f"{X}/{run}/{cond}.jsonl").items():
            sp = f"{X}/{run}/transcripts/openclaw/{cond}/sessions/{r.get('session_id')}.jsonl"
            if not r.get("ok") or not os.path.exists(sp): continue
            tr = e1_trace.parse_agent_trace("", sp)
            if tr.raw_usage: out[k] = (tr.tokens_in_cache_miss, tr.tokens_in_cache_hit, tr.tokens_out, 1)
        return out
    def trace(run, cond):
        out = {}
        for k, r in rows(f"{X}/{run}/{cond}.jsonl").items():
            t = r.get("trace") or {}
            if r.get("ok") and t.get("usage_found"): out[k] = (t.get("tokens_in_cache_miss") or 0, t.get("tokens_in_cache_hit") or 0, t.get("tokens_out") or 0, t.get("n_turns") or 0)
        return out
    dump("nohistory_newer", sess("e13b-deepseek-v4-flash", "baseline-nohistory"))
    dump("mem0_single_newer", sess("e13c-deepseek-v4-flash", "mem0"))
    dump("mem0_multi_newer", trace("e13c-deepseek-v4-flash", "mem0-e1"))
    hs = collections.Counter(); ln = collections.defaultdict(set)
    for f in glob.glob(f"{X}/e13b-deepseek-v4-flash/transcripts/openclaw/baseline-nohistory/*.json"):
        m = json.load(open(f))["meta"]; sp = m["systemPromptReport"]["systemPrompt"]
        hs[sp["hash"]] += 1; ln[len(m["agentMeta"]["sessionId"])].add(sp["chars"])
    prompt_check = {"questions": sum(hs.values()), "distinct_system_prompts": len(hs), "session_id_length_to_prompt_chars": {str(k): sorted(v) for k, v in sorted(ln.items())}}
    json.dump(prompt_check, open(f"{U}/system_prompt_check.json", "w"), indent=1)      # kept with the usage files: it needs the saved sessions
# The second Mem0 rerun under the newer release (run with the store self-check, 30 Dec; a diagnostic whose serving cost is not
# comparable with the other cells', because other providers served the backbone by then). Its per-question tokens are rebuilt from
# its saved sessions when MC_SECOND_RERUN points at its results folder (e13g-deepseek-v4-flash); otherwise the two files are read.
X2 = os.environ.get("MC_SECOND_RERUN")
if X2:
    import e1_trace
    def sess2(cond):
        out = {}
        for k, r in rows(f"{X2}/{cond}.jsonl").items():
            sp = f"{X2}/transcripts/openclaw/{cond}/sessions/{r.get('session_id')}.jsonl"
            if not r.get("ok") or not os.path.exists(sp): continue
            tr = e1_trace.parse_agent_trace("", sp)
            if tr.raw_usage: out[k] = (tr.tokens_in_cache_miss, tr.tokens_in_cache_hit, tr.tokens_out, 1)
        return out
    def trace2(cond):
        out = {}
        for k, r in rows(f"{X2}/{cond}.jsonl").items():
            t = r.get("trace") or {}
            if r.get("ok") and t.get("usage_found"): out[k] = (t.get("tokens_in_cache_miss") or 0, t.get("tokens_in_cache_hit") or 0, t.get("tokens_out") or 0, t.get("n_turns") or 0)
        return out
    dump("mem0_single_second", sess2("mem0")); dump("mem0_multi_second", trace2("mem0-e1"))
def cell(D):
    n = len(D); m, h, o, t = (sum(v[i] for v in D.values()) / n for i in range(4))
    return {"n": n, "miss": round(m, 4), "hit": round(h, 4), "out": round(o, 4), "turns": round(t, 4), "hit_share": round(100 * h / (m + h), 4), "teq": round(teq(m, h, o), 4)}
def paper(name): c = C[name]; return {**{k: c[k] for k in ("n", "miss", "hit", "out", "turns", "hit_share")}, "teq": round(teq(c["miss"], c["hit"], c["out"]), 4)}
R = {"older": {"full context": paper("fullctx (hostA, 5,661 run)"), "no history": paper("nohistory (hostA)"),
               "Mem0 harness-issued": paper("mem0 single"), "Mem0 agent-issued": paper("mem0 multi (guarded)")},
     "newer": {"full context": paper("fullctx (hostC, 1,209 run)"), "no history": cell(read("nohistory_newer")),
               "Mem0 harness-issued": cell(read("mem0_single_newer")), "Mem0 agent-issued": cell(read("mem0_multi_newer"))}}
fo, fn = R["older"]["full context"]["teq"], R["newer"]["full context"]["teq"]
print(f"{'cell':22s} {'older':>8s} {'cached':>7s} {'newer':>8s} {'cached':>7s}  newer/older   share of same-release full context (older, newer)")
R["ratio_newer_over_older"] = {}; R["share_of_same_release_full_context"] = {}
for k in R["older"]:
    a, b = R["older"][k], R["newer"][k]
    R["ratio_newer_over_older"][k] = round(b["teq"] / a["teq"], 2); R["share_of_same_release_full_context"][k] = [round(a["teq"] / fo, 3), round(b["teq"] / fn, 3)]
    print(f"{k:22s} {a['teq']:8.0f} {a['hit_share']:6.1f}% {b['teq']:8.0f} {b['hit_share']:6.1f}%  {b['teq'] / a['teq']:10.2f}   {a['teq'] / fo:.3f}, {b['teq'] / fn:.3f}")
# the four systems measured under the newer release only, against both references (their own cost unchanged)
R["other_four_against_both_references"] = {}
print("\nmeasured under the newer release only: query cost as a multiple of full context (own release | the cheaper, older-release reference)")
for s, name in (("hindsight", "Hindsight"), ("supermemory", "Supermemory"), ("memos", "MemOS"), ("memgpt", "MemGPT-engine")):
    h = teq(*[C[f"{s} single"][k] for k in ("miss", "hit", "out")]); a = teq(*[C[f"{s} multi"][k] for k in ("miss", "hit", "out")])
    R["other_four_against_both_references"][name] = {"harness_issued": [round(h / fn, 3), round(h / fo, 3)], "agent_issued": [round(a / fn, 2), round(a / fo, 2)]}
    print(f"   {name:14s} harness-issued {h / fn:.2f} | {h / fo:.2f}    agent-issued {a / fn:.2f} | {a / fo:.2f}")
m0 = R["older"]; ing = 291988
R["mem0_nstar"] = {"older": [round(ing / (fo - m0["Mem0 harness-issued"]["teq"]), 1), round(ing / (fo - m0["Mem0 agent-issued"]["teq"]), 1)],
                   "newer": [round(ing / (fn - R["newer"]["Mem0 harness-issued"]["teq"]), 1), round(ing / (fn - R["newer"]["Mem0 agent-issued"]["teq"]), 1)]}
print("\nMem0 N* (harness-issued, agent-issued): older release", R["mem0_nstar"]["older"], "| newer release", R["mem0_nstar"]["newer"])
if all(os.path.exists(f"{U}/{n}.jsonl.gz") for n in ("mem0_single_second", "mem0_multi_second")):
    # the same questions in both reruns: what the model read and wrote per question, and how much of the input the providers' caches served
    R["second_rerun_newer"] = {"Mem0 harness-issued": cell(read("mem0_single_second")), "Mem0 agent-issued": cell(read("mem0_multi_second"))}
    print("\nMem0 under the newer release, first rerun | second rerun (store self-check; other providers): tokens per question")
    for k in ("Mem0 harness-issued", "Mem0 agent-issued"):
        a, b = R["newer"][k], R["second_rerun_newer"][k]
        print(f"   {k:20s} n {a['n']} | {b['n']}   input {a['miss'] + a['hit']:7.0f} | {b['miss'] + b['hit']:7.0f}   cached {a['hit_share']:4.1f}% | {b['hit_share']:4.1f}%   output {a['out']:5.0f} | {b['out']:5.0f}"
              f"   cost in uncached-input equivalents {a['teq']:6.0f} | {b['teq']:6.0f} ({b['teq'] / a['teq']:.2f}x)")
if prompt_check is None and os.path.exists(f"{U}/system_prompt_check.json"): prompt_check = json.load(open(f"{U}/system_prompt_check.json"))
if prompt_check: R["system_prompt_check_newer_release"] = prompt_check; print("system prompt under the newer release:", prompt_check)
json.dump(R, open(f"{HERE}/a6_release_check.json", "w"), indent=1)
