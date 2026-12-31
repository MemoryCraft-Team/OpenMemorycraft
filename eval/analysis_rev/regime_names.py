"""One pair of names for the two retrieval regimes in every generated table:
harness-issued / agent-issued. The scripts keep "single" / "multi" as internal keys; this maps what is printed."""
import re

_SYS = r"(?:Mem0|Supermemory|MemOS|Hindsight|MemGPT(?:-engine)?)"


def regime_names(t):
    for o, n in [
        ("single-turn (sgl, harness-issued) and multi-turn (mlt, agent-issued) retrieval", "harness-issued (H) and agent-issued (A) retrieval"),
        ("single-turn (sgl) and multi-turn (mlt) access", "harness-issued (H) and agent-issued (A) retrieval"),
        ("sgl and mlt are single- and multi-turn access", "H and A are harness- and agent-issued retrieval"),
        ("multi-turn minus single-turn", "agent-issued minus harness-issued"),
        ("multi minus single", "agent-issued minus harness-issued"),
    ]:
        t = re.sub(r"\s+".join(re.escape(w) for w in o.split()), lambda _: n, t)
    t = re.sub(r"\bSingle-turn access\b", "Harness-issued retrieval", t)
    t = re.sub(r"\bsingle-turn access\b", "harness-issued retrieval", t)
    t = re.sub(r"\bMulti-turn access\b", "Agent-issued retrieval", t)
    t = re.sub(r"\bmulti-turn access\b", "agent-issued retrieval", t)
    t = re.sub(r"\bSingle-turn\b", "Harness-issued", t)
    t = re.sub(r"\bsingle-turn\b", "harness-issued", t)
    t = re.sub(r"\bMulti-turn\b", "Agent-issued", t)
    t = re.sub(r"\bmulti-turn\b", "agent-issued", t)
    t = re.sub(r"\bsgl\b", "H", t)
    t = re.sub(r"\bmlt\b", "A", t)
    # regime labels in table cells
    t = re.sub(r"(&\s*)single(\s*&)", r"\1harness\2", t)
    t = re.sub(r"(&\s*)multi(\s*&)", r"\1agent\2", t)
    t = re.sub(r"^(" + _SYS + r") single\b", r"\1, harness-issued", t, flags=re.M)
    t = re.sub(r"^(" + _SYS + r") multi\b", r"\1, agent-issued", t, flags=re.M)
    t = re.sub(r"\b([Aa])(\s+)agent-issued\b", lambda m: m.group(1) + "n" + m.group(2) + "agent-issued", t)
    return t
