#!/usr/bin/env python3
"""Convert the four raw benchmarks into ONE common schema.

Unified record (one JSON object per line, written to data_prep/unified/<source>.jsonl).
Each record = one "memory instance" + the QA that probes it. QA is kept as a list so
the (often huge) memory text is never duplicated per-question.

    {
      "uid":          str,            # globally unique:  "<source>__<local_id>"
      "source":       str,            # locomo | longmemeval | memoryagentbench | ama_bench
      "memory_type":  str,            # conversation | document | trajectory
      "sessions": [                   # the content the agent must remember, normalized
        {
          "session_id": str,
          "timestamp":  str | None,
          "turns": [
            {"turn_id": str|None, "speaker": str|None, "role": str|None,
             "content": str, "metadata": {}}
          ]
        }
      ],
      "qa": [
        {
          "qa_id":         str,
          "question":      str,
          "answer":        str,
          "question_type": str,       # normalized label (see TAXONOMY below)
          "raw_category":  str,       # original label from the source dataset
          "evidence":      [str],     # session/turn ids supporting the answer (if any)
          "abstention":    bool,      # True for unanswerable / adversarial probes
          "metadata":      {}
        }
      ],
      "metadata": {}                  # sample-level extras (speakers, domain, split, ...)
    }

Usage
-----
  python unify.py                 # convert everything found under raw/
  python unify.py locomo          # convert one source
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

RAW = Path(__file__).parent / "raw"
OUT = Path(__file__).parent / "unified"

# ---------------------------------------------------------------------------
# Normalized question-type taxonomy. Raw labels are always preserved in
# `raw_category`; this only adds a coarse cross-dataset label for analysis.
# ---------------------------------------------------------------------------
LOCOMO_CAT = {  # snap-research/locomo numeric categories
    1: "multi_hop",
    2: "temporal",
    3: "open_domain",
    4: "single_hop",
    5: "adversarial",
}
LMEVAL_CAT = {  # longmemeval question_type -> normalized
    "single-session-user": "single_hop",
    "single-session-assistant": "single_hop",
    "single-session-preference": "preference",
    "multi-session": "multi_hop",
    "temporal-reasoning": "temporal",
    "knowledge-update": "knowledge_update",
}
AMA_CAT = {  # AMA-bench qa type letters
    "A": "recall",
    "B": "causal_inference",
    "C": "state_updating",
    "D": "state_abstraction",
}
MAB_SPLIT = {  # MemoryAgentBench split -> normalized competency
    "Accurate_Retrieval": "accurate_retrieval",
    "Test_Time_Learning": "test_time_learning",
    "Long_Range_Understanding": "long_range_understanding",
    "Conflict_Resolution": "conflict_resolution",
}
MEMBENCH_CAT = {  # Membench category -> normalized
    "Single-hop": "single_hop",
    "Multi-hop": "multi_hop",
    "Aggregative": "aggregative",
    "Comparative": "comparative",
    "Emotion": "emotion",
    "Preference": "preference",
    "Knowledge_updating": "knowledge_update",
    "knowledge_updating": "knowledge_update",
    "Post_processing": "post_processing",
    "post_processing": "post_processing",
    "Multi-session-assistant": "multi_session",
    "Single-session-assistant": "single_session",
}

# Membench task-type (file stem) -> normalized question_type. In this repo the
# file name carries the task type and the top-level dict key carries the topic
# (movie/food/book/roles/events/...), so question_type comes from the stem.
MEMBENCH_TYPE = {
    "simple": "single_hop",
    "comparative": "comparative",
    "aggregative": "aggregative",
    "conditional": "conditional",
    "knowledge_update": "knowledge_update",
    "post_processing": "post_processing",
    "noisy": "noisy",
    "highlevel": "high_level",
    "highlevel_rec": "high_level_rec",
    "lowlevel_rec": "low_level_rec",
    "RecMultiSession": "rec_multi_session",
}

# Where Membench lives. It is cloned by download.py (or placed locally); the
# data lives under MemData/{FirstAgent,ThirdAgent}/<task_type>.json. Override the
# MemData dir with $MEMBENCH_DIR.
_ROOT = Path(__file__).resolve().parent.parent
MEMBENCH_CANDIDATES = [
    RAW / "membench" / "MemData",
    _ROOT / "agent_mem_bench" / "Membench" / "MemData",
]


def _turn(content, turn_id=None, speaker=None, role=None, **meta):
    return {
        "turn_id": str(turn_id) if turn_id is not None else None,
        "speaker": speaker,
        "role": role,
        "content": "" if content is None else str(content),
        "metadata": meta,
    }


def _qa(qa_id, question, answer, question_type, raw_category,
        evidence=None, abstention=False, **meta):
    return {
        "qa_id": str(qa_id),
        "question": "" if question is None else str(question),
        "answer": "" if answer is None else str(answer),
        "question_type": question_type,
        "raw_category": str(raw_category),
        "evidence": [str(e) for e in (evidence or [])],
        "abstention": bool(abstention),
        "metadata": meta,
    }


# ---------------------------------------------------------------------------
# LoCoMo  (conversation): conversation.session_N + session_N_date_time, qa[]
# ---------------------------------------------------------------------------
def convert_locomo():
    src = RAW / "locomo" / "locomo10.json"
    data = json.loads(src.read_text())
    for sample in data:
        conv = sample["conversation"]
        sample_id = str(sample["sample_id"])
        sessions = []
        # session_1, session_2, ... in order
        idxs = sorted(
            int(k.split("_")[1])
            for k in conv
            if k.startswith("session_") and not k.endswith("date_time") and k.split("_")[1].isdigit()
        )
        for i in idxs:
            turns = [
                _turn(t.get("text"), turn_id=t.get("dia_id"), speaker=t.get("speaker"),
                      role=t.get("speaker"),
                      img_url=t.get("img_url"), blip_caption=t.get("blip_caption"))
                for t in conv[f"session_{i}"]
            ]
            sessions.append({
                "session_id": f"session_{i}",
                "timestamp": conv.get(f"session_{i}_date_time"),
                "turns": turns,
            })
        qa = []
        for j, q in enumerate(sample.get("qa", [])):
            cat = q.get("category")
            adversarial = cat == 5
            answer = q.get("adversarial_answer") if adversarial else q.get("answer")
            qa.append(_qa(
                qa_id=f"{sample_id}__qa{j}",
                question=q.get("question"),
                answer=answer,
                question_type=LOCOMO_CAT.get(cat, "unknown"),
                raw_category=cat,
                evidence=q.get("evidence"),
                abstention=adversarial,
            ))
        yield {
            "uid": f"locomo__{sample_id}",
            "source": "locomo",
            "memory_type": "conversation",
            "sessions": sessions,
            "qa": qa,
            "metadata": {
                "speaker_a": conv.get("speaker_a"),
                "speaker_b": conv.get("speaker_b"),
            },
        }


# ---------------------------------------------------------------------------
# LongMemEval (conversation): one question per sample, haystack_sessions[][turn]
# ---------------------------------------------------------------------------
def convert_longmemeval():
    for fp in sorted((RAW / "longmemeval").glob("longmemeval_*.json")):
        split = fp.stem  # e.g. longmemeval_oracle
        data = json.loads(fp.read_text())
        for sample in data:
            qid = str(sample["question_id"])
            sids = sample.get("haystack_session_ids") or []
            dates = sample.get("haystack_dates") or []
            sessions = []
            for k, sess in enumerate(sample.get("haystack_sessions", [])):
                sid = str(sids[k]) if k < len(sids) else f"sess_{k}"
                turns = [
                    _turn(t.get("content"), turn_id=f"{sid}_t{ti}",
                          role=t.get("role"), speaker=t.get("role"),
                          has_answer=t.get("has_answer", False))
                    for ti, t in enumerate(sess)
                ]
                sessions.append({
                    "session_id": sid,
                    "timestamp": dates[k] if k < len(dates) else None,
                    "turns": turns,
                })
            qtype = str(sample.get("question_type", ""))
            qa = [_qa(
                qa_id=qid,
                question=sample.get("question"),
                answer=sample.get("answer"),
                question_type=LMEVAL_CAT.get(qtype, qtype or "unknown"),
                raw_category=qtype,
                evidence=sample.get("answer_session_ids"),
                abstention=qid.endswith("_abs"),
                question_date=sample.get("question_date"),
            )]
            yield {
                "uid": f"longmemeval__{split}__{qid}",
                "source": "longmemeval",
                "memory_type": "conversation",
                "sessions": sessions,
                "qa": qa,
                "metadata": {"split": split},
            }


# ---------------------------------------------------------------------------
# MemoryAgentBench (document): single long `context`, questions[] + answers[]
# ---------------------------------------------------------------------------
def convert_memoryagentbench():
    import pandas as pd

    for fp in sorted((RAW / "memoryagentbench" / "data").glob("*.parquet")):
        split = fp.name.split("-00000")[0]  # e.g. Accurate_Retrieval
        norm_split = MAB_SPLIT.get(split, split.lower())
        df = pd.read_parquet(fp)
        for ridx, row in df.iterrows():
            # Parquet columns come back as numpy arrays / np scalars; coerce to
            # plain Python before any truthiness checks (np arrays raise on `or`).
            meta = _jsonable(row["metadata"]) if "metadata" in row else {}
            if not isinstance(meta, dict):
                meta = {}
            qa_ids = list(meta.get("qa_pair_ids") or [])
            questions = list(row["questions"]) if "questions" in row else []
            answers = list(row["answers"]) if "answers" in row else []
            qa = []
            for k, q in enumerate(questions):
                raw_a = answers[k] if k < len(answers) else None
                ans, ans_all = _flat_answer(raw_a)
                qid = str(qa_ids[k]) if k < len(qa_ids) else f"{split}_{ridx}_q{k}"
                qa.append(_qa(
                    qa_id=qid,
                    question=q,
                    answer=ans,
                    question_type=norm_split,
                    raw_category=split,
                    answers_all=ans_all,  # list of acceptable golds, or None
                ))
            sessions = [{
                "session_id": f"{split}_{ridx}_context",
                "timestamp": None,
                "turns": [_turn(row["context"], turn_id="ctx", role="document")],
            }]
            yield {
                "uid": f"memoryagentbench__{split}__{ridx}",
                "source": "memoryagentbench",
                "memory_type": "document",
                "sessions": sessions,
                "qa": qa,
                "metadata": {"split": split, "dataset_meta": _jsonable(meta)},
            }


# ---------------------------------------------------------------------------
# AMA-bench (trajectory): trajectory[{turn_idx,action,observation}], qa_pairs[]
# ---------------------------------------------------------------------------
def convert_ama_bench():
    src = RAW / "ama_bench" / "test" / "open_end_qa_set.jsonl"
    with src.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            sample = json.loads(line)
            ep = str(sample.get("episode_id"))
            turns = []
            for step in sample.get("trajectory", []):
                ti = step.get("turn_idx")
                turns.append(_turn(step.get("action"), turn_id=f"{ti}_a",
                                   role="agent", speaker="agent"))
                turns.append(_turn(step.get("observation"), turn_id=f"{ti}_o",
                                   role="environment", speaker="environment"))
            sessions = [{
                "session_id": f"{ep}_trajectory",
                "timestamp": None,
                "turns": turns,
            }]
            qa = []
            for q in sample.get("qa_pairs", []):
                t = str(q.get("type", ""))
                qa.append(_qa(
                    qa_id=q.get("question_uuid"),
                    question=q.get("question"),
                    answer=q.get("answer"),
                    question_type=AMA_CAT.get(t, t or "unknown"),
                    raw_category=t,
                ))
            yield {
                "uid": f"ama_bench__{ep}",
                "source": "ama_bench",
                "memory_type": "trajectory",
                "sessions": sessions,
                "qa": qa,
                "metadata": {
                    "task": sample.get("task"),
                    "domain": sample.get("domain"),
                    "task_type": sample.get("task_type"),
                    "origin": sample.get("source"),
                    "success": sample.get("success"),
                    "num_turns": sample.get("num_turns"),
                    "total_tokens": sample.get("total_tokens"),
                },
            }


# ---------------------------------------------------------------------------
# Membench (conversation, multiple-choice): nested
#   {category: {subtype: [{tid, message_list, QA}]}}
#   message_list = list of sessions; each msg is paired user/assistant.
#   QA = {qid, question, answer, target_step_id, choices:{A,B,C,D}}
# Perspective (participation/observation) and level (reflective/factual) come
# from the file name. data2test/, NoiseData/ and "(1)/(2)" copies are ignored.
# ---------------------------------------------------------------------------
def _membench_dir():
    import os
    env = os.environ.get("MEMBENCH_DIR")
    if env:
        return Path(env)
    for c in MEMBENCH_CANDIDATES:
        if c.exists():
            return c
    return None


def _membench_turns(msg_list, prefix):
    """One message dict (user+assistant) -> up to two normalized turns.

    `message_list` is either a list of sessions (list-of-lists of msgs) or a
    flat list of msg dicts (single session). Normalize both to list-of-sessions.
    """
    if msg_list and isinstance(msg_list[0], dict):
        msg_list = [msg_list]
    sessions = []
    for si, session in enumerate(msg_list):
        turns = []
        for m in session:
            tid = m.get("sid", m.get("mid"))
            u = m.get("user", m.get("user_message"))
            a = m.get("assistant", m.get("assistant_message", m.get("agent")))
            extra = {k: v for k, v in m.items()
                     if k not in ("sid", "mid", "user", "user_message",
                                  "assistant", "assistant_message", "agent")}
            if u is not None:
                turns.append(_turn(u, turn_id=f"{tid}_u", role="user", speaker="user", **extra))
            if a is not None:
                turns.append(_turn(a, turn_id=f"{tid}_a", role="assistant", speaker="assistant"))
        sessions.append({"session_id": f"{prefix}_s{si}", "timestamp": None, "turns": turns})
    return sessions


def convert_membench():
    data_dir = _membench_dir()  # the MemData/ dir
    if data_dir is None:
        print("-- membench: data dir not found (set $MEMBENCH_DIR)", file=sys.stderr)
        return
    # MemData/{FirstAgent,ThirdAgent}/<task_type>.json ; each file is
    # {category(topic): [ {tid, message_list, QA}, ... ]}
    for agent_dir in sorted(d for d in data_dir.iterdir() if d.is_dir()):
        persp = "participation" if agent_dir.name.startswith("First") else "observation"
        ptag = "first" if persp == "participation" else "third"
        for fp in sorted(agent_dir.glob("*.json")):
            if "(" in fp.name:  # skip duplicate "(1)/(2)" copies
                continue
            task = fp.stem  # e.g. highlevel, simple, comparative
            qtype = MEMBENCH_TYPE.get(task, task.lower())
            level = "reflective" if task.startswith("highlevel") else "factual"
            blob = json.loads(fp.read_text())
            for category, items in blob.items():
                if not isinstance(items, list):
                    continue
                for it in items:
                    tid = it.get("tid")
                    prefix = f"{ptag}_{task}_{category}_t{tid}"
                    sessions = _membench_turns(it.get("message_list", []), prefix)
                    qa_raw = it.get("QA", [])
                    qa_list = qa_raw if isinstance(qa_raw, list) else [qa_raw]
                    qa = []
                    for q in qa_list:
                        if not q:
                            continue
                        ev = [str(e) for e in (q.get("target_step_id") or [])]
                        qa.append(_qa(
                            qa_id=f"{prefix}__q{q.get('qid', 0)}",
                            question=q.get("question"),
                            answer=q.get("answer"),
                            question_type=qtype,
                            raw_category=task,
                            evidence=ev,
                            choices=q.get("choices"),
                        ))
                    yield {
                        "uid": f"membench__{prefix}",
                        "source": "membench",
                        "memory_type": "conversation",
                        "sessions": sessions,
                        "qa": qa,
                        "metadata": {
                            "perspective": persp,   # participation | observation
                            "level": level,         # reflective | factual
                            "task_type": task,
                            "category": category,   # topic: movie/food/book/roles/...
                        },
                    }


def _jsonable(obj):
    """Make numpy/pyarrow-ish metadata JSON-serializable."""
    try:
        json.dumps(obj)
        return obj
    except TypeError:
        if hasattr(obj, "tolist"):  # numpy array/scalar -> recurse (object dtype hides ndarrays)
            return _jsonable(obj.tolist())
        if isinstance(obj, dict):
            return {str(k): _jsonable(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_jsonable(v) for v in obj]
        return str(obj)


def _flat_answer(a):
    """MemoryAgentBench answers may be an array of acceptable golds -> string."""
    a = _jsonable(a)
    if isinstance(a, (list, tuple)):
        seen = [str(x) for x in a]
        # de-dup while preserving order
        uniq = list(dict.fromkeys(seen))
        return " | ".join(uniq), seen
    return ("" if a is None else str(a)), None


CONVERTERS = {
    "locomo": convert_locomo,
    "longmemeval": convert_longmemeval,
    "memoryagentbench": convert_memoryagentbench,
    "ama_bench": convert_ama_bench,
    "membench": convert_membench,
}


def main(argv):
    targets = argv or list(CONVERTERS)
    OUT.mkdir(parents=True, exist_ok=True)
    grand = 0
    for name in targets:
        if name not in CONVERTERS:
            print(f"!! unknown source: {name}", file=sys.stderr)
            return 2
        # membench is sourced from a local clone, not raw/ (see _membench_dir)
        if name != "membench" and not (RAW / name).exists():
            print(f"-- skip {name}: not downloaded (run download.py first)")
            continue
        dst = OUT / f"{name}.jsonl"
        n_rec = n_qa = 0
        with dst.open("w") as out:
            for rec in CONVERTERS[name]():
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_rec += 1
                n_qa += len(rec["qa"])
        grand += n_rec
        print(f"[{name}] {n_rec} memory instances, {n_qa} QA -> {dst}")
    print(f"\nWrote {grand} unified instances to {OUT}")

    # Always rebuild the combined file from every per-source jsonl present,
    # so unified/all.jsonl reflects the current state even after partial runs.
    combined = OUT / "all.jsonl"
    total = 0
    with combined.open("w") as out:
        for fp in sorted(OUT.glob("*.jsonl")):
            if fp.name == "all.jsonl":
                continue
            with fp.open() as f:
                for line in f:
                    out.write(line)
                    total += 1
    print(f"Combined {total} instances -> {combined}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
