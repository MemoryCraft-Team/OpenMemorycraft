# Memory-Agent Benchmarks → one common format

Download five memory benchmarks and normalize them into a single schema so an
agent's memory behavior can be studied and evaluated the same way across all of
them.

| source             | origin                                   | memory_type    | what the agent must remember            |
|--------------------|------------------------------------------|----------------|-----------------------------------------|
| `locomo`           | snap-research/locomo (GitHub)            | `conversation` | long multi-session chats between 2 people |
| `longmemeval`      | xiaowu0162/longmemeval-cleaned (HF)      | `conversation` | user↔assistant chat history (haystack)  |
| `memoryagentbench` | ai-hyz/MemoryAgentBench (HF)             | `document`     | one very long context blob (up to ~3 MB)|
| `ama_bench`        | AMA-bench/AMA-bench (HF)                  | `trajectory`   | an agent's action/observation rollout   |
| `membench`         | import-myself/Membench (GitHub)          | `conversation` | 1st/3rd-person dialogues, MC questions   |

## Quick start

```bash
cd data_prep
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

.venv/bin/python download.py        # -> raw/   (downloads all five)
.venv/bin/python unify.py           # -> unified/<source>.jsonl  +  unified/all.jsonl
```

`unify.py` also writes **`unified/all.jsonl`** — every source concatenated (each
record carries its own `source` field). It's rebuilt from whatever per-source
files exist, so it stays correct even after a partial run.

Run a subset by naming sources: `python download.py locomo ama_bench`,
`python unify.py membench`.

> **Membench** is a GitHub repo, not on HF. Its files live at `raw/membench/`
> (where this project keeps them); `download.py` will `git clone` it there if
> missing. Override the location with `MEMBENCH_DIR=/path/to/Membench/data`.

> **LongMemEval** has 3 splits: `oracle` (small), `s_cleaned`, `m_cleaned`
> (large). `download.py` pulls all three; delete the ones you don't need.

## Unified schema

One JSON object per line in `unified/<source>.jsonl`. Each record is **one memory
instance plus the QA that probes it** — QA is a list so the (often huge) memory
text is never duplicated per question.

```jsonc
{
  "uid":         "locomo__conv-26",        // globally unique
  "source":      "locomo",                 // which benchmark
  "memory_type": "conversation",           // conversation | document | trajectory
  "sessions": [                            // the content to remember, normalized
    {
      "session_id": "session_1",
      "timestamp":  "1:56 pm on 8 May, 2023",   // null if none
      "turns": [
        { "turn_id": "D1:1", "speaker": "Caroline", "role": "Caroline",
          "content": "...", "metadata": { } }
      ]
    }
  ],
  "qa": [
    {
      "qa_id":         "conv-26__qa0",
      "question":      "...",
      "answer":        "...",
      "question_type": "temporal",         // normalized cross-dataset label
      "raw_category":  "2",                // original label, untouched
      "evidence":      ["D1:3"],           // supporting session/turn ids (if given)
      "abstention":    false,              // true = unanswerable / adversarial
      "metadata":      { }                 // e.g. choices, answers_all, question_date
    }
  ],
  "metadata": { }                          // sample-level extras (speakers, domain, split...)
}
```

### Normalized `question_type` values

Raw labels are always kept in `raw_category`; `question_type` adds a coarse
shared label for cross-dataset analysis. Mappings live at the top of `unify.py`
(`LOCOMO_CAT`, `LMEVAL_CAT`, `AMA_CAT`, `MAB_SPLIT`, `MEMBENCH_CAT`) — edit there
to retaxonomize.

## How each source maps in

- **LoCoMo** — `conversation.session_N` → sessions; each utterance → one turn
  (`dia_id`, speaker). `qa[]` → qa; category 5 (adversarial) → `abstention=true`
  using `adversarial_answer`; `evidence` = supporting `dia_id`s.
- **LongMemEval** — one question per sample. `haystack_sessions` → sessions
  (role/content turns, `has_answer` kept in turn metadata). `answer_session_ids`
  → `evidence`. `*_abs` question ids → `abstention=true`. `split` in metadata.
- **MemoryAgentBench** — the long `context` becomes a single `document` turn.
  `questions[]`/`answers[]` → qa (answer arrays of acceptable golds are joined
  with ` | ` and the full list kept in `metadata.answers_all`). Split name →
  `question_type`.
- **AMA-bench** — `trajectory` → one session; each step → two turns
  (`role:"agent"` action, `role:"environment"` observation). `qa_pairs[]` → qa
  (type letter A–D → recall/causal/state-update/state-abstraction). Task,
  domain, success, token counts kept in metadata.
- **Membench** — nested `{category:{subtype:[{tid, message_list, QA}]}}`. Each
  `tid` item → one instance; paired user/assistant messages → two turns each;
  `target_step_id` → `evidence`; multiple-choice `choices` kept in qa metadata.
  Perspective (participation/observation) and level (reflective/factual) read
  from the file name and stored in metadata. `data2test/` and `NoiseData/` (the
  context-length padding sets) are not part of the QA export.

## Notes / caveats

- Counts from a full run (LongMemEval = oracle split only): locomo 10 / 1,986 QA,
  longmemeval 500 / 500, memoryagentbench 146 / 3,671, ama_bench 208 / 2,496,
  membench 23,166 / 23,166.
- LoCoMo category→label mapping (1=multi-hop, 2=temporal, 3=open-domain,
  4=single-hop, 5=adversarial) follows the common convention; verify against the
  paper if exact category semantics matter for your analysis.
- `evidence` granularity differs per source (turn ids, session ids, or
  `[step,row]` pairs) — it's normalized to a list of strings, not a single key.
