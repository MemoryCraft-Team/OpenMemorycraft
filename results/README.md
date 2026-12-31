# Per-question results

**The data is not kept in the repository.** It is one archive, named in `RESULTS.json` with its size, SHA-256 and
download address:

    python eval/fetch_results.py                       # download, check the SHA-256, unpack into results/
    python eval/fetch_results.py --file <archive.zip>  # the same from an archive you downloaded yourself

This file is the guide to what the archive unpacks here.

Every judged result file behind the paper (runs of 22 November to 29 December 2026), one JSON line per
question, gzip-compressed. `CELLS.md` lists each file with what it is and its scores; `MANIFEST.json` has row counts
and SHA-256 sums. Both are generated from the result files.

## Question set

`question_set_v1.json` (also at `eval/question_set_v1.json`) lists the 1,209 questions every main cell answers (308 histories; LoCoMo 200,
LongMemEval 120, MemBench 120, MemoryAgentBench 289, AMA-Bench 480), as ids with benchmark and question type.
The text comes from the published sample (<https://huggingface.co/datasets/daven3/memorycraft-bench>) through
`eval/make_e1_rev_sample.py`. A question is keyed by `(uid, qa_id)`: MemoryAgentBench reuses `qa_id` across histories.

## Layout

The folders keep the names the runs were written under, so the analysis scripts read them directly
(`MC_BUNDLE_EXTRACT=results`). `hostA`, `hostB`, `hostC` are the three machines; `hostA` ran the older release of
the first framework, `hostB` and `hostC` the newer one. File and folder names say `single-turn` (or no suffix) and
`multi-turn` (suffix `-e1`); the paper calls these harness-issued and agent-issued retrieval.

| Path | What it holds |
|---|---|
| `hostA/rev1/e12/` | The judged copy of the main grid and the first run of each control, one folder per run directory |
| `hostA/rev1/e12/rev1-e0/` | No history and full context, OpenClaw, DeepSeek V4 Flash (5,661 questions; the 1,209 are a subset) |
| `hostA/rev1/e12/eq-e0/` | Single-turn, five memory systems, OpenClaw, DeepSeek V4 Flash |
| `hostA/rev1/e12/eq-e1/`, `rev1-e1/` | Multi-turn, OpenClaw, DeepSeek V4 Flash (`eq-e1/mem0-e1` is the run before the Mem0 guard; superseded) |
| `hostA/rev1/e1guard/` | Mem0 multi-turn, OpenClaw, DeepSeek V4 Flash, rerun with the Mem0 guard: the cell the paper reports |
| `hostA/rev1/e17/eq-hermes-bb-deepseek-v4-flash-high/`, `-high-rest/`, `-high-rest2/` | DeepSeek V4 Flash under Hermes at reasoning effort high, the setting of every OpenClaw cell: the twelve cells the paper reports for this configuration (three folders: three multi-turn cells; eight cells with both baselines; the multi-turn Mem0 cell). Both Mem0 cells ran with the guard |
| `hostA/rev1/e17/eq-hermes-bb-gpt-5.6-luna-high/` | gpt-5.6-luna under Hermes at reasoning effort high: the twelve cells the paper reports for this configuration |
| `hostA/rev1/e12/eq-hermes/`, `hostA/rev1/hermesguard/` | Control: DeepSeek V4 Flash under Hermes at Hermes's default reasoning effort (medium), which its one-shot mode sent until it was patched (`eval/patch_hermes_oneshot_settings.py`). Baselines, single-turn and multi-turn; the Mem0 cells are the guarded reruns in `hermesguard/` (`st` single-turn, `mt` multi-turn) |
| `hostA/rev1/e17/eq-hermes-bb-gpt-5.6-luna/` | Control: gpt-5.6-luna under Hermes at the default effort, the same twelve cells |
| `hostA/rev1/e17/eq-hermes-bb-deepseek-v4-flash-high-unfinished/` | The first attempt of the multi-turn Mem0 cell at high, interrupted after 801 questions when its host was shut down. Not a reported cell; kept for the comparison with the complete rerun (`eval/analysis_rev/a15_mem0_partial.py`) |
| `hostA/rev1/baseline-fullcontext.120k.jsonl.gz` | Full context at a prompt budget of 120,000 characters (the grid uses 60,000), OpenClaw, DeepSeek V4 Flash: the answered rows of the 1,209 questions (`eval/analysis_rev/a14_budget_120k.py`) |
| `hostA/rev1/e12/eq-bb-<model>/` | The three other backbones on OpenClaw: all 12 cells each |
| `hostA/results/eq-bbfresh-<model>/` | Their Mem0 single-turn cells, rerun on freshly started servers |
| `hostA/rev1/e12/eq-e1m/`, `hostA/rev1/e16guard/` | Matched search tool: every system behind one search tool (Mem0 guarded in `e16guard`) |
| `hostA/rev1/e12/eq-e8-nomic/`, `hostA/rev1/e8guard/` | Mem0 with the embedder the other systems use (360 questions; guarded in `e8guard`) |
| `hostA/rev1/e9guard/`, `hostB/results/eq-var-r*/`, `hostA/results/eq-var-r*/` | Three full repeats of four cells, 197 questions (Mem0 guarded; MemOS; Mem0 before the guard) |
| `hostA/rev1/e7/` | Oracle evidence: the gold evidence placed in the prompt (2,650 questions) |
| `hostA/rev1/e13b/`, `hostA/rev1/e13c/`, `hostA/rev1/e13g/` | The version check: the baselines (`e13b`) and Mem0, single-turn and multi-turn (`e13c`), under the second OpenClaw version; and Mem0 once more with the Mem0 guard (`e13g`). `e13c` met the server fault, so `e13g` is the accuracy check. It ran later, when other providers served the model: its token counts are not comparable with any other cell and are not used |
| `hostA/results/eq-e0/mem0.jsonl.unsplit.gz` | Mem0 single-turn as first run, before long sessions were split at ingest (answers and token F1, no judge verdict): the "before" side of that fix |
| `hostA/rev1/e22/`, `hostA/rev1/e16l/` | Two small Mem0 checks on 200 LoCoMo questions: session dates passed at ingest or not; a fresh-server rebuild |
| `hostA/results/*/mem0_guard.jsonl`, `hostB/results/eq-hermes-guard/`, `hostA/rev1/e17/*/mem0_guard.jsonl`, `hostA/rev1/e13g/*/mem0_guard.jsonl` | The Mem0 guard's own log: one line per check, with what it found and whether it restarted the server |
| `independent_deployment/` | A deployment of the platform on a third stack (the supplement's section on it): OpenJiuwen with Qwen3.5-9B and Qwen3.5-27B, single call (`single_call/`, three seeds) and tool use (`tool_use/`). Each row has the paper's judge's verdict and the deployment's own; see `eval/independent_deployment/README.md` |
| `july/mc-gather/results/` | The first runs of the main cells (July 2026), cut to the 1,209 questions (the "before" side of the before/after table) |
| `usage_single_turn/` | Agent tokens per question by cache status for the single-turn cells (read from each question's saved session) |
| `usage_backbones/` | The same for all twelve cells of each of the three other backbones, with the billed dollars per question where the framework recorded them (`<backbone>__<cell>.jsonl.gz`) |
| `usage_release_check/` | Tokens per question for the cells that were also run under the newer framework release (no history, Mem0 in both regimes), the same for the second Mem0 run with the guard (`mem0_*_second`: other providers served the model by then, so its token cost is a diagnostic and not comparable with the other cells'), and the check of how many distinct system prompts that release produced |
| `retrieval_evidence/` | For the 440 questions with labelled evidence: per system and column, whether the evidence was among what a search returned, the number of searches and the judge's verdict. No benchmark text |
| `hostA/logs/`, `hostC/logs/` | Write-side token logs: one line per extraction-model call during ingest (Mem0, Hindsight), with billed cost |
| `history_chars.json` | Size of each history in characters (used to estimate the unmetered part of Hindsight's write cost) |
| `expected_outputs/` | What the analysis and cost scripts print and write when run on these files: statistics, tables, figures (`analysis_rev/`, `cost_rev/`, `independent_deployment/`, with the same sub-folders the scripts write) |

## Row fields

| Field | Meaning |
|---|---|
| `uid`, `qa_id`, `source`, `question_type`, `abstention` | The question: history id, question id, benchmark, type |
| `condition`, `framework` | Memory condition (`mem0` = single-turn, `mem0-e1` = multi-turn, `-e1m` = matched tool) and agent framework |
| `ok` | The question was answered. Rows with `ok: false` (timeouts, failed calls) are left out of every score, never counted as wrong |
| `judge_correct`, `judge_reason` | The LLM judge's verdict (Claude Haiku 4.5, one judge for every file, two passes) |
| `em`, `f1` | Normalised exact match and token F1 against the gold answers |
| `prediction`, `question`, `gold` | Model answer, question, accepted answers |
| `truncated`, `prompt_chars`, `latency` | Full-context prompt was cut to the budget; prompt size; seconds |
| `ingest_seconds`, `sessions_ingested`, `sessions_total`, `ingest_incomplete`, `ingest_split_chars` | Ingest of the question's history |
| `injected_items`, `injected_chars` | Single-turn: what the harness retrieved and put in the prompt |
| `trace` | Multi-turn: turns, retrieval calls and their turn indices, injected characters per call, tool calls and how many worked, calls of a tool that writes to the store, input tokens split by cache status, output tokens, the tools offered |
| `tool_lockdown`, `tool_audit`, `hermes_offered_tools` | Only memory tools were offered (multi-turn) or none (single-turn), and the audit of what each session saw and used |
| `mem0_guard` | Mem0 cells run with the guard: the result of the exact-text self-recall check around this history |
| `session_id`, `run_tag`, `store_reused_from` | Run bookkeeping |
| `deployment_judge_correct`, `deployment_judge_reason`, `refusal` | `independent_deployment/` only: the deployment's own judge (Phi-4), and whether the answer says "I don't know" (kept where the answer's text is withheld) |
| `text_withheld` | See below |

## Benchmark text

Rows from **LoCoMo** (CC BY-NC 4.0), **LongMemEval** and **AMA-Bench** (MIT) keep their text. Rows from
**MemoryAgentBench** and **MemBench** keep ids, scores and traces only (`text_withheld: true`; question, gold answer,
model answer and judge's reason are `null`): MemBench ships no licence file, and MemoryAgentBench repackages datasets
with other or unstated terms. Every number in the paper can be recomputed without the withheld text, and the text
can be joined back from the published sample by `(uid, qa_id)`.

Host paths and account names that appeared in model answers were replaced (`/home/user`, `[redacted]`), and so were
the names of two internal files in one answer, where an agent had listed its working folder; nothing else in the
answers was changed.

## Scoring rules

- Scores use answered rows with a verdict; comparisons between two cells use the questions both answered.
- The paper's overall figure is the unweighted mean of the five benchmarks' accuracies; `CELLS.md` also gives the
  question-weighted figure.
- Intervals are paired cluster bootstraps that resample histories (4,000 resamples, seed 0).

## Recomputing the paper's numbers

From the repository root, no API key or backend needed (after `python eval/fetch_results.py`): set
`export MC_BUNDLE_EXTRACT=$PWD/results` and run the scripts of `eval/analysis_rev/` and `eval/cost_rev/` in the
order given in the repository's `README.md`. The two folders' own `README.md` list which script produces which table
or figure of the paper. The scripts write next to themselves; compare with `expected_outputs/` (all text outputs are
reproduced byte for byte). Two scripts, `a13_evidence_in_prompt.py` and `a14_budget_120k.py`, locate each question's
evidence in its history and therefore also read the aligned sample with its text: build `sample_e1_rev1.jsonl` from the
published sample as described under "Question set" and pass it as `MC_SAMPLE`.

## Known gaps

- 10 of about 87,000 rows of the grid have no answer after three passes (`ok: false`), each a model call that exceeded its time limit. Nine are full-context rows of Gemma-4-26B (8 AMA-Bench, 1 MemBench). One is a multi-turn MemGPT-engine row of Qwen3.8-27B. They are left out of every score; counting them as wrong, or as right, moves the Gemma-4-26B full-context cell by at most 0.4 points and the other cell by less than 0.1, and no comparison in the paper changes. The control cells of DeepSeek V4 Flash under Hermes at the default effort have twelve more such rows (full context 3, Supermemory 4 single-turn and 1 multi-turn, MemOS 2 and 1, MemGPT-engine 1 multi-turn). The paper's supplement has the same list (section on failed and unanswered rows).
- The three extra-backbone Mem0 multi-turn cells ran before the Mem0 guard existed and were not rerun.
- Hindsight's write cost is metered for 176 of the 308 histories (the token log started after part of the ingest);
  `eval/cost_rev/a6_ingest.py` estimates the rest from history size and says so in its output.
- No memory system received session dates at ingest in this protocol; full context did. Time questions on LoCoMo and
  LongMemEval are therefore reported separately in the paper.
- Agent transcripts and memory stores are not released here (size, and they contain the benchmark histories). What
  the analysis needs from them is released in text-free form: `usage_single_turn/`, `usage_backbones/`,
  `usage_release_check/` and `retrieval_evidence/`.
