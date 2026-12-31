# Accuracy statistics, the paper's accuracy tables and its figure on question types

All of it runs from the released per-question results; no API key or backend is needed.
`<root>` is the results folder (`results/` of the public repository after `eval/fetch_results.py`, or the extracted
results bundle). Run in this order; each line reads what an earlier one wrote.

    export MC_BUNDLE_EXTRACT=<root>
    python3 a1_stats.py > a1_stats.out                  # question-weighted statistics, question types, controls, oracle evidence
    python3 a1b_stats.py > a1b_stats.out                # the paper's headline numbers: unweighted mean over benchmarks, judge and F1
    python3 a5_before_after.py > a5_before_after.out    # first runs against the runs after all fixes, same questions
    python3 a9_noise.py > a9_noise.out                  # run-to-run spread and the tie threshold
    python3 pairs_all.py > pairs_all.out                # all ten pairwise differences per column and regime
    python3 retrieval_summary.py                        # failure attribution: was the evidence returned, was the answer right
    python3 a10_side_checks.py > a10_side_checks.out    # the checks quoted outside the main tables, and every isolated fix
    python3 a11_spread_interaction.py > a11_spread_interaction.out   # intervals for statements that compare differences
    python3 a12_sensitivity.py > a12_sensitivity.out                 # time questions against full context, use of evidence on a fixed set, Mem0 cells without the store check
    python3 a13_evidence_in_prompt.py > a13_evidence_in_prompt.out   # full context against memory, by whether a question's evidence lies inside the full-context prompt
    python3 a14_budget_120k.py > a14_budget_120k.out                 # the full-context cell at twice the prompt budget, same questions
    python3 a15_mem0_partial.py > a15_mem0_partial.out               # one cell's interrupted first attempt against the other runs of that cell
    python3 a16_write_calls.py > a16_write_calls.out                 # the spread and the regime effects without the questions on which an agent called a writing tool
    python3 make_paper_tables.py --mark-below-spread    # paper_tables/*.tex: the paper's accuracy tables (the flag puts an asterisk on a regime effect under the run-to-run spread, as the paper prints it)
    python3 plot_types_attribution.py                   # fig_types_attribution.pdf: regime effect by question type, and why answers fail
    # after the scripts of ../cost_rev have run:
    python3 make_supp_tables.py                         # supp_tables/*.tex: the supplement's tables
    python3 make_supp_extra.py                          # four more supplement tables

Names: the code and the result files say `single` (or E0) and `multi` (or E1). The paper calls the two regimes
harness-issued and agent-issued retrieval; `regime_names.py` maps what the tables print.

| Item of the paper | Script | Output |
|---|---|---|
| Main accuracy table (both regimes, five benchmarks, regime effect with interval) | `a1b_stats.py`, `make_paper_tables.py` | `paper_tables/tab_regime.tex` |
| Regime effect under the other backbones, and under the second framework with two backbones | `a1b_stats.py`, `make_paper_tables.py` | `paper_tables/tab_backbones.tex`, `paper_tables/tab_frameworks.tex` |
| Figure: regime effect by question type; why answers fail | `a1_stats.py`, `retrieval_summary.py`, `make_paper_tables.py`, `plot_types_attribution.py` | `fig_types_attribution.pdf` |
| Framework differences, floor, matched tool, shared embedder, oracle evidence (text) | `a1_stats.py`, `a1b_stats.py` | `a1_stats.out`, `a1b_stats.out` |
| Table of fixes: score with a defect and after its fix | `a5_before_after.py` | `a5_before_after.out` |
| Run-to-run spread | `a9_noise.py` | `a9_noise.out` |
| Side checks and isolated fixes | `a10_side_checks.py` | `a10_side_checks.out` |
| Spread between systems, framework by regime, question-type contrast | `a11_spread_interaction.py` | `a11_spread_interaction.out`, `supp_tables/tabS_spread_change.tex` |
| The spread and the regime effects without the questions on which an agent called a writing tool | `a16_write_calls.py` | `a16_write_calls.out`, `supp_tables/tabS_write_filter.tex` |
| Full context against the best system without time questions; use of evidence where both regimes return it; Mem0's evidence-return rate per cell | `a12_sensitivity.py` | `a12_sensitivity.out` |
| Separated pairs per column | `pairs_all.py` | `pairs_all.out` |
| Full context by where the evidence lies, per benchmark and in every column | `a13_evidence_in_prompt.py` | `a13_evidence_in_prompt.out` |
| Full context at a prompt budget of 120,000 characters | `a14_budget_120k.py` | `a14_budget_120k.out` |
| The reasoning-effort controls of the second framework | `a1b_stats.py` (`effort`, `effort_main`), `a11_spread_interaction.py` | `a1b_stats.out`, `supp_tables/tabS_frameworks.tex` |
| Supplement tables | `make_supp_tables.py`, `make_supp_extra.py` | `supp_tables/*.tex` |

- `a1_stats.py` → `a1_stats.out`, `a1_stats.json`: accuracy per cell, regime effect per system and column, orders
  and Kendall τ, which adjacent pairs are ties, framework differences, gains over no history, full context per
  benchmark, regime effect per benchmark, the breakdown by question type, the matched-tool and shared-embedder
  controls, oracle evidence.
- `a5_before_after.py` → `a5_before_after.out`: the first runs of the main cells (July 2026) against the cells after all fixes on the
  same questions.
- `a9_noise.py` → `a9_noise.out`, `a9_noise.json`: run-to-run spread from three full repeats of four cells
  (197 questions), and the tie threshold propagated to the 1,209 questions.
- `a10_side_checks.py` → `a10_side_checks.out`, `a10_side_checks.json`: the comparisons that the paper and the supplement
  quote outside the main tables, each with an interval that resamples histories: oracle evidence against
  full context (and the share of each system's wrong answers it recovers), Mem0 with session dates, the baselines and
  Mem0 under the newer framework release, and every pair of runs that isolated one fix (`make_supp_extra.py` builds the
  supplement's table of fixes from it and from `a5_before_after.out`).
- `a11_spread_interaction.py` → `a11_spread_interaction.out`, `a11_spread_interaction.json`: intervals for three statements
  that compare differences with each other: the spread between the five systems under each regime and its change, in
  each of the six configurations; for each system, how much more the two frameworks differ under agent-issued than under
  harness-issued retrieval; and the regime effect on multi-hop and knowledge-update questions minus that on single-hop
  questions. It executes the helper section of `a1b_stats.py`, so both scripts resample the same histories.
- `a16_write_calls.py` → `a16_write_calls.out`, `a16_write_calls.json`: under agent-issued retrieval the agent keeps each
  memory system's writing tools and calls one on a small share of the questions. The script leaves out, per
  configuration and in both regimes, every question on which any of the five agent-issued cells records a write call,
  and recomputes the spread between the five systems with its reduction and every system's regime effect. It changes
  the sample; it does not follow the written items into later questions.
- `a12_sensitivity.py` → `a12_sensitivity.out`, `a12_sensitivity.json`: three sensitivity checks with the same paired bootstrap
  over histories. (1) Full context against the best memory system per benchmark under harness-issued retrieval, with and
  without the time questions (the memory systems are not given session dates). (2) Accuracy under the two regimes on the
  questions whose evidence BOTH regimes return, and on those whose evidence only the agent finds. (3) For every Mem0 cell,
  the share of evidence-labelled questions whose evidence was returned, with and without the store self-check. Parts 2 and 3
  read `retrieval_evidence/`.
- `a1b_stats.py` → `a1b_stats.out`, `a1b_stats.json`: every cell under both aggregations (unweighted mean over the five
  benchmarks, the paper's headline; question-weighted, the supplement) and both metrics (judge, token F1), with intervals.
- `retrieval_summary.py` → `retrieval_summary_single.json`, `retrieval_summary_multi.json`: reads
  `<root>/retrieval_evidence/` (one line per question with labelled evidence, no benchmark text).

The main backbone's twelve cells under Hermes exist twice: at Hermes's default reasoning effort, medium
(`hostA/rev1/e12/eq-hermes`, with the Mem0 cells of `hostA/rev1/hermesguard`), and at high, the setting of every OpenClaw cell
(`hostA/rev1/e17/eq-hermes-bb-deepseek-v4-flash-high`, `-high-rest` and `-high-rest2`). The column `hermes` is the
reported one, the cells at high; `a1b_stats.py` always writes the comparison of the two grids as `effort_main`.
`MC_HERMES_DS=nov` makes the cells at the default the column `hermes` instead, and every output then describes that grid.
Two analyses use the cells at the default whatever the setting, because only those cells recorded what each search
returned: the regime effect by what happened to the evidence (`a12_sensitivity.py`) and the Mem0 store-check pairs under
Hermes (`a10_side_checks.py`). `a15_mem0_partial.py` compares the first attempt of the agent-issued Mem0 cell at high,
which stopped after 801 questions and is not a reported cell, with the default-effort cell, with OpenClaw's cell and with
the complete rerun, on the questions it answered.

Method: LLM-judge accuracy on the 1,209 questions of the v1 set, answered rows only; paired cluster bootstrap that
resamples histories (`uid`), 4,000 resamples, seed 0, 95% interval. A difference whose interval includes 0 is a tie.
Rounding: the statistics files that the tables and figures read keep four decimals, so each printed value is rounded once. The integer percentages
of the figure on question types and of its two tables round an exact half up (62.5 → 63), so that the two scores printed
beside a bar agree with the difference printed on it.

Files read under `<root>`: `hostA/rev1/{e12,e1guard,hermesguard,e16guard,e8guard,e9guard,e7,e17}`,
`hostA/results/eq-bbfresh-*/mem0.jsonl`, `hostA/results/eq-var-r{1,2,3}/openclaw/mem0*.jsonl`,
`hostB/results/eq-var-r{1,2,3}/openclaw/memos*.jsonl` and `july/mc-gather/results/` (the first runs of the main cells, July 2026).
Plain `.jsonl` or `.jsonl.gz` are both read.
