<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/memorycraft-on-dark.png">
    <img src="assets/memorycraft-on-light.png" alt="MemoryCraft" width="440">
  </picture>
</p>

<h3 align="center"><em>OpenMemoryCraft</em></h3>

<p align="center">
  <a href="https://memorycraft-team.github.io/Memorycraft-Page/">🌐 Website</a> &nbsp;·&nbsp;
  <a href="https://huggingface.co/datasets/daven3/memorycraft-bench">🤗 Dataset</a> &nbsp;·&nbsp;
  <a href="https://doi.org/10.5281/zenodo.25855279">🗄️ Archive (DOI)</a> &nbsp;·&nbsp;
  <a href="supplement/supplement.pdf">📄 Supplement</a> &nbsp;·&nbsp;
  <a href="REPRODUCE.md">🔁 Reproduce</a> &nbsp;·&nbsp;
  <a href="results/README.md">📊 Results</a>
</p>

Artifact repository and supplemental material for the PVLDB submission
**"MemoryCraft: How Retrieval Control Reshapes Agent Memory Performance and Cost
[Experiment, Analysis & Benchmark]"**.

MemoryCraft is a controlled evaluation platform for agent memory: heterogeneous
memory systems and agent frameworks enter through two narrow adapter interfaces,
a fixed execution protocol pins isolation, ingestion, retrieval settings, context
composition, answering, and scoring, and an instrumentation layer records
per-call tokens split by cache status, turn counts, retrieval events, and
ingestion cost.

<p align="center">
  <img src="assets/memorycraft-monitors.png" alt="What MemoryCraft monitors for a chosen model, agent framework and memory system: token usage, agent activity, and ingestion and retrieval" width="860">
</p>
<p align="center"><sub>Reels illustrate configurable components; experiments cover selected model–framework pairs, with trace availability depending on the retrieval regime.</sub></p>

## What the study contributes

Agent-memory systems are usually evaluated with one retrieval issued on the agent's behalf. The study asks what changes
when the agent issues retrieval itself, and what either choice costs.

- **One instrument, everything else held fixed.** Memory systems and agent frameworks enter through two narrow adapter
  interfaces, one protocol pins isolation, ingestion, retrieval settings, context composition, answering and scoring,
  and every model call is metered with its input tokens split by cache status.
- **A matched grid.** Five memory systems and two memory-free baselines answer the same 1,209 questions from five
  long-horizon benchmarks under two retrieval regimes, two agent frameworks and four answering models: 72 cells, with
  95% intervals on the accuracy differences.
- **Controls whose effect is measured.** A matched search tool, a shared embedder, three full repeats, oracle evidence,
  a framework-release check, a reasoning-effort control and a second prompt budget for full context. Controls change scores by up to 25.5 points, and the same records separate silent
  integration defects from capability differences.
- **Everything is released.** The platform, the benchmark sample, every per-question result, and the scripts that
  recompute every number, table and figure of the paper from those results.

## Main results

The numbers below are for the main configuration (DeepSeek V4 Flash on OpenClaw), on the same 1,209 questions. Under
*harness-issued* retrieval the harness searches once with the question; under *agent-issued* retrieval the agent
searches through the system's own tools, as often as it chooses.

### Accuracy

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/results-accuracy-dark.png">
    <img src="assets/results-accuracy-light.png" alt="Judged accuracy of the five memory systems under harness-issued and agent-issued retrieval; dashed lines mark full context and no history." width="760">
  </picture>
</p>

Judged accuracy (%), unweighted mean over the five benchmarks. The change is agent-issued minus harness-issued, with a
95% paired bootstrap interval over histories.

| System | Harness-issued | Agent-issued | Change [95% interval] | Token F1, harness → agent |
|---|---:|---:|---|---|
| Full context *(no retrieval)* | 53.8 | | | 30.3 |
| Hindsight | 47.4 | 44.9 | ⚪&nbsp;&nbsp;−2.5 [−4.9,&nbsp;+0.2] | 27.3&nbsp;→&nbsp;20.3 |
| Supermemory | 46.6 | 42.9 | 🔴&nbsp;&nbsp;**−3.7** [−6.1,&nbsp;−1.3] | 27.8&nbsp;→&nbsp;17.7 |
| MemOS | 39.8 | 40.3 | ⚪&nbsp;&nbsp;+0.5 [−1.9,&nbsp;+2.9] | 23.8&nbsp;→&nbsp;16.6 |
| Mem0 | 31.8 | 37.8 | 🟢&nbsp;&nbsp;**+5.9** [+2.6,&nbsp;+9.1] | 18.6&nbsp;→&nbsp;13.2 |
| MemGPT-engine | 29.1 | 41.6 | 🟢&nbsp;&nbsp;**+12.5** [+9.3,&nbsp;+16.1] | 16.8&nbsp;→&nbsp;15.0 |
| No history *(no retrieval)* | 8.1 | | | 2.0 |

🟢&nbsp; higher under agent-issued retrieval &nbsp;·&nbsp; 🔴&nbsp; lower &nbsp;·&nbsp; ⚪&nbsp; tie (the interval contains zero)

- **Full context leads where the evidence fits its prompt; memory leads where it is cut off.** The full-context
  baseline holds the first 60,000 characters of a history. Where a question's evidence lies within them, full context
  leads the best memory system by 15–18 points under harness-issued retrieval in all six framework and model
  configurations; where the evidence is cut off, the best memory system leads by 11–16 points in five of them and ties in the sixth. Given twice the budget, full
  context answers the questions whose evidence then fits as well as the others (12.5% → 62.5% correct).
- **Who issues retrieval changes the comparison between systems.** When the agent searches for itself, over the same
  stores and retrieval settings, the spread between the five systems narrows from 18.3 to 7.1 points and every
  neighbouring pair ties. The two systems that score lowest under harness-issued retrieval gain, one system loses and
  two are ties. In all six configurations the spread narrows, those two systems gain (+4.9 to +22.5 points) and the
  harness-issued ranking keeps the same three tiers. The two frameworks agree under harness-issued retrieval and, at
  equal reasoning effort, in nine of the ten agent-issued cells.
- **The two metrics disagree, and why.** Token F1 falls for four of the five systems, because the agent writes longer
  answers after several tool calls. The paper narrates the judge, prints F1 beside it, and treats a regime effect as
  established only where the judge's interval excludes zero.

### Cost

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/results-cost-dark.png">
    <img src="assets/results-cost-light.png" alt="Cost of one question for the five memory systems under harness-issued and agent-issued retrieval, as a multiple of a full-context query." width="760">
  </picture>
</p>

Cost of one question as a multiple of a full-context query on the same questions and under the same framework release,
at the billed prices.

| System | Harness-issued | Agent-issued |
|---|---|---|
| Hindsight | 🟢&nbsp;&nbsp;0.23× | 🔴&nbsp;&nbsp;4.1× |
| Supermemory | 🟢&nbsp;&nbsp;0.57× | 🔴&nbsp;&nbsp;2.6× |
| MemOS | 🟢&nbsp;&nbsp;0.34× | 🔴&nbsp;&nbsp;2.4× |
| Mem0 | 🟢&nbsp;&nbsp;0.17× | 🟢&nbsp;&nbsp;0.43× |
| MemGPT-engine | 🟢&nbsp;&nbsp;0.22× | 🔴&nbsp;&nbsp;1.9× |

🟢&nbsp; cheaper than a full-context query &nbsp;·&nbsp; 🔴&nbsp; dearer

- **Cost reverses with the regime.** A memory query costs 17–57% of a full-context query under harness-issued
  retrieval, and four of the five systems cost 1.9–4.1 times a full-context query under agent-issued retrieval, because
  every turn re-reads the resident context and the accumulated search results (53–91% of the input is served from
  cache).
- **Writing costs differ too.** Only two systems call a model when writing, at costs a factor of 30 apart. Whether a
  store pays back is a property of the query workload and of pricing, not of the system alone.

The per-benchmark numbers, the other framework and backbones, the intervals for every pair of systems and the full cost
tables are in the paper, and every one of them can be recomputed with the commands below. The
[project website](https://memorycraft-team.github.io/Memorycraft-Page/) shows every cell interactively.

## What is here

| Path | Contents |
|---|---|
| `eval/analysis_rev/`, `eval/cost_rev/` | The scripts that turn the released results into the paper's statistics, tables and cost figures. |
| `results/` | **The result data is not kept in this repository.** `results/RESULTS.json` names the results archive (one file, 50 MB, 362 files: every per-question result behind the paper, the token usage the cost analysis reads, the per-question evidence record, the rows of an independent deployment, and the expected output of every analysis script), `eval/fetch_results.py` downloads and checks it (a permanent copy, with a snapshot of this repository and the supplement, is archived on Zenodo: [doi:10.5281/zenodo.25855279](https://doi.org/10.5281/zenodo.25855279)), and `results/README.md` is its guide. |
| `eval/independent_deployment/` | The two scripts behind the supplement's section on an independent deployment on a third stack; its rows are in the archive. |
| `eval/` | The harness (`harness.py`), framework adapters (`frameworks.py`), trace parser (`e1_trace.py`), setup and run scripts, audits. |
| `eval/memserver/` | Local backend servers and helpers (Mem0 server pool, token proxy, Hindsight pool, MemOS setup). |
| `mem_sys/` | Memory-system adapters: OpenClaw plugins (Mem0, Supermemory, MemOS, Hindsight, MemGPT-engine), the Hermes plugins (`hermes-plugins/`), the matched search tool (`mc-matched-recall/`), and the probe plugin. |
| `data_prep/` | Benchmark normalisation and stratified-sampling scripts. |
| `supplement/supplement.pdf` | Supplementary material of the paper: platform reference, setup details, full accuracy and cost results, the list of silent integration defects, an independent deployment on a third stack, and the comparison with concurrent evaluations. |
| `REPRODUCE.md` | Reproduction guide: from the released results, and from scratch. |

## Recompute the paper's numbers (no API key, no backend)

```bash
python eval/fetch_results.py                  # downloads the results archive, checks its SHA-256, unpacks it into results/
export MC_BUNDLE_EXTRACT=$PWD/results
cd eval/analysis_rev
python a1_stats.py > a1_stats.out             # question-weighted statistics, question types, controls, oracle evidence
python a1b_stats.py > a1b_stats.out           # the paper's headline numbers (unweighted mean over benchmarks, judge and F1)
python a5_before_after.py > a5_before_after.out
python a9_noise.py > a9_noise.out             # run-to-run spread and the tie threshold
python pairs_all.py > pairs_all.out           # all pairwise differences between systems
python retrieval_summary.py                   # failure attribution
python a10_side_checks.py > a10_side_checks.out   # the side checks and the isolated fixes quoted outside the main tables
python a11_spread_interaction.py > a11_spread_interaction.out   # intervals for statements that compare differences
python a12_sensitivity.py > a12_sensitivity.out   # the regime effect by what happened to the evidence, and two sensitivity checks
python a13_evidence_in_prompt.py > a13_evidence_in_prompt.out   # full context by where the evidence lies (needs MC_SAMPLE, see below)
python a14_budget_120k.py > a14_budget_120k.out   # full context at twice the prompt budget (needs MC_SAMPLE)
python a15_mem0_partial.py > a15_mem0_partial.out # one cell's interrupted first attempt against its rerun
python a16_write_calls.py > a16_write_calls.out   # the spread and the regime effects without the questions on which an agent called a writing tool
python make_paper_tables.py --mark-below-spread   # the paper's accuracy tables (the flag marks a regime effect under the run-to-run spread, as the paper prints it)
python plot_types_attribution.py              # the figure on question types and failure attribution
cd ../cost_rev
python a6_costs.py && python a6_ingest.py && python a6_trace_tables.py
python a6_release_check.py > a6_release_check.out        # the cells run under both framework releases
python a6_release_frontier.py > a6_release_frontier.out  # the cost-accuracy frontier against the release of the baselines' rows
python a6_backbone_costs.py > a6_backbone_costs.out      # query cost against full context, four backbones
python breakeven_rev.py --prices billed && python breakeven_rev.py --prices list
python a6_aggregation_check.py > a6_aggregation_check.out   # the cost comparison under three ways of averaging
python make_cost_tables.py
python plot_token_flow.py && python plot_cost_row.py     # the two cost figures
cd ../analysis_rev && python make_supp_tables.py && python make_supp_extra.py   # the supplement's tables
cd ../independent_deployment
python deployment_stats.py > deployment_stats.out && python deployment_tool_stats.py > deployment_tool_stats.out
```

Run them in this order: each reads what an earlier one wrote. `eval/analysis_rev/README.md` and
`eval/cost_rev/README.md` list which script produces which table or figure of the paper. The plotting scripts and
`a1b_stats.py` need `numpy` and `matplotlib`; the rest is standard-library Python 3. Every script's expected output
is in the archive under `results/expected_outputs/`; a run from a clean copy of this repository reproduces all 81
text outputs byte for byte. `a13_evidence_in_prompt.py` and `a14_budget_120k.py` locate each question's evidence in its
history, so they also read the aligned sample with its text, `eval/sample_e1_rev1.jsonl`: `python eval/make_v1_sample.py`
builds it from the published sample (`REPRODUCE.md`, "The question file"); `MC_SAMPLE` names a copy kept elsewhere. If you downloaded the archive yourself, pass it with
`python eval/fetch_results.py --file <archive.zip>`.

## The evaluation

- **Question set.** 1,209 questions over 308 histories from five benchmarks (LoCoMo, LongMemEval, MemBench,
  MemoryAgentBench, AMA-Bench), listed in `eval/question_set_v1.json`. Every main cell answers the same questions.
- **Grid.** Five memory systems (Mem0, Supermemory, MemOS, Hindsight, MemGPT-engine) and two baselines (no history,
  full context) under two retrieval regimes, on six model and framework columns. The paper calls the regimes
  **harness-issued** retrieval (the harness searches once with the question; `single`, `single-turn` or E0 in the code
  and file names) and **agent-issued** retrieval (the agent searches through the system's own tools, as often as it
  chooses; `multi`, `multi-turn` or E1). The columns: DeepSeek V4 Flash and GPT-5.6 Luna, each on OpenClaw
  and on Hermes, and Qwen3.8-27B and Gemma 4 26B on OpenClaw. Every cell runs at reasoning effort high.
- **Controls.** A matched search tool for every system, a shared embedder for Mem0, three full repeats, oracle
  evidence, an OpenClaw version check, the Hermes cells of both models at Hermes's default reasoning effort, full
  context at twice the prompt budget, and the first runs of the main cells on the same questions.
- **Protocol rules enforced by the harness.** Only memory tools are offered to the agent (none in single-turn), and
  every session is audited for what it was offered and used; retrieval defaults are the same in both regimes and
  the agent's limits are the same in both frameworks (`REPRODUCE.md`); a failed call is a failed row, never a wrong answer; Mem0 cells run with a self-recall guard
  that checks the store before and after each history's questions. One judge scores every file.

## Benchmark sample and licences

The normalised, stratified sample (1,811 histories) is published at
<https://huggingface.co/datasets/daven3/memorycraft-bench>; `eval/make_v1_sample.py` cuts it to the question set
used here. Upstream benchmarks keep their own licences: LoCoMo is CC BY-NC 4.0 (attribution, non-commercial);
LongMemEval and AMA-Bench are MIT; MemoryAgentBench declares MIT but repackages other datasets; MemBench ships no
licence file. Result rows from the last two therefore carry ids, scores and traces without benchmark text
(`results/README.md`). Our code is released under the MIT licence.

The built stores of Hindsight, Supermemory and MemOS, as they stood after the last runs (database files, 2.3 GB
compressed), are not part of this release because of their size and because they hold the benchmark histories. They
are available from the authors on request.

## Third-party code

`mem_sys/` holds the adapters. Three folders are modified copies of upstream OpenClaw plugins and keep the MIT
licence stated in them: `openclaw-memory-mem0` (memory-mem0 1.0.0), `openclaw-supermemory`
(@supermemory/openclaw-supermemory 2.1.13) and `MemOS-Cloud-OpenClaw-Plugin`
(@memtensor/memos-cloud-openclaw-plugin 0.1.16-beta.1). The other folders (`hermes-plugins`, `mc-matched-recall`,
`mc-e1-probe`, and the notes under `hindsight` and `MemGPT`) were written for this study. The memory systems,
frameworks and models themselves are not redistributed; `REPRODUCE.md` says how to install them.

## Hosts and framework releases

The three machines are called `hostA`, `hostB` and `hostC` in the file names. `hostA` ran the older release of
OpenClaw (2026.5.28), `hostB` and `hostC` the newer one (2026.7.1-2); the paper speaks of the older and the newer
release. The two memory-free baselines and both Mem0 cells, run under both, show no detectable difference in accuracy (a first
Mem0 rerun under the newer release met a server fault and is used for cost only; a second one, run with the Mem0 guard,
is the accuracy check, and its token counts are not used). Token cost does differ, because the newer release writes the
session identifier into its system prompt and the history is then never served from the provider's cache. Token costs are
therefore compared with full context under the same release and on the same questions
(`eval/cost_rev/a6_release_check.py`, `eval/cost_rev/README.md`).

## Citation

If you use the platform, the benchmark sample or the results, please cite the paper:

```bibtex
@misc{deng2026memorycraft,
  title  = {MemoryCraft: How Retrieval Control Reshapes Agent Memory Performance and Cost},
  author = {Deng, Cheng and Sauvage, Eve and Zheng, Danna and Huang, Wenyu and Mai, Luo and Lapata, Mirella and Pan, Jeff Z.},
  year   = {2026},
  note   = {Manuscript under review},
  url    = {https://github.com/MemoryCraft-Team/OpenMemorycraft}
}
```

The results archive, a snapshot of this repository and the supplement are archived on Zenodo:
[doi:10.5281/zenodo.25855279](https://doi.org/10.5281/zenodo.25855279).
