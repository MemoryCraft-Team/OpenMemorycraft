# Cost analysis: accuracy per unit cost, break-even, cost-accuracy frontier

All of it runs from the released per-question results; no API key or backend is needed.
`<root>` is the results folder (`results/` of the public repository, or the extracted results bundle).

    export MC_BUNDLE_EXTRACT=<root>
    python3 a6_costs.py                              # tokens by cache status and accuracy per cell -> a6_costs.json
    python3 a6_ingest.py                             # write cost per history and per benchmark   -> a6_ingest.json, hs_ingest_est.json
    python3 a6_trace_tables.py                       # the agent loop of all 30 agent-issued cells -> a6_trace.json
    python3 a6_release_check.py > a6_release_check.out      # the cells run under both framework releases -> a6_release_check.json
    python3 a6_release_frontier.py > a6_release_frontier.out   # the frontier against the release of the baselines' rows (Mem0 left out), and diagnostics -> a6_release_frontier.json
    python3 a6_backbone_costs.py > a6_backbone_costs.out    # query cost against full context, four backbones -> a6_backbone_costs.json
    python3 breakeven_rev.py --prices billed         # break-even table -> breakeven_rev.billed.json, tab_nstar_rev.billed.tex
    python3 breakeven_rev.py --prices list           # the same at $0.27 / $0.07 / $1.10
    python3 a6_aggregation_check.py > a6_aggregation_check.out   # the cost comparison under three ways of averaging over the benchmarks
    python3 make_cost_tables.py                      # paper_tables/tab_trace.tex, tab_backbone_cost.tex
    python3 plot_token_flow.py                       # the paper's figure on tokens per question -> fig_token_flow.pdf
    python3 plot_cost_row.py                         # the paper's figure on cost against accuracy (four panels) -> fig_cost_row.pdf
    python3 plot_amort_rev.py                        # its first two panels alone -> fig_amort_rev.pdf
    python3 plot_pareto_rev.py [--layout column]     # its last two panels alone -> fig_pareto_rev.pdf / fig_pareto_rev_col.pdf

Run them in this order: each reads what an earlier one wrote.

| Item of the paper | Script | Output |
|---|---|---|
| Figure: tokens per question by cache status | `a6_costs.py`, `a6_trace_tables.py`, `plot_token_flow.py` | `fig_token_flow.pdf` |
| Table: write cost, query cost, break-even | `a6_costs.py`, `a6_ingest.py`, `breakeven_rev.py` | `tab_nstar_rev.billed.tex` |
| Figure: cost against accuracy (gain per cost, frontier) | `breakeven_rev.py`, `plot_cost_row.py` | `fig_cost_row.pdf` |
| Table: query cost against full context, four backbones | `a6_backbone_costs.py`, `make_cost_tables.py` | `paper_tables/tab_backbone_cost.tex` |
| Text: the two framework releases | `a6_release_check.py` | `a6_release_check.out` |
| Table and text: the frontier keeps its members with the baselines' rows of either release | `a6_release_frontier.py` | `a6_release_frontier.out`, `../analysis_rev/supp_tables/tabS_release_frontier.tex` |

The committed `*.json`, `*.tex` and figures are what these commands produce.

## Inputs

- **Accuracy:** judged rows, the 1,209 questions of the v1 set, unweighted mean over the five benchmarks.
- **Query cost:** agent tokens per question by cache status. Single-turn: read from each question's saved session
  with `eval/e1_trace.py` (released as `usage_single_turn/`); multi-turn: the row's `trace`. The three further
  backbones: `usage_backbones/` (tokens and billed dollars per question for all twelve cells of each). The cells run
  under both framework releases: `usage_release_check/`. Priced at
  $0.09 / $0.018 / $0.18 per million uncached-input / cached-input / output tokens, what DeepSeek V4 Flash was
  billed on OpenRouter.
- **Write cost:** the token proxy's log of extraction-model calls, in billed dollars. Mem0: one complete guarded
  pass over the 308 histories ($8.09). Hindsight: metered on 176 of 308 histories ($163.08; the proxy started after
  AMA-Bench, LoCoMo and part of the rest had been ingested); the other 132 are estimated from their size at the
  metered dollars per character of the same benchmark (LoCoMo at LongMemEval's rate, AMA-Bench at the pooled rate):
  $244 in all. Supermemory, MemOS and MemGPT-engine make no model call at ingest.
- **Reference:** full context on the same questions under the same release of the first framework. The older
  release ran on hostA (Mem0 and the main backbone's baselines): $0.000985 per question, 65% of input tokens cached.
  The newer release ran on hostB and hostC (the other four systems): $0.001672, 11% cached. The difference comes from
  the release, not from the machine: the newer one writes the session identifier into its system prompt, so the
  history is never served from the provider's cache (`a6_release_check.py`).

## Reading the outputs

- `tab_nstar_rev.<prices>.tex` holds two tables: write cost, query cost, saving and N* under both regimes, in
  uncached-input-token equivalents; and N* per benchmark against that benchmark's questions per history.
  `breakeven_rev.<prices>.json` has every cell in dollars and in token equivalents.
- N* = C_ingest / [C_query(full context) - C_query]; "never" means a query costs more than full context under the
  same release. The second crossing (`n_acc`) is where accuracy gain per unit cost passes full context's, as drawn in
  `fig_amort_rev`.
- The two price vectors differ in more than scale. The agent model was billed at about a third of the extraction
  model's rate (deepseek-chat, billed close to $0.27 / $0.07 / $1.10). `billed` keeps that gap, `list` prices both
  alike, so N* for the two systems that pay at ingest is 3.6 to 5.7 times larger under `billed` (Hindsight 617 vs
  174, Mem0 32 vs 5.7, single-turn). Query-cost ratios and the frontier barely move.
- Hosts in the tables: A = hostA (older framework release; Mem0), B = hostB and hostC (newer release; the other four).
- `plot_pareto_rev.py`, `plot_cost_row.py`: query cost as a share of same-release full context (log x) against judge accuracy; a point is
  on the frontier if nothing in its panel is both cheaper and at least as accurate. Ingest is on neither axis.
