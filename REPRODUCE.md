# MemoryCraft — Reproduction Guide

> The first section, *Protocol of the released results*, describes how the released results were produced. The rest
> of the guide describes the setup of the backends.

How to re-run the evaluation of **memory systems × agent frameworks × models** over
five long-horizon benchmarks. Two regimes:

- **E0** — single-turn control: the harness issues one retrieval (the question passed verbatim), injects it,
  the agent answers once (framework ≈ prompt template). The zero point. The paper calls this regime
  **harness-issued retrieval**.
- **E1** — multi-turn live loop: the memory system is a **native agent tool**; the
  agent self-directs retrieval inside the framework's loop. Full `AgentTrace`
  (turns, retrievals, tool-success, cache-miss/hit/out tokens) → feeds cost analysis. The paper calls this
  regime **agent-issued retrieval**. Code, conditions and file names keep E0 / E1, `single` / `multi`.

Deep guides: **[eval/PIPELINE.md](eval/PIPELINE.md)** (brand-new-server, start to
finish) · **[eval/E1_README.md](eval/E1_README.md)** (E0/E1 + the OpenClaw
`contracts.tools` requirement).

---

## Protocol of the released results (November to December 2026)

Everything in `results/` was produced with the harness in this repository under the rules below. The sections
after this one are the general setup guide; where they differ (judge, sample, model names), this section is the one
the paper follows.

### 1. Recompute the numbers from the released results

No API key or backend is needed. `python eval/fetch_results.py` downloads the results archive into `results/`
(the data is not kept in the repository); then see the command list in `README.md`. `results/README.md` explains the files.

### 2. The question file

```bash
# eval/sample.jsonl = the published sample (https://huggingface.co/datasets/daven3/memorycraft-bench)
python eval/make_v1_sample.py          # reads eval/question_set_v1.json -> eval/sample_e1_rev1.jsonl, 308 histories, 1,209 questions; prints its MD5
```

### 3. What the harness now enforces by default

| Rule | How |
|---|---|
| Tool lockdown | The agent is offered only the memory system's tools (multi-turn) or none (single-turn and both baselines). Every row records what the session was offered and used (`tool_audit`, `trace.offered_tools`). `--no-tool-lockdown` restores the old behaviour. |
| Hidden injection off | Plugin auto-recall and auto-capture are disabled for every multi-turn cell, so memory reaches the prompt only through a tool call the trace records. |
| Same retrieval settings | Mem0: 5 results, score at least 0.4. Supermemory: 5, score at least 0.3. MemOS: 5. MemGPT-engine: its own search, 5. Hindsight: 1,024 tokens. In multi-turn the agent may ask for up to 20 results (Hindsight: up to 4,096 tokens), the same limits in OpenClaw and Hermes (`eval/patch_hindsight_openclaw.py` applies the Hindsight limit to the OpenClaw plugin). |
| Failed calls | A timeout or failed call is `ok: false` and is asked again by `--resume`; it is never scored as a wrong answer. A failed recall in single-turn fails the row instead of answering without memory. |
| Mem0 | `mem0ai` 2.0.14 (2.0.4 ranks Chroma results backwards). Sessions over 30,000 characters are split before extraction (`--mem0-split-chars`). The guard (on by default) searches for 20 stored memories by their exact text after each history's ingest and after its questions, restarts the server on a miss, and skips the history if the restart does not help (`--resume` retries it). |
| Full context | 60,000 characters, 150 s per call (`--char-budget 60000 --timeout 150`). |
| Thinking | Level `high` for every model under both frameworks. OpenClaw: its default for DeepSeek V4 Flash, `--thinking high` for the other backbones. Hermes: reasoning effort `high` through its one-shot mode, which has to be patched for it (`patch_hermes_oneshot_settings.py`): unpatched, one-shot mode sends Hermes's default, medium, whatever the configuration says. The Hermes cells of both models at that default are kept as a control. Sampling settings are the providers' defaults. |
| Limits | No cap on the number of turns. A question has 300 s (150 s for the baselines); a question that runs out of time is a failed row and is asked again. |
| Judge | One judge for every file, separate from every answering model: Claude Haiku 4.5, a full pass and then a pass over rows without a verdict (`rejudge.sh`, then `ONLY_MISSING=1 rejudge.sh`). |

### 4. Environment

```bash
cd eval && set -a && . ./.env && set +a            # see .env.example; the runs used one OpenRouter key
export AM=openrouter/deepseek/deepseek-v4-flash
bash setup_openrouter.sh && bash setup_eval_agent.sh
```

The memory systems' extraction model is `deepseek/deepseek-chat`. To meter its calls per history, start
`memserver/token_proxy.py` and point the servers at it (`MEM0_LLM_BASE_URL`, `MC_TOKEN_PROXY`); the cost analysis
reads its log.

### 5. The cells

Start each backend first (see *Backend servers* below). One harness per host at a time. All commands add
`--framework openclaw --agent-model $AM --sample sample_e1_rev1.jsonl --all-qa --no-judge --resume`.

| Cells | Command or launcher |
|---|---|
| Baselines | `python harness.py --conditions baseline-nohistory,baseline-fullcontext --char-budget 60000 --timeout 150 --out results/rev1-e0` |
| Single-turn, five systems | conditions `mem0`, `supermemory`, `memos`, `hindsight`, `memgpt-e0`, `--out results/eq-e0`; Mem0 on a pool: `bash memserver/run_mem0_pool.sh 7` and `--mem-pool-urls` |
| Multi-turn Mem0 | `python harness.py --conditions mem0-e1 --workers 1 --qa-workers 8 --mem-base-url http://127.0.0.1:8420 --out results/eq-e1-guard` (one freshly started server, `bash memserver/run_mem0_pool.sh 1`; the guard is on by default) |
| Multi-turn Supermemory | `python harness.py --conditions supermemory-e1 --qa-workers 8 --sm-base-url http://127.0.0.1:8787 --out results/eq-e1` |
| Multi-turn MemOS | `python harness.py --conditions memos-e1 --qa-workers 8 --memos-base-url http://127.0.0.1:8001 --out results/rev1-e1` |
| Multi-turn Hindsight | `python harness.py --conditions hindsight-e1 --qa-workers 8 --hs-base-url http://127.0.0.1:9100 --out results/eq-e1` |
| Multi-turn MemGPT-engine | `bash setup_memgpt_plugin.sh`, then `python harness.py --conditions memgpt-e1 --workers 8 --out results/rev1-e1` |
| Hermes grid | `bash setup_hermes_eval.sh` (a clean Hermes home with its built-in memory and extra tools off) and `python patch_hermes_oneshot_settings.py`, then `MODEL=... HERMES_REASONING=high CELLS=... bash run_backbone_hermes.sh` (its header lists the cells and what each needs on the host; every Hermes session has to record the reasoning setting asked for). The multi-turn cells reuse the stores the OpenClaw cells built; the Supermemory and MemOS stores were built again from the same histories for these runs, and the supplement compares what they return with the first-built ones. The control at Hermes's default effort: the same conditions with `--framework hermes` and no patch; its Mem0 cells run on freshly started local Mem0 servers, `--conditions mem0` on a pool and `--conditions mem0-e1 --workers 1` on one |
| Other backbones | `MODELS=... CELLS=... bash run_backbone_eq.sh` (its header lists the cells per host and the model registration); Mem0 single-turn on fresh servers: `MEM0_BASE_PORT=8421 bash memserver/run_mem0_pool.sh 7`, then `MODELS=... CELLS=mem0 PHASE=e0 MEM0_POOL_URLS=<the seven servers> OUT_PREFIX=results/eq-bbfresh bash run_backbone_eq.sh` |
| Matched search tool | `MODE=full CELLS=... bash run_matched_tool.sh`; Mem0: `CELLS=mem0-e1m` on one freshly started server |
| Shared embedder for Mem0 | Start the Mem0 servers with `MEM0_EMBEDDER=openai MEM0_EMBED_BASE_URL=http://127.0.0.1:11434/v1 MEM0_EMBED_MODEL=nomic-embed-text` (the embedder Supermemory and MemOS use, served by Ollama), then `--conditions mem0` and `--conditions mem0-e1 --workers 1` on the 360-question subset |
| Repeats | `PREFIX=results/eq-var REPS=3 CELLS="openclaw:memos openclaw:memos-e1" bash run_variance.sh` (MemOS) and the same with `CELLS="openclaw:mem0 openclaw:mem0-e1"` (Mem0, fresh servers for each repeat) |
| Oracle evidence | `python harness.py --conditions oracle-evidence --sample sample.jsonl --workers 16 --out results/rev1-oracle` |
| Version check | Under the other OpenClaw release: `MODELS=deepseek/deepseek-v4-flash CELLS="baseline-nohistory baseline-fullcontext" OUT_PREFIX=results/e13b bash run_backbone_eq.sh`, and the same with `CELLS="mem0 mem0-e1" OUT_PREFIX=results/e13c`; the released rows of a second Mem0 run with the guard are under `e13g` |
| Session dates | Mem0 single-turn on the LoCoMo histories of the sample, once as they are and once with each session's date inserted as its first turn: `MODELS=deepseek/deepseek-v4-flash CELLS=mem0 PHASE=e0 SAMPLE=<that file> bash run_backbone_eq.sh` |

Before a multi-turn cell, `e1_smoke.sh` runs a few questions and checks that tool calls succeed, memory is
retrieved and only memory tools are offered (`COND=mem0-e1 AGENT_MODEL=$AM bash e1_smoke.sh`).

### 6. Judge and analyse

```bash
JUDGE_PROVIDER=openrouter JUDGE_MODEL=anthropic/claude-haiku-4.5 ./rejudge.sh results/<dir>
ONLY_MISSING=1 JUDGE_PROVIDER=openrouter JUDGE_MODEL=anthropic/claude-haiku-4.5 ./rejudge.sh results/<dir>
```

The analysis scripts read a folder laid out like the results archive (`MC_BUNDLE_EXTRACT`).
`a6_costs.py` reads the single-turn sessions under `<out>/transcripts/` when they are there and the released
per-question usage files when they are not.

### 7. What a rerun will not reproduce exactly

Answers, extraction and judging are model calls, so scores move between runs: three full repeats of four cells
give a standard deviation of about 1.2 points on 197 questions and about 0.6 to 0.8 on the full 1,209
(`eval/analysis_rev/a9_noise.out`). Provider routing and prompt caching change token costs; the paper compares
cost only with full context under the same framework release (`eval/cost_rev/a6_release_check.py`).

A rebuilt store is not the store the runs read: Mem0 and Hindsight extract with a model, and the vectors of
Supermemory and MemOS depend on the version of the embeddings server. The stores of Hindsight, Supermemory and
MemOS as they stood after the last runs are kept as database files and are available from the authors on request;
Mem0 and MemGPT-engine build theirs inside each run.

### 8. Hardware, software, time and cost

| | |
|---|---|
| Hosts | Three Linux servers, `hostA`, `hostB`, `hostC`. `hostA`: 56 CPU cores, 1 TB RAM, Ubuntu 22.04. The harness is bound by the model provider's rate limits, not by local compute. A GPU is used only for the local embedding model of Supermemory and MemOS (`nomic-embed-text` through Ollama); without it their searches are much slower. |
| Frameworks | OpenClaw 2026.5.28 on `hostA` (the Mem0 cells of every backbone and the main backbone's baselines) and 2026.7.1-2 on `hostB` and `hostC` (all other OpenClaw cells). Hermes v0.19.0 (upstream commit `0fa5e41c`) on `hostA` (the reported cells of both models) and on `hostB` (the main backbone's control cells at Hermes's default effort). Python 3.10.12. |
| Memory systems | Mem0: `mem0ai` 2.0.14, `chromadb` 1.5.9, embedder all-MiniLM-L6-v2. Supermemory: self-hosted API server (package version 1.0.0), embedder nomic-embed-text. MemOS: MemoryOS 2.0.25, self-hosted, the same embedder instance. Hindsight: self-hosted daemon with its bundled embedder, fetched with the `latest` tag (version not recorded), PostgreSQL with pgvector. MemGPT-engine: workspace files with keyword search. |
| Models | Answering: DeepSeek V4 Flash; gpt-5.6-luna; Qwen3.8-27B (fp8 endpoint); Gemma-4-26B-A4B. Extraction inside Mem0 and Hindsight: `deepseek-chat`. Judge: Claude Haiku 4.5. One gateway account for all. |
| Answering time | The median agent-issued answer takes 17 s and the 99th percentile 144 s; the longest loop made 58 model calls. At eight questions in parallel a cell of 1,209 questions answers in about one to three hours. |
| Building the stores | Supermemory, MemOS and MemGPT-engine call no model at ingest. Mem0 and Hindsight extract with a model, which takes most of the wall-clock time of a run (hours for the largest MemoryAgentBench history). |
| Cost at the billed prices | Answering 1,000 questions with the main backbone: \$0.17 to \$0.95 under harness-issued retrieval, \$0.43 (Mem0) to \$6.88 (Hindsight) under agent-issued retrieval, \$0.98 or \$1.67 with full context (older or newer release). Building the stores of the 308 histories once: about \$8 for Mem0 and about \$244 for Hindsight. Judging: about a tenth of a cent per row. |

---

## Prerequisites

| Component | Install | Needed for |
|---|---|---|
| **Python ≥ 3.11** + `pip install -r requirements.txt` | — | data prep + local mem0/memos servers (harness itself needs no deps) |
| **OpenClaw** agent runtime | `curl -fsSL https://openclaw.ai/install.sh \| bash` | all conditions (the framework under test) |
| **Docker** | Docker Desktop / engine | supermemory (Postgres), memos (Neo4j+Qdrant), hindsight (pgvector) |
| **uv** | `pip install uv` | hindsight-embed daemon |
| **Ollama** + `nomic-embed-text` | `ollama pull nomic-embed-text` | supermemory + memos embeddings (**must be GPU** — see PIPELINE.md) |
| API keys (`.env`) | `DEEPSEEK_API_KEY` (agents+judge); `OPENAI_API_KEY`/`DASHSCOPE_API_KEY` for backbones served there | model calls |

Data: pull the published dataset (don't regenerate) — `sample.jsonl` = 1,811 instances / 6,653 QA:
```bash
python -c "from huggingface_hub import hf_hub_download; import shutil; \
  shutil.copy(hf_hub_download('daven3/memorycraft-bench','selected/sample.jsonl',repo_type='dataset'),'eval/sample.jsonl')"
```

---

## Script inventory (`eval/`)

### Core harness (pure stdlib)
| script | what it does |
|---|---|
| `harness.py` | the evaluator: per-(condition × instance) reset → ingest → recall/loop → score. Conditions, parallelism, `--framework`, resume, trace capture. |
| `e1_trace.py` | parses `AgentTrace` from OpenClaw session jsonl (usage, turns, tool calls/results). Run standalone on a session file to inspect token fields. |
| `frameworks.py` | framework-invocation seam — `openclaw` native; `hermes`/`jiuwen` via `HERMES_CMD`/`JIUWEN_CMD` stdin command templates. |
| `sample.py` | build `sample.jsonl` from the unified benchmarks (stratified). Skip if using the published dataset. |

### Providers + the clean eval agent
| script | what it does |
|---|---|
| `setup_deepseek.sh` / `setup_openai.sh` / `setup_qwen.sh` | register the DeepSeek / GPT-5.5 / Qwen provider in OpenClaw. Model refs: `deepseek/deepseek-chat`, `openai/gpt-5.5`, `qwen/qwen3-32b`. |
| `setup_eval_agent.sh` | create the neutralized `mc-eval` agent (no persona; tool-averse for clean E0). |

### Per-backend plugin setup (E1 needs the plugin; E0 direct-recall does not)
| script | backend |
|---|---|
| `setup_mem0_plugin.sh` | mem0 OpenClaw plugin → mem0 server |
| `setup_hindsight_external.sh` | hindsight plugin → external pgvector |
| `setup_supermemory.sh` | supermemory Docker server (+ plugin config) |
| `setup_memos_plugin.sh` | memos plugin → MemOS server (relink for the `memos_search` wrapper) |

### Backend servers (`eval/memserver/`) — start in your own shell
| script | what it does |
|---|---|
| `run_mem0_pool.sh N` | pool of N mem0 REST servers (`:8420+`, own Chroma store each) |
| `run_pgvector.sh` | external pgvector Postgres in Docker (`:5455`) for hindsight |
| `run_hindsight_pool.sh N` | pool of N hindsight-embed daemons (`:9077+` / `:9100+`) |
| `run_ollama_gpu.sh` | Ollama embedder forced onto GPU (`:11500`) — **mandatory** for supermemory/memos |
| `setup_memos_server.sh` | bring up MemOS (Neo4j+Qdrant+clone+install) → server on `:8001` |
| `run_memos_shim.sh` / `memos_shim.py` | legacy cloud→local MemOS shim (`:8421`) — not needed by the current harness |
| `mem0_server.py` | the local mem0 REST server (started by the pool script) |
| `run_server.sh` / `run_hindsight_daemon.sh` / `smoke_memos.sh` | venv bootstrap · single hindsight daemon · MemOS smoke test |

### Turnkey run scripts
| script | runs |
|---|---|
| `run_baselines_full.sh [W]` | both baselines (no backend) |
| `run_mem0_full.sh [N]` / `run_hindsight_full.sh [N]` / `run_supermemory_full.sh [W]` / `run_memos_full.sh [W]` / `run_memgpt_full.sh [W]` | that backend, E0 direct-recall (starts pool where applicable) |
| `run_e0_all_frameworks.sh <fw> [conds]` | the full E0 set on one framework → `results/e0-<fw>/` |
| `e1_smoke.sh` | tiny E1 run + token-field/tool-call health check |

### Judge + analysis / recovery
| script | what it does |
|---|---|
| `run_judge.sh [provider] [W]` | rejudge all saved rows → `results/result_all.md` |
| `locomo_report.py` | LoCoMo-specific breakdown |
| `mark_ingest_failures.py <cond>` | flag instances whose ingest 500'd → `ok=false` (so rerun catches them) |
| `retry_failures.py` / `rerun_failures.sh <cond>` | re-run only failed/missing QA |

### Memory-system plugins (`mem_sys/`)
`openclaw-memory-mem0` · `openclaw-supermemory` · `MemOS-Cloud-OpenClaw-Plugin`
(+ `lib/native-tools.js` `memos_search` wrapper) · `hindsight` · `MemGPT` ·
**`mc-e1-probe`** (no-backend probe proving the E1 tool loop). Each plugin's tool
must be declared under manifest **`contracts.tools`** (read tool = required; writes =
optional) — see E1_README.md.

---

## Reproduction flow

```bash
# 1. env
source ~/anaconda3/etc/profile.d/conda.sh && conda activate mc   # or your env
export PATH="$HOME/.openclaw/bin:$PATH"
cd eval && set -a && . ./.env && set +a
pip install -r ../requirements.txt        # data + local-server deps (harness needs none)

# 2. providers + agent
bash setup_deepseek.sh && bash setup_eval_agent.sh
openclaw plugins disable memory-core      # OpenClaw built-in memory (contaminates baselines)

# 3. E0 — the zero point (baselines need no backend; memory conds need their server up)
bash run_baselines_full.sh 32
bash run_mem0_full.sh 8    # etc. per backend (start server first, one at a time)
#   cross-framework:  bash run_e0_all_frameworks.sh openclaw

# 4. E1 — native-tool agent loop (OpenClaw; re-install patched plugins so contracts.tools loads)
python harness.py --conditions mem0-e1 --framework openclaw --all-qa --no-judge \
  --resume --workers 16 --qa-workers 2 --out results        # then hindsight-e1, supermemory-e1, memos-e1

# 5. judge + tables
bash run_judge.sh deepseek 32 && cat results/result_all.md
```

**Reproducibility invariants:** transcripts saved by default (`results/*/transcripts/`);
`--resume` + incremental writes make runs restartable; one judge for every file, from a different
family than the answer models (the paper: Claude Haiku 4.5); framework self-improvement disabled; sample
alignment (score only the intersection completed in all conditions). For the run-to-run spread the paper
repeats four cells three times in full (section 7 above).
