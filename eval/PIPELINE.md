# MemoryCraft — Setting Up a New Server

Provision → data → providers → **start backends** → run → judge. The harness itself is pure-stdlib Python
(no pip dependencies); everything heavy is either a model **API** or a **local backend server** you start.

> How the released results were produced (models, judge, retrieval settings, the command of every cell) is in
> [`REPRODUCE.md`](../REPRODUCE.md), section *Protocol of the released results*. This file covers what that section
> assumes: a machine with the backends installed and running.

> The machine is never the bottleneck; the model provider's rate limits are. Run **one memory backend condition
> at a time** per host. On a shared machine never stop processes by a blanket pattern such as `pkill node`: each
> stop command below names one specific process.

Everything runs from `eval/` inside a conda environment (here `mc`). Prefix shells with:
```bash
source ~/anaconda3/etc/profile.d/conda.sh && conda activate mc
export PATH="$HOME/.openclaw/bin:$PATH"            # or wherever the openclaw binary lives
cd eval && set -a && . ./.env && set +a            # loads the API keys, see .env.example
```

---

## Stage 0 — OS prerequisites (install once)

| tool | why | note |
|---|---|---|
| **conda** (miniconda) | the `mc` env for harness + servers | `conda create -n mc python=3.11 -y` |
| **OpenClaw** | the first agent framework, with its memory plugins | `curl -fsSL https://openclaw.ai/install.sh \| bash` (needs Node ≥ 20) |
| **Hermes** | the second agent framework | upstream v0.19.0 (commit `0fa5e41c`); `bash setup_hermes_eval.sh` builds the clean eval home |
| **Docker** | MemOS (Neo4j + Qdrant), Supermemory (Postgres), Hindsight's pgvector | the user must be in the `docker` group |
| **uv** | runs Hindsight's `hindsight-embed` daemon | `pip install uv` |
| **Ollama** | local embeddings for Supermemory and MemOS | `ollama pull nomic-embed-text`; **must run on a GPU** (see Stage 3) |
| **GPU driver + CUDA** | embedding throughput | start Ollama with `memserver/run_ollama_gpu.sh`, which checks that the GPU is really used |

Python dependencies for the **servers** (the harness needs none):
`pip install -r memserver/requirements.txt -r ../data_prep/requirements.txt` into `mc`.

`.env` (git-ignored; see `.env.example`): the paper's runs used one OpenRouter key for the answering models, the
extraction model inside Mem0 and Hindsight, and the judge. `DEEPSEEK_API_KEY`, `OPENAI_API_KEY` or
`DASHSCOPE_API_KEY` are needed only if you register those providers directly.

---

## Stage 1 — Code and data

```bash
git clone https://github.com/MemoryCraft-Team/OpenMemorycraft && cd OpenMemorycraft
# the published sample (1,811 histories, 6,653 questions over the five benchmarks)
python -c "from huggingface_hub import hf_hub_download; import shutil; \
  shutil.copy(hf_hub_download('daven3/memorycraft-bench','selected/sample.jsonl',repo_type='dataset'),'eval/sample.jsonl')"
# the aligned question set of the paper: 308 histories, 1,209 questions; prints its MD5
python eval/make_v1_sample.py          # reads eval/question_set_v1.json -> eval/sample_e1_rev1.jsonl
```

Regenerating the sample from the raw benchmarks is not needed; `data_prep/` holds the normalisation and sampling
scripts for those who want to.

---

## Stage 2 — Providers and the clean eval agent

```bash
cd eval
export AM=openrouter/deepseek/deepseek-v4-flash
bash setup_openrouter.sh        # registers the OpenRouter provider and the models named in OR_MODELS (see its header)
bash setup_eval_agent.sh        # creates the neutral 'mc-eval' OpenClaw agent
bash setup_hermes_eval.sh       # only for Hermes: a clean Hermes home, its built-in memory and extra tools off
```

`setup_deepseek.sh`, `setup_openai.sh` and `setup_qwen.sh` register those providers directly instead of through
OpenRouter; the paper's runs did not use them.

---

## Stage 3 — The start matrix (what to start before each condition)

Both baselines need nothing. Under harness-issued retrieval (`single`, E0) the harness calls the backend over HTTP
and puts the result into the prompt, so you start the **server or pool** but do **not** need the framework's
plugin. Under agent-issued retrieval (`multi`, E1) the agent calls the memory system as a tool, so the **plugin**
is needed as well. Start **one backend at a time**.

| condition | start (from `eval/memserver` unless noted) | port(s) | health / stop |
|---|---|---|---|
| **baseline-fullcontext / -nohistory** | nothing | — | — |
| **mem0** | `bash run_mem0_pool.sh 8` | 8420..8427 | stop: `pkill -f "uvicorn mem0_server"` |
| **hindsight** | `bash run_pgvector.sh` **then** `bash run_hindsight_pool.sh 8` | pgvector 5455; daemons from 9100 (`HS_BASE_PORT` moves the base) | `curl :9100/health`; stop: `docker rm -f mc-pgvector` + `pkill -f HindsightServer` |
| **supermemory** | `bash run_ollama_gpu.sh` (**GPU**) **then** `bash ../setup_supermemory.sh` (Docker API) | Ollama 11500; API 8787 | `curl :8787/health`; stop: `docker compose … down` + stop the Ollama you started |
| **memos** | `bash run_ollama_gpu.sh` (**GPU**) **then** `bash setup_memos_server.sh` → start the MemOS server it prints | Neo4j 7474/7687, Qdrant 6333, MemOS **8001**, Ollama 11500 | `curl :8001/docs`; the shim (`run_memos_shim.sh`) is **not** needed: the harness talks to `/product/*` directly |
| **memgpt-e0 / memgpt-e1** | nothing (memory is local workspace files) | — | — |

> **A GPU is needed for the Supermemory and MemOS embeddings.** On a CPU their searches time out on the longer
> histories. `run_ollama_gpu.sh` verifies the GPU through `nvidia-smi`. Mem0 and Hindsight do their **extraction**
> through the model API; only the **embeddings** of Supermemory and MemOS go to Ollama.

For agent-issued cells also install the plugin and point it at the same backend:
`bash setup_mem0_plugin.sh` · `bash setup_hindsight_external.sh` · `bash setup_supermemory.sh` ·
`bash setup_memos_plugin.sh` · `bash setup_memgpt_plugin.sh`. See [`E1_README.md`](E1_README.md).

---

## Stage 4 — Run

The command of every cell of the paper is in [`REPRODUCE.md`](../REPRODUCE.md), section 5. Shortcuts for the
harness-issued cells of one backend, each of which starts its own pool where it needs one:

```bash
bash run_baselines_full.sh 32
bash run_mem0_full.sh 8
bash run_hindsight_full.sh 8
bash run_supermemory_full.sh 8    # needs Ollama on the GPU and the Docker API already up
bash run_memos_full.sh 8          # needs the MemOS server already up
bash run_memgpt_full.sh 32
bash run_e0_all_frameworks.sh openclaw     # the harness-issued set on one framework
```

Launchers for whole grids: `run_backbone_eq.sh` (the twelve cells of another model under OpenClaw),
`run_backbone_hermes.sh` (the twelve cells of a model under Hermes), `run_matched_tool.sh` (every system behind one
search tool), `run_variance.sh` (full repeats). Their headers say what each needs.

Transcripts are saved by default: every run writes `results/<out>/transcripts/<framework>/<condition>/…`
(`--no-save-transcripts` turns it off). Rows are written as they finish and every launcher uses `--resume`, so a
run can be stopped and continued.

---

## Stage 5 — Judge and outputs

Predictions are saved, so judging is a separate pass that can be repeated:
```bash
JUDGE_PROVIDER=openrouter JUDGE_MODEL=anthropic/claude-haiku-4.5 ./rejudge.sh results/<dir>
ONLY_MISSING=1 JUDGE_PROVIDER=openrouter JUDGE_MODEL=anthropic/claude-haiku-4.5 ./rejudge.sh results/<dir>
```
Outputs: `results/<dir>/<condition>.jsonl` (one row per question, with `framework` and, for agent-issued cells,
`trace`), `summary.md`, `transcripts/<framework>/<condition>/`.

---

## Stage 6 — Sanity checks (before trusting anything)

A hit here is a **bug to fix, not a finding**:

1. **Full context far above no history.** If not, the reference has collapsed (model too small, long inputs
   dropped, judge broken). Stop.
2. **Harness-issued scores agree across frameworks** within a few points. A larger gap means the two frameworks
   do not see the same prompt (check the number of results and what was injected).
3. **Token fields verified** (`python e1_trace.py <a saved session jsonl>`, see `E1_README.md`), and tool calls
   succeed: a model and framework whose tool calls succeed less than 90% of the time measures a model defect, not
   a memory effect.
4. **Row counts match across conditions.** A condition with far fewer rows has dropped questions silently. Score
   only the questions every compared condition answered.
5. **`bash preflight.sh`** runs one history and one question through every condition and checks that memory
   really comes back.

---

## Stop everything (shared machine: specific targets only)
```bash
pkill -f "uvicorn mem0_server"   ; pkill -f HindsightServer ; pkill -f hindsight-embed
docker rm -f mc-pgvector
# supermemory / memos: `docker compose … down` in their folders; stop the Ollama on :11500 that you started
```
