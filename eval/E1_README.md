# Agent-issued retrieval (E1): how it runs

The two regimes differ in **one thing: who issues retrieval.** The paper calls them harness-issued and agent-issued
retrieval; code, conditions and file names say E0 / E1 or `single` / `multi`.

| | harness-issued (E0, `single`) | agent-issued (E1, `multi`) |
|---|---|---|
| retrieval issuer | **harness** (the question, verbatim) | **agent** (decides what to search for) |
| retrieval count | fixed, one | the agent decides |
| memory exposure | recalled text put into the prompt | the memory system's **own tools**, which the agent calls |
| model calls | 1 | a loop until a plain-text answer |
| framework role | prompt assembly only | full loop control |
| recorded | latency, what was injected | the full `AgentTrace` (turns, retrievals, tool calls, tokens by cache status) |

## Conditions

| regime | conditions |
|---|---|
| harness-issued | `mem0` · `hindsight` · `supermemory` · `memos` · `memgpt-e0` |
| agent-issued | `mem0-e1` · `hindsight-e1` · `supermemory-e1` · `memos-e1` · `memgpt-e1` |

`memgpt-e0` puts MemGPT-engine on **harness-issued** keyword recall (not its agentic tools), so that its
harness-issued cell is comparable with the other systems'.

`memos-e1`: the MemOS plugin ships **hook-only** (no agent tool), so a `memos_search` tool was added
(`mem_sys/MemOS-Cloud-OpenClaw-Plugin/lib/native-tools.js`, switched on by the plugin setting `nativeTools: true`).
It queries the self-hosted `/product/search` at the per-history `memCubeId` that the harness sets, so the tool
recalls exactly what was ingested.

## What an agent-issued cell does

1. **Enables the system's plugin** (`ensure_memory_plugins`) instead of running without plugins.
2. **Switches off hidden injection** (`set_native_tool_mode`): the plugin's automatic recall and capture hooks are
   off, so memory reaches the prompt *only* through a tool call that the trace records.
3. **Locks the tools down**: the agent is offered the memory system's own tools and nothing else (the rows record
   what each session was offered and what it used: `tool_audit`, `trace.offered_tools`). The system's tools include
   those that write to the store; the agent keeps them, and the trace counts the calls
   (`trace.write_call_count`).
4. **Ingests** with the same direct path as the harness-issued cells (only the query path differs).
5. **Runs the agent loop** with a prompt that does not name a plugin ("use your memory tools…").
6. **Parses the `AgentTrace`** (`e1_trace.py`) from the framework's output and its session file and stores it
   under `row["trace"]`.

Under Hermes the same conditions run through the Hermes memory providers in `mem_sys/hermes-plugins/`
(`bash setup_hermes_eval.sh`; launcher `run_backbone_hermes.sh`).

## OpenClaw: how a plugin's tool reaches the agent

For the agent to actually SEE a plugin's memory tool, OpenClaw needs **two** things; registration alone is not
enough:

1. **Register** the tool in the plugin's `index` through `api.registerTool({name, description, parameters, execute})`.
2. **Declare** it in the manifest under **`contracts.tools` as an array of name strings**:
   ```json
   { "contracts": { "tools": ["memory_recall"] } }
   ```
   A top-level `"tools"` key (or objects instead of strings) is a legacy format and is silently removed
   (`openclaw doctor` reports *"removed legacy tools (kept contracts.tools)"*): the tool then never reaches the
   agent.

Other ways a tool goes missing: its name clashes with a core tool (see the plugin diagnostics), or it is marked
optional in `toolMetadata` and not on an allow list. `COND=probe-e1 bash e1_smoke.sh` checks the tool loop with a
tiny plugin that needs no backend (`mem_sys/mc-e1-probe`).

## Prerequisites

Agent-issued recall is done **by the plugin**, so the plugin must point at the **same backend the harness
ingested into**. Run the matching set-up first, and **re-install a plugin after editing its manifest**
(`openclaw plugins install <path> --link`) so that OpenClaw reads `contracts.tools` again:

- `mem0-e1` → `bash setup_mem0_plugin.sh` (plugin `baseUrl` = `--mem-base-url`)
- `hindsight-e1` → `bash setup_hindsight_external.sh` (the harness pins the bank per history)
- `supermemory-e1` → `bash setup_supermemory.sh` (plugin points at `--sm-base-url`)
- `memos-e1` → `bash setup_memos_plugin.sh` after the MemOS server is up (`--memos-base-url`)
- `memgpt-e1` → `bash setup_memgpt_plugin.sh` (workspace memory)

Run **one agent-issued condition at a time** per host: the plugin slot is global.

## Run

The command of every cell of the paper, with its worker settings, is in [`REPRODUCE.md`](../REPRODUCE.md),
section 5. Before a cell, `e1_smoke.sh` runs a few questions and checks that tool calls succeed, that memory is
retrieved and that only memory tools are offered:

```bash
COND=mem0-e1 AGENT_MODEL=$AM bash e1_smoke.sh
```

## Verify the token fields before trusting cost

`e1_trace.py` recognises token usage under a **union** of known key spellings. After the first agent-issued
question on a new framework release, look at one saved session:

```bash
python e1_trace.py results/<out>/transcripts/openclaw/mem0-e1/sessions/<session id>.jsonl
```

- If `usage_found` is false or the token counts are all 0, the token keys do not match: add the real spellings
  to the `*_KEYS` sets at the top of `e1_trace.py` and run the condition again (the trace is parsed at run time).
- Confirm `retrieval_call_count > 0`. If it is 0 the agent is not calling the tool (automatic recall may still be
  on, or the tool's name is not in `MEMORY_TOOL_NAMES`).

This checks that the framework exposes per-call token accounting split by cache status. Without it, cost can only
be approximated by the turn count.
