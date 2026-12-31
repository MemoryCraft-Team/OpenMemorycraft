// mc-matched-recall: ONE neutral memory tool for every memory system (ablation E16,
// the same tool name, description and prompt for every system).
//
// In the main multi-turn grid each system answers through its own plugin, so the tool
// name, description, parameters, result format and default size differ by system
// (memory_recall / supermemory_search / memos_search / agent_knowledge_recall /
// archival_search). Here every system gets the same tool: same name, same description,
// one `query` parameter, no size knob, and a result rendered exactly like the
// single-turn MEMORIES block. execute() forwards the query to the harness
// (eval/harness.py, MatchedRecall), which runs that system's single-turn recall for the
// current instance: same k, score cut and token limit. So this arm differs from the
// single-turn arm only in who writes the query and how often it is sent.
//
// No hooks: nothing is injected automatically and nothing is written back.
//
// Endpoint: config `endpoint` if set, else the MC_MATCHED_RECALL_URL environment
// variable, which the harness sets before it starts `openclaw agent --local` (the agent
// process inherits it, the same way the Supermemory plugin gets SUPERMEMORY_BASE_URL).
//
// The session id is read from this process's argv (`--session-id <sid>`, how the
// harness starts every question) and sent with the query, so the harness can check
// that the call belongs to the instance being served and file it under the right row.

const TOOL_NAME = "search_memory";
const DESCRIPTION =
  "Search long-term memory for facts relevant to the user's question. Call this before answering when the answer may depend on earlier information.";
const DEFAULT_URL = "http://127.0.0.1:8977";
// MemOS search retries on an empty cold cube and Hindsight recall may take up to 120 s;
// stay above both so a slow backend reads as slow, not as a failed call.
const TIMEOUT_MS = 300_000;

export function resolveEndpoint(pluginConfig, env = process.env) {
  const c = pluginConfig || {};
  return String(c.endpoint || env.MC_MATCHED_RECALL_URL || DEFAULT_URL).replace(/\/+$/, "");
}

export function sessionIdFromArgv(argv = process.argv) {
  for (let i = 0; i < argv.length; i++) {
    const a = String(argv[i]);
    if (a === "--session-id" && i + 1 < argv.length) return String(argv[i + 1]);
    if (a.startsWith("--session-id=")) return a.slice("--session-id=".length);
  }
  return null;
}

function failed(message) {
  return { content: [{ type: "text", text: `Memory search failed: ${message}` }], isError: true };
}

export default {
  id: "mc-matched-recall",
  name: "MemoryCraft matched recall",
  description: "One neutral memory tool for every memory system (MemoryCraft ablation E16).",

  register(api) {
    const log = api.logger ?? console;
    api.registerTool({
      name: TOOL_NAME,
      label: "Search Memory",
      description: DESCRIPTION,
      // plain JSON Schema (as mc-e1-probe and the MemOS wrapper), no typebox dependency
      parameters: {
        type: "object",
        properties: {
          query: { type: "string", description: "Search query" },
        },
        required: ["query"],
      },
      async execute(toolCallId, params) {
        const query = String(params?.query ?? "").trim();
        if (!query) return failed("empty query");
        const url = `${resolveEndpoint(api.pluginConfig)}/recall`;
        const ctl = new AbortController();
        const timer = setTimeout(() => ctl.abort(), TIMEOUT_MS);
        try {
          const res = await fetch(url, {
            method: "POST",
            headers: { "content-type": "application/json" },
            body: JSON.stringify({
              query,
              session_id: sessionIdFromArgv(),
              tool_call_id: toolCallId ?? null,
            }),
            signal: ctl.signal,
          });
          let body = {};
          try {
            body = await res.json();
          } catch {
            body = {};
          }
          if (!res.ok || body.error) {
            throw new Error(body.error || `HTTP ${res.status} from ${url}`);
          }
          return { content: [{ type: "text", text: String(body.text ?? "") }] };
        } catch (err) {
          log.warn?.(`[mc-matched-recall] ${TOOL_NAME} failed: ${String(err?.message || err)}`);
          return failed(String(err?.message || err));
        } finally {
          clearTimeout(timer);
        }
      },
    });
    log.info?.(`[mc-matched-recall] registered tool: ${TOOL_NAME}`);
  },
};
