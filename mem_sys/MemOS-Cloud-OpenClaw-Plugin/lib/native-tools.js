// Native-tool wrapper so MemOS can join the E1 (agent-directed) regime.
//
// The stock plugin is HOOK-ONLY: it auto-injects recalled memories in a
// before_prompt_build hook. That is E0-shaped — the harness/host decides when to
// retrieve, not the agent. E1 requires the AGENT to call a memory tool itself
// inside the loop, so this registers a `memos_search` tool.
//
// It talks to the SAME MemOS server the eval ingested into — the self-hosted
// /product/search endpoint (mirrors eval/harness.py `memos_search`), keyed by the
// per-instance `memCubeId` the harness sets in this plugin's config before each
// instance. That guarantees the tool recalls exactly what was written for the
// current instance (per-cube isolation, like hindsight's bankId).
//
// Enable by setting the plugin config `nativeTools: true` (and typically
// `recallEnabled: false` so recall isn't ALSO auto-injected — that is what
// harness.py `set_native_tool_mode` does).

const DEFAULT_BASE = "http://127.0.0.1:8001";
const DEFAULT_USER = "00000000-0000-4000-8000-000000000001"; // matches harness MEMOS_USER_ID

function resolveNativeCfg(pluginConfig) {
  const c = pluginConfig || {};
  return {
    baseUrl: String(c.baseUrl || DEFAULT_BASE).replace(/\/+$/, ""),
    userId: c.userId || DEFAULT_USER,
    memCubeId: c.memCubeId || c.mem_cube_id || null,
    topK: Number.isFinite(c.recallLimit) ? c.recallLimit : 5,
  };
}

async function memosSearch(cfg, query, topK) {
  const limit = topK || cfg.topK;
  const res = await fetch(`${cfg.baseUrl}/product/search`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({
      query: String(query || "").slice(0, 4000),
      user_id: cfg.userId,
      mem_cube_id: cfg.memCubeId,
      top_k: limit,
    }),
  });
  if (!res.ok) throw new Error(`MemOS /product/search -> HTTP ${res.status}`);
  const out = await res.json();
  const data = out && typeof out === "object" && out.data ? out.data : out;
  const mems = [];
  for (const grp of data?.text_mem || []) {
    for (const m of grp?.memories || []) {
      const t = m?.memory;
      if (typeof t === "string" && t.trim()) mems.push(t.trim());
    }
  }
  return [...new Set(mems)].slice(0, limit);
}

// parameters is a plain JSON Schema object (TypeBox's Type.Object produces the
// same shape) so this needs no @sinclair/typebox dependency.
export function registerNativeMemoryTools(api) {
  const log = api.logger ?? console;
  api.registerTool({
    name: "memos_search",
    label: "Search MemOS",
    description:
      "Search long-term MemOS memory for facts and context relevant to the user's question. Call this before answering when the answer may depend on earlier conversations.",
    parameters: {
      type: "object",
      properties: {
        query: { type: "string", description: "Search query" },
        top_k: {
          type: "number",
          description: "Maximum number of results (default 5)",
          minimum: 1,
          maximum: 20,
        },
      },
      required: ["query"],
    },
    async execute(toolCallId, params) {
      const cfg = resolveNativeCfg(api.pluginConfig);
      if (!cfg.memCubeId) {
        return {
          content: [
            { type: "text", text: "MemOS memCubeId is not configured; no memory to search." },
          ],
        };
      }
      try {
        const mems = await memosSearch(cfg, params?.query, params?.top_k);
        const text = mems.length
          ? mems.map((m) => `- ${m}`).join("\n")
          : "No relevant memories found.";
        return { content: [{ type: "text", text }] };
      } catch (err) {
        log.warn?.(`[memos-cloud] memos_search failed: ${String(err)}`);
        return {
          content: [{ type: "text", text: `Memory search failed: ${String(err)}` }],
          isError: true,
        };
      }
    },
  });
  log.info?.("[memos-cloud] registered native tool: memos_search (E1 agent-directed recall)");
}
