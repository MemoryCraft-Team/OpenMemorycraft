// Minimal probe plugin: registers ONE memory tool via plain top-level
// api.registerTool (the same pattern mem0/supermemory use, which DOES surface to
// the agent — unlike memory-engine's withAgent-gated tools). Its execute returns a
// canned response, so the E1 agent-loop can be confirmed end-to-end WITHOUT any
// backend server. If the agent calls `memory_recall` (retrieval_call_count > 0,
// tool_success 100%), the native-tool E1 mechanism is proven for the real plain
// registerTool backends.
export default {
  id: "mc-e1-probe",
  name: "AMU E1 Probe",
  description: "Minimal plain-registerTool memory tool to confirm the E1 agent-loop.",

  register(api) {
    const log = api.logger ?? console;
    api.registerTool({
      name: "memory_recall",
      label: "Recall Memory",
      description:
        "Search long-term memory for facts relevant to the user's question. Call this before answering when the answer may depend on earlier information.",
      parameters: {
        type: "object",
        properties: {
          query: { type: "string", description: "Search query" },
        },
        required: ["query"],
      },
      async execute(toolCallId, params) {
        const q = (params && params.query) || "";
        return {
          content: [
            {
              type: "text",
              text: `MEMORY(probe) for "${q}": [E1-PROBE-OK] the agent successfully called the memory tool.`,
            },
          ],
        };
      },
    });
    log.info?.("[mc-e1-probe] registered tool: memory_recall (plain registerTool)");
  },
};
