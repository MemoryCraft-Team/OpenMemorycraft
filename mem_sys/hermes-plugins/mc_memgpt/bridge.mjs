// MemoryCraft: run openclaw-memory-engine's OWN tool implementations outside OpenClaw, for
// the Hermes provider mc_memgpt (same directory). memory-engine is an OpenClaw-only plugin;
// rather than re-implement its tools in Python, this loads its index.js, calls its real
// register() with a stub plugin API, and executes the tool objects it registers. Hermes
// therefore searches with exactly the code OpenClaw runs (hybridSearch etc.), on the same
// archival files.
//
// Protocol on stdin/stdout, one JSON object per line:
//   first line out : {"tools":[{name, description, parameters}, ...]}   (minus MC_MEMGPT_DENY)
//   in             : {"id": 1, "name": "archival_search", "args": {...}}
//   out            : {"id": 1, "text": "...", "isError": false}   or {"id": 1, "error": "..."}
// Anything memory-engine prints goes to stderr. Env: MC_MEMGPT_INDEX (path to its index.js),
// OPENCLAW_WORKSPACE (the instance workspace; memory-engine's own fallback when the agent
// id is not an OpenClaw agent), MC_MEMGPT_DENY (comma list, = harness PLUGIN_TOOL_DENY).
import { pathToFileURL } from "node:url";
import readline from "node:readline";

const send = (o) => process.stdout.write(JSON.stringify(o) + "\n");
for (const k of ["log", "info", "warn", "debug", "error"]) {
  console[k] = (...a) => process.stderr.write(a.map(String).join(" ") + "\n");
}

const index = process.env.MC_MEMGPT_INDEX;
const ws = process.env.OPENCLAW_WORKSPACE;
const deny = new Set((process.env.MC_MEMGPT_DENY || "").split(",").map((s) => s.trim()).filter(Boolean));
if (!index || !ws) {
  send({ fatal: "MC_MEMGPT_INDEX and OPENCLAW_WORKSPACE must be set" });
  process.exit(2);
}

const entry = (await import(pathToFileURL(index).href)).default;
const regs = [];
const noop = () => undefined;
const api = new Proxy(
  {
    registerTool: (tool) => regs.push(tool),
    registerHook: noop,   // memory-engine's message:received auto-capture: OpenClaw never fires
    on: noop,             // it for `openclaw agent` runs (E6 workspaces hold only mc-ingest records)
    logger: { info: noop, warn: noop, error: noop, debug: noop },
    pluginConfig: {},
    config: {},
  },
  { get: (t, k) => (k in t ? t[k] : noop) },
);
entry.register(api);

// OpenClaw builds a plugin's tools per run from these factories with a context naming the
// agent; memory-engine resolves that agent's workspace from ~/.openclaw/openclaw.json. Here
// there is no OpenClaw agent: withAgent() falls back to ctx.workspaceDir as the id, which
// matches no configured agent, so resolveWorkspace() lands on OPENCLAW_WORKSPACE.
const ctx = { workspaceDir: ws };
const tools = new Map();
for (const r of regs) {
  const t = typeof r === "function" ? r(ctx) : r;
  if (t && t.name && !deny.has(t.name)) tools.set(t.name, t);
}
send({
  tools: [...tools.values()].map((t) => ({
    name: t.name,
    description: t.description || "",
    parameters: t.parameters || { type: "object", properties: {} },
  })),
});

let n = 0;
for await (const line of readline.createInterface({ input: process.stdin })) {
  let req;
  try { req = JSON.parse(line); } catch { continue; }
  const t = tools.get(req.name);
  if (!t) { send({ id: req.id, error: `unknown or withheld tool: ${req.name}` }); continue; }
  try {
    const res = await t.execute(`mc-${++n}`, req.args || {});
    const text = (res?.content || []).filter((c) => c?.type === "text").map((c) => c.text).join("\n");
    send({ id: req.id, text, isError: Boolean(res?.isError) });
  } catch (e) {
    send({ id: req.id, error: String(e?.message || e) });
  }
}
process.exit(0);
