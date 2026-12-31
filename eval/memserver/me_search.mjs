// MemoryCraft single-turn (E0) recall for MemGPT (openclaw-memory-engine 5.3.0): run
// memory-engine's OWN search once and print the hits as JSON. hybridSearch (lib/search.js)
// is the function its `archival_search` tool calls, with the same top_k rule
// (min(top_k || DEFAULT_TOP_K, MAX_TOP_K) = default 5, max 20), so the single-turn column
// retrieves with the code the multi-turn agent uses. Until 22 Nov the harness used its own
// word-overlap stand-in instead.
//
//   node me_search.mjs <memory-engine index.js> <workspace>   (stdin: {"query": "...", "top_k": 5})
//   stdout: {"top_k": 5, "hits": [{"id": "...", "content": "..."}, ...]}
//
// hybridSearch writes access stats (last_accessed, access_count) back to archival.jsonl,
// and the access bonus feeds later rankings. The harness therefore points <workspace> at a
// throwaway copy per question, so one question's search cannot reorder another's. Run it
// without OPENAI_API_KEY: memory-engine then embeds nothing and searches by keyword, as in
// every E1 run (it only embeds via api.openai.com).
import { pathToFileURL } from "node:url";
import { dirname, join } from "node:path";
import { readFileSync } from "node:fs";

for (const k of ["log", "info", "warn", "debug", "error"]) {
  console[k] = (...a) => process.stderr.write(a.map(String).join(" ") + "\n");
}

const [index, ws] = process.argv.slice(2);
if (!index || !ws) {
  process.stderr.write("usage: node me_search.mjs <memory-engine index.js> <workspace>\n");
  process.exit(2);
}
const req = JSON.parse(readFileSync(0, "utf8"));
const lib = (f) => pathToFileURL(join(dirname(index), "lib", f)).href;
const { hybridSearch } = await import(lib("search.js"));
const { DEFAULT_TOP_K, MAX_TOP_K } = await import(lib("paths.js"));

const k = Math.min(req.top_k || DEFAULT_TOP_K, MAX_TOP_K);
const hits = await hybridSearch(ws, String(req.query || ""), k);
process.stdout.write(JSON.stringify({
  top_k: k,
  hits: hits.map((r) => ({ id: r.id || "", content: r.content || "" })),
}) + "\n");
