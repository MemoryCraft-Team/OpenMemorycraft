#!/usr/bin/env python3
"""Offline test of E16's matched tool: mc-matched-recall's search_memory <-> the harness
endpoint (MatchedRecall), with a stub backend. No OpenClaw, no memory server, no API key.

    python3 test_matched_tool.py        # needs node (>= 18) on PATH

Checks: the tool's manifest/name/description; the result text equals the single-turn
MEMORIES block; the session id read from argv files the call under the right row; a call
from another instance, between instances, with an empty query or a failing backend comes
back as a failed tool call (isError); and the trace parser counts search_memory as a
retrieval with its result size.
"""
import json
import os
import subprocess
import sys
import tempfile
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import harness  # noqa: E402
from e1_trace import parse_agent_trace, RETRIEVAL_TOOL_NAMES, MEMORY_TOOL_NAMES  # noqa: E402

PLUGIN = HERE.parent / "mem_sys" / "mc-matched-recall"
DRIVER = r"""
import { pathToFileURL } from "node:url";
const mod = await import(pathToFileURL(process.env.PLUGIN_INDEX).href);
const plugin = mod.default;
let tool = null;
plugin.register({ pluginConfig: {}, logger: { info() {}, warn() {} },
                  registerTool(t) { tool = t; } });
const out = { id: plugin.id, name: tool.name, description: tool.description,
              params: tool.parameters, results: [] };
for (const q of JSON.parse(process.env.QUERIES)) {
  out.results.push(await tool.execute("call-" + out.results.length, { query: q }));
}
console.log(JSON.stringify(out));
"""


def run_node(queries, sid, url):
    with tempfile.TemporaryDirectory() as tmp:
        drv = Path(tmp) / "driver.mjs"
        drv.write_text(DRIVER)
        env = dict(os.environ, PLUGIN_INDEX=str(PLUGIN / "index.js"),
                   QUERIES=json.dumps(queries), MC_MATCHED_RECALL_URL=url)
        argv = ["node", str(drv)] + (["--session-id", sid] if sid else [])
        p = subprocess.run(argv, capture_output=True, text=True, env=env, timeout=60)
        assert p.returncode == 0, p.stderr
        return json.loads(p.stdout.strip().splitlines()[-1])


def main():
    fails = []

    def check(name, ok, detail=""):
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail and not ok else ""))
        if not ok:
            fails.append(name)

    manifest = json.loads((PLUGIN / "openclaw.plugin.json").read_text())
    check("manifest declares exactly the one tool",
          manifest.get("contracts", {}).get("tools") == [harness.MATCHED_TOOL])
    check("manifest id = harness plugin id", manifest.get("id") == harness.MATCHED_PLUGIN)
    check("trace parser counts search_memory as a retrieval",
          harness.MATCHED_TOOL in RETRIEVAL_TOOL_NAMES and harness.MATCHED_TOOL in MEMORY_TOOL_NAMES)
    check("plugin is cleared by every other condition",
          harness.MATCHED_PLUGIN in harness.MEMORY_PLUGINS)

    # stub backend: the harness's recall dispatch, replaced
    def fake_items(ctx, q, args):
        if q == "boom":
            raise harness.RecallFailed("backend down")
        if q == "nothing":
            return []
        return [f"{ctx['kind']}:{ctx['ns']}:{q}", "Caroline went to the LGBTQ support group on 7 May 2023"]
    harness.matched_recall_items = fake_items

    with tempfile.TemporaryDirectory() as out_dir:
        args = types.SimpleNamespace(matched_port=0)
        m = harness.MatchedRecall(args, out_dir)
        ctx = {"cond": "mem0-e1m", "i": 4, "uid": "locomo__conv-26", "run_tag": "rtest",
               "kind": "direct", "ns": "openclaw"}
        sid = "mc-mem0-e1m-i4-q2-rtest"

        r = run_node(["anything"], sid, m.url)
        check("between instances -> failed tool call", r["results"][0].get("isError") is True)

        m.activate(ctx)
        r = run_node(["when did Caroline go", "nothing", "boom", "  "], sid, m.url)
        check("tool name / description", r["name"] == harness.MATCHED_TOOL and
              r["description"].startswith("Search long-term memory for facts relevant"))
        check("one parameter: query", list(r["params"]["properties"]) == ["query"])
        res = r["results"]
        want = harness.render_memory_block(fake_items(ctx, "when did Caroline go", None))
        check("result = single-turn MEMORIES block", res[0]["content"][0]["text"] == want and
              not res[0].get("isError"), res[0])
        check("block is the one in the single-turn prompt",
              want in harness.build_mem_inject_message({"question": "x"},
                                                       fake_items(ctx, "when did Caroline go", None)))
        check("empty recall -> 'No relevant memories found.'",
              res[1]["content"][0]["text"] == "No relevant memories found." and not res[1].get("isError"))
        check("backend failure -> failed tool call", res[2].get("isError") is True and
              "backend down" in res[2]["content"][0]["text"], res[2])
        check("empty query -> failed tool call", res[3].get("isError") is True)

        r = run_node(["anything"], "mc-mem0-e1m-i5-q0-rtest", m.url)
        check("call from another instance -> failed tool call", r["results"][0].get("isError") is True)

        st = m.pop_stats(sid)
        # this session's calls: the one between instances (refused), then 3 served (the
        # blank 4th query is refused by the plugin before it reaches the endpoint)
        check("calls filed under the row's session id", st["calls"] == 4 and st["failed"] == 2 and
              st["items_per_call"] == [0, 2, 0, 0], st)
        r = run_node(["no sid"], None, m.url)
        check("call without a session id: served, counted as unattributed",
              not r["results"][0].get("isError") and m.unattributed() == 1)
        m.deactivate()
        log = [json.loads(l) for l in open(Path(out_dir) / "matched_calls" / "mem0-e1m.jsonl")]
        check("every served call is logged", len(log) == 5 and all("query" in e for e in log), len(log))

    # trace parser on a synthetic OpenClaw session: one search_memory call + its result
    with tempfile.TemporaryDirectory() as tmp:
        sp = Path(tmp) / "s.jsonl"
        text = harness.render_memory_block(["a fact"])
        events = [
            {"type": "message", "message": {"role": "assistant", "content": [
                {"type": "toolCall", "id": "c1", "name": "search_memory",
                 "arguments": {"query": "fact"}}],
                "usage": {"input": 10, "output": 5, "cacheRead": 0, "totalTokens": 15}}},
            {"type": "message", "message": {"role": "toolResult", "toolCallId": "c1",
                                            "toolName": "search_memory",
                                            "content": [{"type": "text", "text": text}]}},
            {"type": "message", "message": {"role": "assistant",
                                            "content": [{"type": "text", "text": "ok"}],
                                            "usage": {"input": 20, "output": 3, "cacheRead": 10,
                                                      "totalTokens": 33}}},
        ]
        sp.write_text("\n".join(json.dumps(e) for e in events) + "\n")
        tr = parse_agent_trace("", sp)
        check("trace: 1 retrieval, result size recorded, no other tool",
              tr.retrieval_call_count == 1 and tr.injected_chars_per_call == [len(text)]
              and not tr.other_tool_calls and tr.tool_call_success_count == 1, tr.as_row())

    print("\nALL PASS" if not fails else f"\n{len(fails)} FAILED: {fails}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
