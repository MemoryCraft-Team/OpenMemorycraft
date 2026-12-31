#!/usr/bin/env python3
"""Shim: OpenClaw `memos-cloud-openclaw-plugin` cloud contract  <->  local MemOS.

The OpenClaw MemOS plugin speaks MemOS *Cloud* (OpenMem) shapes:
  POST {baseUrl}/add/message     {messages:[{role,content}], user_id, ...}
  POST {baseUrl}/search/memory   {query, user_id, ...}
  Auth: "Authorization: Token <key>"   (we accept any token locally)
  Search reply parsed by the plugin as: data.memory_detail_list[].memory_value

The self-hosted MemOS server speaks a different *product* API:
  POST {MEMOS_SERVER_URL}/product/add     {user_id, mem_cube_id, messages:[...]}
  POST {MEMOS_SERVER_URL}/product/search  {query, user_id, mem_cube_id}

This shim sits at the plugin's baseUrl and translates. It ALSO exposes the
harness's mem0-style endpoints so the existing harness ingest/reset works:
  GET  /health
  POST /memories   {content,user_id}        -> direct ingest (one message)
  POST /reset                               -> isolation: rotate mem_cube_id

Isolation: instead of deleting memories (MemOS delete support varies), each
/reset bumps an in-process mem_cube_id, so the next instance writes/reads a
fresh cube. The shim owns user_id + mem_cube_id; the plugin's ids are ignored.

Env:
  MEMOS_SERVER_URL  (default http://127.0.0.1:8001)
  MEMOS_USER_ID     (default a fixed uuid)
  MEMOS_REGISTER    "1" to attempt user/cube registration on reset (best effort)
"""
from __future__ import annotations

import json
import os
import urllib.request

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

MEMOS_URL = os.environ.get("MEMOS_SERVER_URL", "http://127.0.0.1:8001").rstrip("/")
USER_ID = os.environ.get("MEMOS_USER_ID", "00000000-0000-4000-8000-000000000001")
TRY_REGISTER = os.environ.get("MEMOS_REGISTER", "1") == "1"

app = FastAPI(title="mc memos shim")
STATE = {"gen": 0, "cube": "mc-cube-0"}


def _memos_post(path, body, timeout=180):
    data = json.dumps(body).encode()
    req = urllib.request.Request(f"{MEMOS_URL}{path}", data=data,
                                 headers={"content-type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def _register(cube):
    """Best-effort: register the user + mem_cube. Endpoint names vary by MemOS
    version, so try a few and ignore failures (confirm against /docs)."""
    if not TRY_REGISTER:
        return
    for path, body in [
        ("/product/users/register", {"user_id": USER_ID, "mem_cube_id": cube,
                                      "user_name": "mc", "interests": ""}),
        ("/product/configure", {"user_id": USER_ID, "mem_cube_id": cube}),
    ]:
        try:
            _memos_post(path, body, timeout=60)
            return
        except Exception:
            continue


def _flatten_memories(node, out):
    """text_mem shape varies; pull any 'memory'/'memory_value'/'content' strings."""
    if isinstance(node, dict):
        for k in ("memory", "memory_value", "content", "value"):
            v = node.get(k)
            if isinstance(v, str) and v.strip():
                out.append(v.strip())
        for v in node.values():
            _flatten_memories(v, out)
    elif isinstance(node, list):
        for v in node:
            _flatten_memories(v, out)


@app.exception_handler(Exception)
async def _err(request: Request, exc: Exception):
    import traceback
    traceback.print_exc()
    return JSONResponse(status_code=500, content={"error": f"{type(exc).__name__}: {exc}"})


@app.get("/health")
def health():
    return {"status": "ok", "memos_server": MEMOS_URL, "mem_cube_id": STATE["cube"]}


def _add(messages):
    _memos_post("/product/add", {"user_id": USER_ID, "mem_cube_id": STATE["cube"],
                                 "messages": messages})
    return {"code": 200, "message": "ok", "data": None}


@app.post("/add/message")           # plugin contract
async def add_message(req: Request):
    body = await req.json()
    return _add(body.get("messages") or [])


@app.post("/memories")              # harness direct-ingest (mem0-style)
async def add_content(req: Request):
    body = await req.json()
    content = body.get("content") or ""
    return _add([{"role": "user", "content": content}])


@app.post("/search/memory")         # plugin contract
async def search_memory(req: Request):
    body = await req.json()
    out = _memos_post("/product/search", {"query": body.get("query", ""),
                                          "user_id": USER_ID, "mem_cube_id": STATE["cube"]})
    data = out.get("data", out) if isinstance(out, dict) else {}
    mems = []
    _flatten_memories(data.get("text_mem", []) if isinstance(data, dict) else [], mems)
    mems = list(dict.fromkeys(mems))  # de-dup, preserve order
    detail = [{"memory_value": m, "memory_key": ""} for m in mems]
    return {"code": 200, "message": "ok",
            "data": {"memory_detail_list": detail,
                     "tool_memory_detail_list": [], "preference_detail_list": []}}


@app.post("/reset")                 # harness isolation between instances
def reset(user_id: str = "openclaw"):
    STATE["gen"] += 1
    STATE["cube"] = f"mc-cube-{STATE['gen']}"
    _register(STATE["cube"])
    return {"success": True, "mem_cube_id": STATE["cube"]}
