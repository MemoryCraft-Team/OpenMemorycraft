#!/usr/bin/env python3
"""Minimal Mem0 REST server matching the `memory-mem0` OpenClaw plugin contract.

Endpoints the plugin calls (see mem_sys/openclaw-memory-mem0/index.ts):
  GET    /health                                   -> {"status": "ok"}
  POST   /memories      {content,user_id,metadata} -> {"success":true,"result":{"results":[{id,memory,event}]}}
  GET    /memories/search?query=&user_id=&limit=[&threshold=] -> {"memories":[...], "applied":{top_k,threshold,returned}}
  GET    /memories?user_id=                         -> {"memories":[{id,memory,metadata}]}
  DELETE /memories/{id}                            -> {"success":true}
Plus, for evaluation isolation (NOT used by the plugin):
  POST   /reset?user_id=                           -> {"success":true,"deleted":n}
And the official self-hosted Mem0 routes Hermes's mem0 provider calls (same store):
  POST   /search        {query,top_k,filters:{user_id}} -> {"results":[{id,memory,score,metadata}]}
  PUT    /memories/{id} {text}                     -> {"success":true}

Backend: real mem0ai. The extraction LLM defaults to OpenRouter
(deepseek/deepseek-v4-flash via OPENROUTER_API_KEY); the embedder is a LOCAL
sentence-transformers model (no key) + an embedded Chroma vector store. Nothing
leaves your machine except the OpenRouter fact-extraction calls.

Run via run_server.sh (sets env + venv).
"""
from __future__ import annotations

import os
import traceback

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

os.environ.setdefault("MEM0_TELEMETRY", "False")   # no usage pings to mem0's analytics


def _require_fixed_mem0():
    """mem0ai 2.0.4's Chroma adapter returns Chroma's DISTANCE (smaller = closer) as `score`,
    and 2.x ranks `score` as a SIMILARITY (bigger = closer, capped at 1.0): the closest
    memories sink below a block of 1.0 ties and get cut, and the threshold drops the very
    best ones (found 22 Nov; every Mem0 cell before then ran on it). 2.0.14 converts
    (1/(1+distance)); verified on a toy store that the best match ranks first."""
    import importlib.metadata as md
    v = md.version("mem0ai")
    parts = tuple(int(x) for x in v.split(".")[:3] if x.isdigit())
    if parts[:1] == (2,) and parts < (2, 0, 14) and os.environ.get("MEM0_ALLOW_OLD") != "1":
        raise SystemExit(f"mem0ai {v} ranks Chroma results backwards; "
                         f"pip install 'mem0ai==2.0.14' (or set MEM0_ALLOW_OLD=1 to reproduce old runs)")


_require_fixed_mem0()
from mem0 import Memory  # noqa: E402

# Extraction LLM (OpenAI-compatible). Defaults to OpenRouter; override with
# MEM0_LLM_BASE_URL / MEM0_LLM_KEY / MEM0_LLM_MODEL (e.g. point at DeepSeek direct).
LLM_BASE_URL = os.environ.get("MEM0_LLM_BASE_URL", "https://openrouter.ai/api/v1")
LLM_KEY = (os.environ.get("MEM0_LLM_KEY")
           or os.environ.get("OPENROUTER_API_KEY")
           or os.environ.get("DEEPSEEK_API_KEY"))
# Extraction is a structured task — use a NON-reasoning model. A reasoning model
# (e.g. deepseek-v4-flash) burns the token budget on <reasoning> and returns
# content=None → mem0 raises "'NoneType'... strip" and drops that turn's facts,
# and it inflates the ingest token class (reasoning = output tokens). Keep this
# separate from the fixed agent backbone.
LLM_MODEL = os.environ.get("MEM0_LLM_MODEL", "deepseek/deepseek-chat")
LLM_MAX_TOKENS = int(os.environ.get("MEM0_LLM_MAX_TOKENS", "4096"))
if not LLM_KEY:
    raise SystemExit("Set MEM0_LLM_KEY (or OPENROUTER_API_KEY) — the Mem0 extraction LLM key.")

CHROMA_PATH = os.environ.get("MEM0_CHROMA_PATH", os.path.join(os.path.dirname(__file__), "chroma_store"))

os.environ.setdefault("OPENAI_API_KEY", LLM_KEY)
os.environ.setdefault("OPENAI_BASE_URL", LLM_BASE_URL)
# mem0's OpenAI LLM switches to its OpenRouter branch whenever OPENROUTER_API_KEY is in the
# environment (it is: .env exports it), and that branch IGNORES openai_base_url -- it uses
# openrouter_base_url, else $OPENROUTER_API_BASE, else https://openrouter.ai/api/v1. So
# MEM0_LLM_BASE_URL pointing at the token proxy was silently bypassed (no metering, no
# provider routing; found 2026-11-20). Feed the same URL to the OpenRouter branch.
if os.environ.get("OPENROUTER_API_KEY"):
    os.environ["OPENROUTER_API_BASE"] = LLM_BASE_URL

# Optional: keep a reasoning model (e.g. deepseek/deepseek-v4-flash) but turn OFF
# reasoning FOR THE EXTRACTION CALLS via OpenRouter's `reasoning:{enabled:false}`.
# mem0's LLM config can't pass this through, so inject extra_body on every OpenAI
# chat completion. Enable with MEM0_DISABLE_REASONING=1.
if os.environ.get("MEM0_DISABLE_REASONING", "0") == "1":
    try:
        from openai.resources.chat.completions import Completions as _OAICompletions
        _orig_create = _OAICompletions.create

        def _create_no_reasoning(self, *args, **kwargs):
            eb = dict(kwargs.get("extra_body") or {})
            eb.setdefault("reasoning", {"enabled": False})
            kwargs["extra_body"] = eb
            return _orig_create(self, *args, **kwargs)

        _OAICompletions.create = _create_no_reasoning
        print("[mem0_server] reasoning DISABLED on extraction calls (reasoning.enabled=false)")
    except Exception as _e:  # pragma: no cover - version drift guard
        print(f"[mem0_server] WARN could not patch reasoning-off: {_e}")

# Embedder: "huggingface" (local, needs sentence-transformers/torch) or "openai"
# (any OpenAI-compatible /v1/embeddings — no torch). For OpenRouter/OpenAI set
#   MEM0_EMBEDDER=openai  MEM0_EMBED_BASE_URL=…  MEM0_EMBED_KEY=…  MEM0_EMBED_MODEL=…
if os.environ.get("MEM0_EMBEDDER", "huggingface") == "openai":
    EMBEDDER_CFG = {"provider": "openai", "config": {
        "model": os.environ.get("MEM0_EMBED_MODEL", "text-embedding-3-small"),
        "openai_base_url": os.environ.get("MEM0_EMBED_BASE_URL", LLM_BASE_URL),
        "api_key": os.environ.get("MEM0_EMBED_KEY") or LLM_KEY,
    }}
else:
    EMBEDDER_CFG = {"provider": "huggingface", "config": {
        "model": os.environ.get("MEM0_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")}}
# MEM0_EMBED_DIMS (e.g. 768 for nomic-embed-text): unset by default. mem0 2.0.13 passes
# `dimensions` to an OpenAI-compatible endpoint only when this is set, and Chroma takes
# its dimension from the first insert, so nomic via Ollama should need nothing. Set it
# only if the pilot fails on a dimension mismatch (older mem0 builds assume 1536).
if os.environ.get("MEM0_EMBED_DIMS"):
    EMBEDDER_CFG["config"]["embedding_dims"] = int(os.environ["MEM0_EMBED_DIMS"])

CONFIG = {
    "llm": {
        "provider": "openai",
        "config": {
            "model": LLM_MODEL,
            "temperature": 0.1,
            "max_tokens": LLM_MAX_TOKENS,
            "openai_base_url": LLM_BASE_URL,
            "api_key": LLM_KEY,
        },
    },
    "embedder": EMBEDDER_CFG,  # local sentence-transformers by default (MiniLM, 384d, CPU)
    "vector_store": {
        "provider": "chroma",
        "config": {"collection_name": "mc_eval", "path": CHROMA_PATH},
    },
}

mem = Memory.from_config(CONFIG)
app = FastAPI(title="mc mem0 server")


@app.exception_handler(Exception)
async def _all_errors(request: Request, exc: Exception):
    # During bring-up, surface the real error (and traceback to the console)
    # instead of a bare 500 so we can see mem0 API mismatches via curl.
    traceback.print_exc()
    return JSONResponse(status_code=500, content={"error": f"{type(exc).__name__}: {exc}"})


def _results(out):
    """mem0 returns either {'results':[...]} (v1.1) or a bare list (older)."""
    if isinstance(out, dict):
        return out.get("results", out.get("memories", []))
    return out or []


# Newer mem0 requires filters={'user_id': ...} for retrieval/delete and rejects
# top-level user_id=; older versions only accept user_id=. Try new, fall back.
def _get_all(user_id, limit=None):
    try:
        if limit:      # mem0 2.x lists top_k=20 by default; the harness's Mem0 guard asks for all
            return mem.get_all(filters={"user_id": user_id}, top_k=int(limit))
        return mem.get_all(filters={"user_id": user_id})
    except (ValueError, TypeError):
        return mem.get_all(user_id=user_id)


# Retrieval protocol (since 22 Nov: every system gets the same settings, and they must
# actually reach the library). mem0ai 2.x's Memory.search(query, *, top_k=20, threshold=0.1,
# **kwargs) takes the count as `top_k`; the `limit` this server used to pass landed in
# **kwargs and was ignored, so every search returned up to 20 (paper, E14, E2, E8, Hermes).
# Now: the count goes in as top_k, clamped to MAX_TOP_K (the same maximum every agent tool
# has, 1..20), and one score threshold for both regimes (0.4 = the plugin's recallThreshold;
# the E1 tools never pass one, so the server applies it). Each search logs what it applied.
DEFAULT_TOP_K = 5
MAX_TOP_K = int(os.environ.get("MEM0_MAX_TOP_K", "20"))
SEARCH_THRESHOLD = float(os.environ.get("MEM0_SEARCH_THRESHOLD", "0.4"))


def _top_k(limit):
    try:
        k = int(limit)
    except (TypeError, ValueError):
        k = DEFAULT_TOP_K
    return max(1, min(k, MAX_TOP_K))


def _threshold(value):
    try:
        return SEARCH_THRESHOLD if value in (None, "") else float(value)
    except (TypeError, ValueError):
        return SEARCH_THRESHOLD


def _search(query, user_id, limit, threshold=None, route=""):
    k, thr = _top_k(limit), _threshold(threshold)
    try:
        out = mem.search(query=query, filters={"user_id": user_id}, top_k=k, threshold=thr)
    except TypeError:                    # mem0 < 2.0: no top_k/threshold keywords
        out = mem.search(query=query, user_id=user_id, limit=k)
        out = {"results": [r for r in _results(out) if (r.get("score") or 0) >= thr]}
    n = len(_results(out))
    print(f"[search] route={route} user={user_id} asked={limit!r} top_k={k} "
          f"threshold={thr} returned={n}", flush=True)
    return out, {"top_k": k, "threshold": thr, "returned": n}


def _delete_all(user_id):
    try:
        return mem.delete_all(filters={"user_id": user_id})
    except (ValueError, TypeError):
        return mem.delete_all(user_id=user_id)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/memories")
async def add(req: Request):
    body = await req.json()
    content = body.get("content") or body.get("messages") or ""
    user_id = body.get("user_id", "openclaw")
    metadata = body.get("metadata") or None
    kw = {}
    if "infer" in body:                  # Hermes's mem0_add passes it; plugin omits it
        kw["infer"] = bool(body["infer"])
    out = mem.add(content, user_id=user_id, metadata=metadata, **kw)
    items = _results(out)
    results = [{"id": i.get("id", ""), "memory": i.get("memory", ""),
                "event": i.get("event", "ADD")} for i in items]
    return {"success": True, "result": {"results": results}}


@app.get("/memories/search")
def search(query: str, user_id: str = "openclaw", limit: int = DEFAULT_TOP_K,
           threshold: float | None = None):
    out, applied = _search(query, user_id, limit, threshold, route="get")
    items = _results(out)
    memories = [{"id": i.get("id", ""), "memory": i.get("memory", ""),
                 "score": i.get("score"), "metadata": i.get("metadata")}
                for i in items]
    return {"memories": memories, "applied": applied}


@app.post("/search")
async def search_v2(req: Request):
    """The official self-hosted Mem0 server's search route, which Hermes's mem0 provider
    calls (plugins/memory/mem0/_backend.py SelfHostedBackend): body {query, top_k,
    filters:{user_id}}, answer {"results":[...]}. Same store and search as the GET route
    the OpenClaw plugin uses; only the request/response shape differs."""
    body = await req.json()
    filters = body.get("filters") or {}
    user_id = filters.get("user_id") or body.get("user_id") or "openclaw"
    limit = body.get("top_k") or body.get("limit") or DEFAULT_TOP_K
    out, applied = _search(body.get("query", ""), user_id, limit, body.get("threshold"),
                           route="post")
    return {"results": [{"id": i.get("id", ""), "memory": i.get("memory", ""),
                         "score": i.get("score"), "metadata": i.get("metadata")}
                        for i in _results(out)], "applied": applied}


@app.put("/memories/{mem_id}")
async def update(mem_id: str, req: Request):
    body = await req.json()
    mem.update(memory_id=mem_id, data=body.get("text") or body.get("data") or "")
    return {"success": True}


@app.get("/memories")
def list_all(user_id: str = "openclaw", limit: int | None = None):
    # limit: unset = mem0's default (20), what the plugin has always got; the harness's
    # Mem0 guard passes a large one to sample its check over the whole store.
    out = _get_all(user_id, limit)
    items = _results(out)
    memories = [{"id": i.get("id", ""), "memory": i.get("memory", ""),
                 "metadata": i.get("metadata")} for i in items]
    return {"memories": memories}


@app.delete("/memories/{mem_id}")
def delete(mem_id: str):
    mem.delete(memory_id=mem_id)
    return {"success": True}


def _ids(user_id, k=100_000):
    """Every stored memory id for this user, straight from the vector store (no cap)."""
    vs = mem.vector_store
    try:
        res = vs.list(filters={"user_id": user_id}, top_k=k)
    except TypeError:
        res = vs.list(filters={"user_id": user_id}, limit=k)
    items = res[0] if res and isinstance(res[0], list) else (res or [])
    out = []
    for i in items:
        mid = getattr(i, "id", None) or (i.get("id") if isinstance(i, dict) else None)
        if mid:
            out.append(mid)
    return out


@app.get("/count")
def count(user_id: str = "openclaw"):
    return {"user_id": user_id, "count": len(_ids(user_id))}


@app.post("/reset")
def reset(user_id: str = "openclaw"):
    """Clear all memories for a user — used between eval instances for isolation.

    mem0 2.0.4's delete_all lists at most 100 memories (chroma list top_k=100) and deletes
    only those, so an instance with more (a LoCoMo conversation, a LongMemEval haystack)
    left the rest for the next instance: 5% of recalled LoCoMo memories in the Nov 19 run
    named another conversation's speakers. Delete by id until nothing is left, and report
    what remains so the harness can check."""
    deleted = 0
    for _ in range(100):
        ids = _ids(user_id)
        if not ids:
            break
        for mid in ids:
            mem.delete(memory_id=mid)
            deleted += 1
    remaining = len(_ids(user_id))
    return {"success": remaining == 0, "method": "delete-until-empty",
            "deleted": deleted, "remaining": remaining}
