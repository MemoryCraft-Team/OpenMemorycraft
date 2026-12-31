#!/usr/bin/env python3
"""Transparent OpenAI-compatible proxy that meters the token cost of memory ingestion.

The write side of a memory system is paid by its *own* extraction LLM, which never passes
through the agent framework -- so none of it appears in the agent-loop traces, and only
wall-clock ingestion time is left. Wall-clock is not comparable across hosts and cannot be
priced, which makes the break-even question (how many queries before materialising memory
beats re-scanning the full history) unanswerable.

Rather than patch each backend -- two of which are upstream code we should not fork -- this
sits between the memory servers and the inference provider. Every backend already takes an
OpenAI-compatible base URL, so pointing that at this proxy is the only change required:

    MEM0_LLM_BASE_URL=http://127.0.0.1:8899/v1     (mem0)
    OPENAI_API_BASE=http://127.0.0.1:8899/v1       (MemOS)
    HS_LLM_BASE_URL=http://127.0.0.1:8899/v1       (hindsight)

Requests are forwarded verbatim -- headers, body, status, response bytes -- and the `usage`
block of each response is appended to a JSONL log together with the current tag. The harness
sets the tag to the instance it is about to ingest (POST /mc/tag), so tokens attribute to an
instance rather than to a time window; run ingestion single-threaded while metering, since
concurrent instances would otherwise interleave under one tag.

    python token_proxy.py --port 8899 --upstream https://openrouter.ai/api/v1 \
                          --log ../logs/ingest_tokens.jsonl

Stdlib only, so it can run anywhere the servers run.
"""
from __future__ import annotations

import argparse
import json
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

STATE = {"tag": "", "phase": "", "log": None, "upstream": "", "lock": threading.Lock()}

# Response shapes that carry usage, across chat/completions and embeddings.
_IN = ("prompt_tokens", "input_tokens")
_OUT = ("completion_tokens", "output_tokens")
_HIT = ("prompt_cache_hit_tokens", "cached_tokens", "cache_read_input_tokens")
_MISS = ("prompt_cache_miss_tokens", "cache_creation_input_tokens")


def _num(d, keys):
    for k in keys:
        v = d.get(k)
        if isinstance(v, (int, float)):
            return int(v)
    return None


def _record(path, status, body_bytes, elapsed):
    """Append one usage row. Never raises: metering must not break ingestion.

    Failed calls (status >= 400: 429 rate limits, 402 out of credit, 5xx) carry no usage
    but are logged too, as rows with an `error` field and zero tokens. Mem0 swallows a
    failed extraction and still answers 200, so these rows are the only per-instance
    evidence that facts were dropped. ingest_cost.py skips them when summing."""
    try:
        obj = json.loads(body_bytes)
    except Exception:
        obj = None
    usage = obj.get("usage") if isinstance(obj, dict) else None
    if not isinstance(usage, dict):
        if status >= 400:
            try:
                err = body_bytes[:300].decode("utf-8", "replace")
            except Exception:
                err = ""
            row = {"ts": time.time(), "tag": STATE["tag"], "phase": STATE["phase"],
                   "path": path, "status": status, "model": None, "tokens_in": 0,
                   "tokens_in_cache_hit": 0, "tokens_in_cache_miss": 0, "tokens_out": 0,
                   "latency_s": round(elapsed, 3), "error": err}
            try:
                with STATE["lock"]:
                    with open(STATE["log"], "a") as f:
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
            except Exception:
                pass
        return
    details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
    hit = _num(usage, _HIT)
    if hit is None and isinstance(details, dict):
        hit = _num(details, _HIT)
    total_in = _num(usage, _IN)
    miss = _num(usage, _MISS)
    if miss is None:
        miss = max(0, (total_in or 0) - (hit or 0))
    row = {
        "ts": time.time(), "tag": STATE["tag"], "phase": STATE["phase"],
        "path": path, "status": status, "model": obj.get("model"),
        "tokens_in": total_in, "tokens_in_cache_hit": hit or 0,
        "tokens_in_cache_miss": miss, "tokens_out": _num(usage, _OUT) or 0,
        "latency_s": round(elapsed, 3), "raw_usage": usage,
    }
    with STATE["lock"]:
        with open(STATE["log"], "a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):            # keep the console usable
        pass

    def _read_body(self):
        n = int(self.headers.get("content-length") or 0)
        return self.rfile.read(n) if n else b""

    def _reply(self, status, payload: bytes, ctype="application/json"):
        self.send_response(status)
        self.send_header("content-type", ctype)
        self.send_header("content-length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    # ---- control plane -----------------------------------------------------------
    def do_GET(self):
        if self.path.startswith("/mc/tag"):
            return self._reply(200, json.dumps(
                {"tag": STATE["tag"], "phase": STATE["phase"]}).encode())
        if self.path.startswith("/mc/health"):
            return self._reply(200, b'{"ok":true}')
        return self._forward("GET", b"")

    def do_POST(self):
        body = self._read_body()
        if self.path.startswith("/mc/tag"):
            try:
                d = json.loads(body or b"{}")
            except Exception:
                d = {}
            STATE["tag"] = str(d.get("tag", ""))
            STATE["phase"] = str(d.get("phase", ""))
            return self._reply(200, json.dumps(
                {"tag": STATE["tag"], "phase": STATE["phase"]}).encode())
        return self._forward("POST", _route(body))

    # ---- data plane --------------------------------------------------------------
    def _forward(self, method, body):
        url = STATE["upstream"].rstrip("/") + self.path
        hop = {"host", "content-length", "connection", "accept-encoding"}
        headers = {k: v for k, v in self.headers.items() if k.lower() not in hop}
        headers["accept-encoding"] = "identity"     # so `usage` is readable, not gzipped
        req = urllib.request.Request(url, data=body or None, headers=headers, method=method)
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                status, payload = r.status, r.read()
                ctype = r.headers.get("content-type", "application/json")
        except urllib.error.HTTPError as e:          # forward upstream errors verbatim
            status, payload = e.code, e.read()
            ctype = e.headers.get("content-type", "application/json")
        except Exception as e:
            return self._reply(502, json.dumps({"error": f"proxy: {e}"}).encode())
        # Record BEFORE replying. The client can disconnect while the response is being
        # written -- a backend whose own HTTP timeout is shorter than the upstream latency
        # does exactly that -- and a row written after the reply would be lost precisely
        # for the slowest, most expensive calls, biasing C_ingest downward.
        _record(self.path, status, payload, time.time() - t0)
        try:
            self._reply(status, payload, ctype)
        except (BrokenPipeError, ConnectionResetError):
            # The token cost is already recorded; only delivery failed. Count it rather
            # than printing a traceback per occurrence, because the backend will retry and
            # that retry IS billed again -- an instrument-induced inflation of C_ingest,
            # not part of the system's intrinsic ingestion cost. Reconcile with the
            # duplicate check before reporting.
            STATE["dropped"] = STATE.get("dropped", 0) + 1
            if STATE["dropped"] in (1, 10, 100, 1000):
                print(f"  [proxy] client disconnected before the reply "
                      f"({STATE['dropped']} so far); row was still logged, but expect a "
                      f"retry to be billed and logged again", flush=True)


def _route(body):
    """OpenRouter provider preference for chosen models (--route MODEL=prov1,prov2).

    The backends can't pass OpenRouter's `provider` field themselves. deepseek/deepseek-chat
    (the Mem0/Hindsight/MemOS extraction LLM) is served by DeepInfra and StreamLake only, and
    DeepInfra kept answering 429 "temporarily rate-limited upstream" (2026-11-19): Hindsight
    lost whole MemoryAgentBench documents and Mem0 drops facts silently on a 429. The order is
    a preference with fallbacks allowed, so a request still goes out if the first provider is
    down. A body that already names a provider is left alone."""
    if not ROUTES or not body:
        return body
    try:
        d = json.loads(body)
    except Exception:
        return body
    if not isinstance(d, dict) or "provider" in d:
        return body
    model = str(d.get("model", ""))
    for m, order in ROUTES.items():
        if model == m or model.endswith("/" + m) or model.endswith(m):
            d["provider"] = {"order": order, "allow_fallbacks": True}
            STATE["routed"] = STATE.get("routed", 0) + 1
            return json.dumps(d).encode()
    return body


ROUTES = {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8899)
    ap.add_argument("--upstream", default="https://openrouter.ai/api/v1")
    ap.add_argument("--log", default="ingest_tokens.jsonl")
    ap.add_argument("--route", action="append", default=[], metavar="MODEL=PROV1,PROV2",
                    help="prefer these OpenRouter providers for MODEL, in order, fallbacks "
                         "allowed, e.g. deepseek/deepseek-chat=streamlake,deepinfra")
    args = ap.parse_args()
    for spec in args.route:
        m, _, provs = spec.partition("=")
        if not m or not provs:
            raise SystemExit(f"--route wants MODEL=PROV1,PROV2, got {spec!r}")
        ROUTES[m.strip()] = [p.strip() for p in provs.split(",") if p.strip()]
    if ROUTES:
        print(f"  provider routing: {ROUTES} (fallbacks allowed)")
    # The proxy is mounted at the provider's /v1, so strip it here and let the caller's
    # path (/v1/chat/completions) supply it -- otherwise the segment is duplicated.
    up = args.upstream
    if up.rstrip("/").endswith("/v1"):
        up = up.rstrip("/")[:-3]
    STATE.update({"upstream": up, "log": args.log})
    print(f"token proxy on :{args.port} -> {up}\n  log: {args.log}\n"
          f"  point the memory servers' LLM base URL at http://127.0.0.1:{args.port}/v1\n"
          f"  tag a phase:  curl -XPOST localhost:{args.port}/mc/tag "
          f"-d '{{\"tag\":\"locomo__conv-1\",\"phase\":\"ingest\"}}'")
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
