#!/usr/bin/env bash
# Bring up a LOCAL MemOS server for the `memos` condition.
#
# MemOS's REST server needs Neo4j + Qdrant, an LLM, and an embedder. This script
# starts the infra (Docker), clones MemOS, installs it, and writes an env file
# pointing the LLM at DeepSeek. The embedder + start are the parts most likely
# to need a tweak — confirm against http://127.0.0.1:8001/docs after launch.
#
#   export DEEPSEEK_API_KEY=sk-...
#   bash setup_memos_server.sh
set -euo pipefail
cd "$(dirname "$0")"

# MemOS chat + mem-reader LLM: defaults to OpenRouter. Key from MEMOS_LLM_KEY,
# else OPENROUTER_API_KEY, else DEEPSEEK_API_KEY. Base URL / model default to OpenRouter.
: "${MEMOS_LLM_KEY:=${OPENROUTER_API_KEY:-${DEEPSEEK_API_KEY:-}}}"
[ -n "$MEMOS_LLM_KEY" ] || { echo "Set MEMOS_LLM_KEY (or OPENROUTER_API_KEY) — the MemOS chat LLM key." >&2; exit 1; }
: "${MEMOS_LLM_BASE:=https://openrouter.ai/api/v1}"
: "${MEMOS_LLM_MODEL:=deepseek/deepseek-chat}"

echo "1) Infra: Neo4j + Qdrant via Docker (idempotent)…"
docker start mc-neo4j 2>/dev/null || docker run -d --name mc-neo4j \
  -p 7474:7474 -p 7687:7687 -e NEO4J_AUTH=neo4j/password \
  neo4j:5
docker start mc-qdrant 2>/dev/null || docker run -d --name mc-qdrant \
  -p 6333:6333 qdrant/qdrant

echo "1b) Local embedder via Ollama on :11500 (GPU). MemOS embeds every chunk, so"
echo "    a CPU embedder makes ingest ~15x slower. Use the GPU-pinned Ollama from"
echo "    run_ollama_gpu.sh (LD_LIBRARY_PATH fix) on :11500, NOT the default :11434."
if command -v ollama >/dev/null 2>&1; then
  if ! curl -fs http://127.0.0.1:11500/api/tags >/dev/null 2>&1; then
    echo "  -> :11500 not up; starting the GPU embedder (run_ollama_gpu.sh)…"
    bash "$(dirname "$0")/run_ollama_gpu.sh" || \
      echo "     (run_ollama_gpu.sh failed; start it manually before the MemOS server)"
  fi
  OLLAMA_HOST=0.0.0.0:11500 ollama pull nomic-embed-text || \
    echo "  (pull failed; run 'OLLAMA_HOST=0.0.0.0:11500 ollama pull nomic-embed-text' manually)"
else
  echo "  !! Ollama not installed. Install it, then: bash run_ollama_gpu.sh"
  echo "     (starts a GPU-pinned Ollama on :11500; 768-dim nomic embeddings)"
fi

echo "2) Clone MemOS…"
[ -d MemOS ] || git clone --depth 1 https://github.com/MemTensor/MemOS.git MemOS

echo "3) Python env + install…"
cd MemOS
python3 -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q -r docker/requirements.txt || .venv/bin/pip install -q -e .

echo "3b) Patch TextualMemoryMetadata (Neo4j-Community stores nested dicts as JSON strings)…"
python3 - <<'PYEOF'
import pathlib
p = pathlib.Path("src/memos/memories/textual/item.py")
s = p.read_text()
anchor = "    def __str__(self) -> str:"
val = '''    @field_validator("internal_info", "info", mode="before")
    @classmethod
    def _parse_jsonish_dict(cls, v):
        if isinstance(v, str):
            import json
            try:
                v = v.strip()
                return json.loads(v) if v else None
            except Exception:
                return None
        return v


'''
if "_parse_jsonish_dict" not in s and anchor in s:
    s = s.replace(anchor, val + anchor, 1)
    p.write_text(s)
    print("   patched item.py")
else:
    print("   already patched / anchor not found")
PYEOF

echo "4) Writing .env (LLM=DeepSeek). EMBEDDER + Neo4j/Qdrant URIs may need edits."
cat > .env <<ENV
# --- Chat LLM: OpenRouter by default (OpenAI-compatible; MemOS reads OPENAI_* directly) ---
OPENAI_API_KEY=${MEMOS_LLM_KEY}
OPENAI_API_BASE=${MEMOS_LLM_BASE}
MOS_CHAT_MODEL=${MEMOS_LLM_MODEL}
MOS_MAX_TOKENS=4096
# mem-reader LLM (extracts memories from messages) — reuse the same LLM
MEMRADER_MODEL=${MEMOS_LLM_MODEL}
MEMRADER_API_KEY=${MEMOS_LLM_KEY}
MEMRADER_API_BASE=${MEMOS_LLM_BASE}
# Internet retriever is CONSTRUCTED unconditionally at startup (ENABLE_INTERNET
# only stops it being *used*). Use 'bocha': its client doesn't validate the key
# at init (tavily does and would crash), and a dummy key is fine since it's off.
INTERNET_SEARCH_BACKEND=bocha
BOCHA_API_KEY=bocha
ENABLE_INTERNET=false

# --- Embedder: LOCAL via Ollama (nomic-embed-text = 768 dims) ---
# Use the GPU-pinned Ollama on :11500 (run_ollama_gpu.sh); :11434 may be the
# CPU-trapped system Ollama, which makes MemOS ingest ~15x slower.
MOS_EMBEDDER_BACKEND=ollama
MOS_EMBEDDER_MODEL=nomic-embed-text
OLLAMA_API_BASE=${MEMOS_OLLAMA_BASE:-http://localhost:11500}
EMBEDDING_DIMENSION=768

# --- Reranker: local cosine, avoids the external bge-rerank HTTP service ---
MOS_RERANKER_BACKEND=cosine_local
MOS_FEEDBACK_RERANKER_BACKEND=cosine_local

# --- Stores ---
NEO4J_URI=bolt://127.0.0.1:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=password
QDRANT_HOST=127.0.0.1
QDRANT_PORT=6333
ENV

echo
echo "=== NEXT ==="
echo "Start the server (loads MemOS/.env):"
echo "     cd MemOS && set -a && . ./.env && set +a && \\"
echo "       .venv/bin/uvicorn memos.api.server_api:app --app-dir src --host 127.0.0.1 --port 8001"
echo
echo "Then verify it booted:  curl http://127.0.0.1:8001/docs >/dev/null && echo OK"
echo "Routes are confirmed: POST /product/add and /product/search (the shim already matches)."
echo "If it errors on boot, paste the traceback — likely an embedder/store/LLM env tweak."
