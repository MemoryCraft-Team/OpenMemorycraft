#!/usr/bin/env bash
# Start a pgvector Postgres in Docker for hindsight to use as an EXTERNAL database.
# (hindsight-embed's bundled embedded Postgres ships a pgvector .so built for
# glibc 2.38; this host is glibc 2.35, so the embedded one can't load pgvector.
# A container has a modern glibc, so pgvector works there.)
#
#   bash run_pgvector.sh                 # -> postgresql://hindsight:hindsight@127.0.0.1:5455/hindsight
#
# Then start the hindsight pool pointed at it (run_hindsight_pool.sh reads HS_DB_URL,
# and already defaults to this DSN).
#
# Stop:  docker rm -f mc-pgvector
set -euo pipefail

NAME="${PGV_NAME:-mc-pgvector}"
PORT="${PGV_PORT:-5455}"
IMAGE="${PGV_IMAGE:-pgvector/pgvector:pg16}"

# Each hindsight daemon opens ~8 DB connections (shared_pool=8); N daemons need
# N*~8 < max_connections (Postgres default is only 100). Raise it generously.
MAXCONN="${PGV_MAX_CONNECTIONS:-400}"
SHM="${PGV_SHM:-2g}"   # /dev/shm for Postgres dynamic shared memory (default 64MB is too small)
if docker start "$NAME" >/dev/null 2>&1; then
  # verify the running container actually has the needed limit (it's a start-time
  # setting; an old container created with the default 100 must be recreated)
  cur=$(docker exec "$NAME" psql -U hindsight -d hindsight -tAc "SHOW max_connections" 2>/dev/null | tr -d '[:space:]')
  if [ -n "$cur" ] && [ "$cur" -lt "$MAXCONN" ]; then
    echo "container '$NAME' has max_connections=$cur (< $MAXCONN) — recreating with $MAXCONN"
    docker rm -f "$NAME" >/dev/null 2>&1
  else
    echo "pgvector container '$NAME' already running (max_connections=${cur:-?})."
  fi
fi
if ! docker ps --format '{{.Names}}' | grep -qx "$NAME"; then
  echo "Creating pgvector container '$NAME' on :$PORT (image $IMAGE, max_connections=$MAXCONN, shm=$SHM)…"
  # --shm-size: Docker's default /dev/shm is only 64MB; Postgres puts dynamic
  # shared-memory segments there, and hindsight's parallel reranking queries
  # overflow it under concurrency -> "could not resize shared memory segment ...
  # No space left on device" (independent of host disk). Give it room.
  docker run -d --name "$NAME" \
    --shm-size="$SHM" \
    -e POSTGRES_USER=hindsight -e POSTGRES_PASSWORD=hindsight -e POSTGRES_DB=hindsight \
    -p "$PORT:5432" "$IMAGE" \
    -c max_connections="$MAXCONN" -c shared_buffers=1GB \
    -c max_locks_per_transaction="${PGV_MAX_LOCKS:-1024}" >/dev/null
    # max_locks_per_transaction: default 64 is exhausted by hindsight's graph
    # consolidation of very large documents (e.g. membench => ~2500 memories/doc),
    # giving asyncpg "out of shared memory". 1024 gives headroom.
fi

echo "Waiting for Postgres to accept connections…"
for i in $(seq 1 60); do
  docker exec "$NAME" pg_isready -U hindsight -d hindsight >/dev/null 2>&1 && break
  sleep 1
done
# pgvector image has the extension files; create it so hindsight's migration finds it
docker exec "$NAME" psql -U hindsight -d hindsight -c "CREATE EXTENSION IF NOT EXISTS vector;" >/dev/null 2>&1 \
  && echo "  pgvector extension OK" || echo "  (extension create deferred to hindsight migration)"

echo "Ready: postgresql://hindsight:hindsight@127.0.0.1:${PORT}/hindsight"
echo "Now start the hindsight pool (it defaults HS_DB_URL to this):"
echo "  bash memserver/run_hindsight_pool.sh 8"
