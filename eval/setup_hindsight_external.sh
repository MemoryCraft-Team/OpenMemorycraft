#!/usr/bin/env bash
# Point the hindsight plugin at the PERSISTENT standalone daemon (external mode)
# instead of spawning its own per-process one. Run after run_hindsight_daemon.sh.
#
#   bash setup_hindsight_external.sh
set -euo pipefail
P=plugins.entries.hindsight-openclaw.config
# 9100 = run_hindsight_pool.sh's first daemon (HS_BASE_PORT). The harness's --hs-base-url
# must be the same URL; harness.py stops if the two differ.
URL="${HS_URL:-http://127.0.0.1:9100}"

# External mode: plugin uses our daemon for recall/retain and does NOT spawn one.
openclaw config set $P.hindsightApiUrl "$URL"
# keep a static, harness-controlled bank (set per-instance by the harness)
openclaw config set $P.dynamicBankId false --strict-json
openclaw plugins enable hindsight-openclaw

echo
echo "Plugin -> external daemon at $URL"
echo "Now run the full condition (direct ingestion hits the same daemon):"
echo "  python3 harness.py --conditions hindsight --max-qa 1 --sample sample.jsonl --hs-base-url $URL"
