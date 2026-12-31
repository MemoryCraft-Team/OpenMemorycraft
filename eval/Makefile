# MemoryCraft eval — common commands. Run `make help`.
# Backends that need servers (mem0/memos/hindsight/supermemory) have *-up targets
# that launch them in the background; logs go to eval/logs/.
SHELL := /bin/bash
PY    := python3
DP    := ../data_prep
VENV  := $(DP)/.venv/bin
SAMPLE_SPEC ?= membench=0.05,memoryagentbench=18,ama_bench=125,longmemeval=all,locomo=all
CONDS ?= baseline-fullcontext,baseline-nohistory,mem0,memos,hindsight,memgpt,supermemory
JUDGE ?= deepseek
LOGS  := logs

.PHONY: help deps data sample agent run judge baselines clean-servers logs-dir \
        mem0-up memos-up hindsight-up supermemory-up backends-setup

help:
	@echo "Setup:"
	@echo "  make deps               python venvs + deps (data_prep, memserver)"
	@echo "  make data               download + unify all 5 benchmarks"
	@echo "  make sample             build sample.jsonl (SAMPLE_SPEC=...)"
	@echo "  make agent              register DeepSeek provider + clean eval agent"
	@echo "  make backends-setup     install/configure all memory plugins"
	@echo "Servers (background):"
	@echo "  make mem0-up | memos-up | hindsight-up | supermemory-up"
	@echo "Run:"
	@echo "  make run CONDS=... [ARGS='--max-qa 2 --no-judge --save-transcripts']"
	@echo "  make judge JUDGE=deepseek|chatgpt|anthropic"
	@echo "Prereqs: openclaw, docker, ollama (nomic-embed-text), uv, node, python3"

logs-dir:
	@mkdir -p $(LOGS)

deps:
	$(PY) -m venv $(DP)/.venv && $(VENV)/pip install -q -r $(DP)/requirements.txt
	$(PY) -m venv memserver/.venv && memserver/.venv/bin/pip install -q -r memserver/requirements.txt
	@echo "deps installed."

data:
	$(VENV)/python $(DP)/download.py && $(VENV)/python $(DP)/unify.py

sample:
	$(PY) sample.py --spec "$(SAMPLE_SPEC)" --largest membench

agent:
	bash setup_deepseek.sh && bash setup_eval_agent.sh

backends-setup:
	bash setup_mem0_plugin.sh; bash setup_memos_plugin.sh; \
	bash setup_hindsight_external.sh; bash setup_supermemory.sh; \
	openclaw plugins install @icex-labs/openclaw-memory-engine --dangerously-force-unsafe-install || true

mem0-up: logs-dir
	nohup bash memserver/run_server.sh > $(LOGS)/mem0.log 2>&1 & echo "mem0 server -> $(LOGS)/mem0.log"

memos-up: logs-dir
	bash memserver/setup_memos_server.sh
	@echo "Start MemOS server per its printed command, then: nohup bash memserver/run_memos_shim.sh > $(LOGS)/memos-shim.log 2>&1 &"

hindsight-up: logs-dir
	nohup bash memserver/run_hindsight_daemon.sh > $(LOGS)/hindsight.log 2>&1 & echo "hindsight daemon -> $(LOGS)/hindsight.log"

supermemory-up: logs-dir
	bash setup_supermemory.sh

run: logs-dir
	nohup $(PY) harness.py --conditions $(CONDS) --sample sample.jsonl $(ARGS) \
	  > $(LOGS)/run.log 2>&1 & echo "run -> $(LOGS)/run.log  (tail -f $(LOGS)/run.log)"

judge:
	$(PY) harness.py --rejudge --judge-provider $(JUDGE) --summary-name result_all.md

clean-servers:
	-pkill -f "uvicorn mem0_server"; -pkill -f "uvicorn memos_shim"; -pkill -f "hindsight-embed"
	-docker compose -f memserver/supermemory-selfhosted/docker-compose.local.yml down 2>/dev/null
