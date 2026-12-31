#!/usr/bin/env python3
"""Download the four memory-agent benchmarks into data_prep/raw/.

Datasets
--------
  locomo            snap-research/locomo            (GitHub raw JSON)
  longmemeval       xiaowu0162/longmemeval-cleaned  (HF dataset, 3 JSON files)
  memoryagentbench  ai-hyz/MemoryAgentBench         (HF dataset, 4 parquet splits)
  ama_bench         AMA-bench/AMA-bench             (HF dataset, 1 JSONL file)
  membench          import-myself/Membench          (GitHub repo; uses local copy if present)

Usage
-----
  pip install -r requirements.txt
  python download.py                 # download everything
  python download.py locomo ama_bench   # download a subset
"""
from __future__ import annotations

import sys
from pathlib import Path

import requests
from huggingface_hub import hf_hub_download

RAW = Path(__file__).parent / "raw"

# repo_id -> list of files to pull (relative paths inside the HF dataset repo)
HF_FILES = {
    "longmemeval": (
        "xiaowu0162/longmemeval-cleaned",
        [
            "longmemeval_oracle.json",
            "longmemeval_s_cleaned.json",
            "longmemeval_m_cleaned.json",
        ],
    ),
    "memoryagentbench": (
        "ai-hyz/MemoryAgentBench",
        [
            "data/Accurate_Retrieval-00000-of-00001.parquet",
            "data/Conflict_Resolution-00000-of-00001.parquet",
            "data/Long_Range_Understanding-00000-of-00001.parquet",
            "data/Test_Time_Learning-00000-of-00001.parquet",
        ],
    ),
    "ama_bench": (
        "AMA-bench/AMA-bench",
        ["test/open_end_qa_set.jsonl"],
    ),
}

LOCOMO_URL = "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"
MEMBENCH_GIT = "https://github.com/import-myself/Membench"


def download_locomo() -> None:
    out_dir = RAW / "locomo"
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / "locomo10.json"
    print(f"[locomo] GET {LOCOMO_URL}")
    r = requests.get(LOCOMO_URL, timeout=120)
    r.raise_for_status()
    dst.write_bytes(r.content)
    print(f"[locomo] -> {dst} ({dst.stat().st_size:,} bytes)")


def download_membench() -> None:
    """Clone Membench (it's a GitHub repo, not on HF). Skipped if a local copy
    already exists at ../agent_mem_bench/Membench — unify.py finds that one too."""
    import subprocess

    local = Path(__file__).resolve().parent.parent / "agent_mem_bench" / "Membench"
    if local.exists():
        print(f"[membench] using existing local copy at {local}")
        return
    dst = RAW / "membench"
    if dst.exists():
        print(f"[membench] already cloned at {dst}")
        return
    print(f"[membench] git clone {MEMBENCH_GIT}")
    subprocess.run(["git", "clone", "--depth", "1", MEMBENCH_GIT, str(dst)], check=True)


def download_hf(name: str) -> None:
    repo_id, files = HF_FILES[name]
    out_dir = RAW / name
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in files:
        print(f"[{name}] {repo_id}:{f}")
        p = hf_hub_download(
            repo_id=repo_id,
            filename=f,
            repo_type="dataset",
            local_dir=str(out_dir),
        )
        print(f"[{name}] -> {p}")


def main(argv: list[str]) -> int:
    targets = argv or ["locomo", "longmemeval", "memoryagentbench", "ama_bench", "membench"]
    RAW.mkdir(parents=True, exist_ok=True)
    for t in targets:
        if t == "locomo":
            download_locomo()
        elif t == "membench":
            download_membench()
        elif t in HF_FILES:
            download_hf(t)
        else:
            print(f"!! unknown dataset: {t}", file=sys.stderr)
            return 2
    print("\nDone. Raw files are under", RAW)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
