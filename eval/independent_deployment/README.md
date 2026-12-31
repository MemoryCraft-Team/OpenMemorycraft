# An independent deployment on a third stack

The supplement reports one deployment of the platform that the grid of the paper does not contain: the OpenJiuwen
framework with two locally served open-weight models (Qwen3.5-9B and Qwen3.5-27B), Letta and MemOS in a raw-retrieval
configuration and OpenJiuwen's own memory layer, both baselines and both regimes (single call, tool use). It is an example
of carrying the protocol to another stack; its systems are not ranked against the grid's.

Its rows are in the results archive under `independent_deployment/` (`single_call/<model>_s<seed>/`, three seeds, and
`tool_use/<model>_s0/`). Each row has two verdicts: `judge_correct` from the paper's judge and
`deployment_judge_correct` from the deployment's own judge (Phi-4). `refusal` marks an answer that says "I don't know".

    export MC_BUNDLE_EXTRACT=<root>
    python3 deployment_stats.py > deployment_stats.out             # single call: both judges, per benchmark, three seeds
    python3 deployment_tool_stats.py > deployment_tool_stats.out   # tool use against single call, and the two model sizes
