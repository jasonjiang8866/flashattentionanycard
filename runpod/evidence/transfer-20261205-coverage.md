# RTX 5090 search coverage

Trials use the zero-based numbers in the original logs. Each trial consumes one attempt.
The two hit columns list every warm trial with the frozen winner’s exact parameters
for the same workload. A dash in a hit column means zero matches. Source rank refers
to the 4090 cold TPE seed 0 study. A dash there means no completed source match.

| Workload | Seed | Method | Attempts | Unique | Winner trial | Search (ms) | Confirmed (ms) | Source rank | Hits in warm seed 0 | Hits in warm seed 1 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|---|
| gemm_fp16 | 0 | grid | 24 | 24 | 6 | 0.086286001 | 0.086444002 | — | — | — |
| gemm_fp16 | 0 | random | 24 | 23 | 17 | 0.100273997 | 0.100157000 | — | — | — |
| gemm_fp16 | 0 | tpe | 24 | 20 | 19 | 0.095905997 | 0.095906001 | — | 19, 20, 21, 22 | — |
| gemm_fp16 | 0 | tpe_warm | 24 | 20 | 21 | 0.095884003 | 0.095934004 | — | 19, 20, 21, 22 | — |
| gemm_fp16 | 1 | grid | 24 | 24 | 7 | 0.093855999 | 0.094080001 | — | — | — |
| gemm_fp16 | 1 | random | 24 | 24 | 16 | 0.087779999 | 0.087818999 | — | — | — |
| gemm_fp16 | 1 | tpe | 24 | 22 | 17 | 0.086474001 | 0.086312998 | — | — | — |
| gemm_fp16 | 1 | tpe_warm | 24 | 19 | 20 | 0.094080001 | 0.094434001 | — | — | 18, 19, 20, 21 |
| rmsnorm_fp16 | 0 | grid | 12 | 12 | 11 | 0.012918000 | 0.012922000 | 3 | 2, 3, 10, 11 | 2 |
| rmsnorm_fp16 | 0 | random | 12 | 7 | 6 | 0.012934000 | 0.012864000 | 1 | 0 | 0 |
| rmsnorm_fp16 | 0 | tpe | 12 | 9 | 1 | 0.012914000 | 0.012919000 | 3 | 2, 3, 10, 11 | 2 |
| rmsnorm_fp16 | 0 | tpe_warm | 12 | 9 | 10 | 0.012912000 | 0.012922000 | 3 | 2, 3, 10, 11 | 2 |
| rmsnorm_fp16 | 1 | grid | 12 | 12 | 4 | 0.012886000 | 0.012922000 | 2 | 1 | 1, 3, 10, 11 |
| rmsnorm_fp16 | 1 | random | 12 | 8 | 10 | 0.012918000 | 0.012893000 | 1 | 0 | 0 |
| rmsnorm_fp16 | 1 | tpe | 12 | 9 | 2 | 0.012898000 | 0.012908000 | 3 | 2, 3, 10, 11 | 2 |
| rmsnorm_fp16 | 1 | tpe_warm | 12 | 9 | 3 | 0.012928000 | 0.012912000 | 2 | 1 | 1, 3, 10, 11 |

## Queued RTX 4090 candidates on the RTX 5090

Ranks start at 1. Each distinct configuration is ranked by its fastest completed
trial within that study, breaking ties by trial number. The source study is cold
TPE seed 0. Target rank uses the full warm study, including later repeats.
Target time below is the observation at the queued trial itself.

| Workload | Warm seed | Queue rank | Source rank | Source best (ms) | Target trial | Target search (ms) | Target rank |
|---|---:|---:|---:|---:|---:|---:|---:|
| gemm_fp16 | 0 | 1 | 1 | 0.111097999 | 0 | 0.101145998 | 10 |
| gemm_fp16 | 0 | 2 | 2 | 0.111103997 | 1 | 0.101138003 | 9 |
| gemm_fp16 | 0 | 3 | 3 | 0.111808002 | 2 | 0.098282002 | 4 |
| gemm_fp16 | 1 | 1 | 1 | 0.111097999 | 0 | 0.101290002 | 10 |
| gemm_fp16 | 1 | 2 | 2 | 0.111103997 | 1 | 0.101126000 | 9 |
| gemm_fp16 | 1 | 3 | 3 | 0.111808002 | 2 | 0.098027997 | 5 |
| rmsnorm_fp16 | 0 | 1 | 1 | 0.018368000 | 0 | 0.012942000 | 3 |
| rmsnorm_fp16 | 0 | 2 | 2 | 0.018867999 | 1 | 0.012930000 | 2 |
| rmsnorm_fp16 | 0 | 3 | 3 | 0.018874001 | 2 | 0.012914000 | 1 |
| rmsnorm_fp16 | 1 | 1 | 1 | 0.018368000 | 0 | 0.012952000 | 2 |
| rmsnorm_fp16 | 1 | 2 | 2 | 0.018867999 | 1 | 0.012930000 | 1 |
| rmsnorm_fp16 | 1 | 3 | 3 | 0.018874001 | 2 | 0.013004000 | 3 |

The [trial CSV](transfer-20261205-trials.csv) gives full parameter dictionaries,
first trial per configuration, source matches, ranks and best search time so far.
An empty source rank means the fixed source study has no completed matching trial.
Only the selected trial carries the independent frozen-winner median.
See the [interpretation and reproduction steps](../TRANSFER_ACCEPTANCE.md#search-coverage).
