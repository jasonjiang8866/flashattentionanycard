# RTX 4090 → RTX 5090 initialization comparison

The earlier 5090 GEMM seed 1 search visited 19 distinct configurations in 24 warm attempts and 22 in 24 cold attempts. Warm missed both the cold seed 1 winner and the grid seed 0 winner. This prospective comparison asks whether three source-ranked configurations improve final latency relative to giving TPE three random legal starting configurations. [Original acceptance](TRANSFER_ACCEPTANCE.md) · [Trial analysis](https://github.com/jasonjiang8866/flashattentionanycard/pull/24)

## Frozen design

Use one RTX 5090, the accepted workload image, and the accepted RTX 4090 cold TPE seed 0 study. For each workload and target search seed 2–7, run the three arms below with the same multivariate TPE settings. Target seeds 0 and 1 supplied the exploratory observation and are excluded from this comparison.

| Arm | Initial queue | Following attempts |
|---|---|---|
| Cold TPE | Empty | TPE uses its standard startup and sampling rules. |
| Source top 3 | Three distinct, statically legal parameters ranked by observed 4090 latency | Remeasure every queued configuration on the target, then continue TPE. |
| Random legal 3 | Three distinct configurations sampled without replacement from the full statically legal target space | Use the same queue and measurement rules as the source arm. |

The random queue is fixed per case and seed before measurement, using a generator separate from the TPE sampler. Incidental overlap with the source queue is allowed. The primary comparison estimates the effect of choosing source-ranked points over choosing random target points. It combines source coverage and source ranking.

| FP16 workload | Target attempts per arm and seed | TPE startup trials | Frozen-winner confirmation |
|---|---:|---:|---|
| GEMM 2048³ | 24 | 6 | 6 held-out candidate/PyTorch pairs |
| RMSNorm 4096×4096 | 12 | 3 | 6 held-out candidate/PyTorch pairs |

Queued, repeated, failed and pruned trials consume the attempt budget. Each workload uses all six permutations of arm order once. Alternate which workload runs first across seeds. Execute the 12 blocks in the exact order in the [frozen plan](evidence/initialization-plan-v1.json). The design totals **36 studies, 648 target attempts and 216 planned confirmation pairs**.

## Analysis before collecting data

For each workload and seed, select the fastest completed target search trial in each arm and freeze its parameters. Use its candidate median latency from the six fresh confirmation pairs. First report source top 3 divided by random legal 3. A ratio below one favors the source arm. Also report source top 3 divided by cold and random legal 3 divided by cold. Report each seed’s ratio and the median of the six ratios separately for each workload. Keep tiny differences and regressions visible. Retain the three per-arm absolute times in milliseconds.

Preserve failed studies and incomplete confirmations. Report their arm, seed, counts and reason. If any seed lacks a required winner or confirmation, mark that comparison incomplete and withhold its six-seed summary. Pair-level bootstrap intervals describe one frozen winner against PyTorch. Secondary diagnostics are exact configuration coverage, repeated trials and best-so-far latency by attempt.

## Reproduce the plan and exercise the queues on CPU

Use Python 3.12 with Optuna 4.9.0, from the repository root. The input is the accepted 4090 source artifact **15307783989**, also available in the retained project evidence. The generator verifies the archive and source-study hashes, uses the recorded 5090 hardware limits for static legality, and writes the full plan to stdout.

```bash
unzip -p faac-4090-source-15307783989.zip pilot.tar.gz > pilot.tar.gz
python -m runpod.plan_initialization pilot.tar.gz > plan.json
cmp plan.json runpod/evidence/initialization-plan-v1.json
python -m runpod.plan_initialization pilot.tar.gz --rehearse
```

The rehearsal exercises the actual Optuna search loop and SQLite trial history with a constant synthetic objective. It checks every queue position, count and returned objective and emits only counts. Target GPU timing and held-out confirmations require a future runner and a separate paid authorization. The previous cumulative accounting reserve is US$1.39 and 3,027 seconds.
