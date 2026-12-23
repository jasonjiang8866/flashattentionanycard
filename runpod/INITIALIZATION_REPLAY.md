# What did repeated configurations buy on the RTX 5090?

**[Interactive replay in Chinese](../examples/FAAC-5090-Replay.html)** · Use **Download raw file** on GitHub, then open the HTML in a browser. It works offline. Try GEMM seed 7 and move the slider from attempt 17 to 18 to see the cold-start winner change.

**CPU analysis, 2026-12-15 (SGT).** Replaying the [December 13 study](INITIALIZATION_RESULTS.md) with the original Optuna sampler reproduced all 648 proposals across 36 independent searches. The controller verified the original measurements and the Pod was removed through recovery. Formal paid acceptance remains false. This analysis used no new GPU time.

**Repeated evaluations consumed 21.0% of candidate evaluation time.** Holding the recorded proposals fixed and ranking each configuration on its first measurement changed the selected parameters in only three studies. A real deduplication policy would also change later TPE proposals. The replay cannot estimate its speedup or its final latency.

The [interactive CPU report](../examples/FAAC-CPU-Policies.html) follows the search after each replacement on synthetic objectives. Download the HTML and open it locally. In the GEMM example with the random three-point queue, nearest unseen selected the optimum in 27 of 32 seeds on the exact additive objective and 8 of 32 with noise. The RMSNorm view includes an exhaustive control over all 12 configurations. These simulations do not estimate GPU speedups.

## Which repeats mattered?

Each search starts with its own empty history. An exact repeat matches every parameter, including GEMM's `GROUP_M`. A repeated evaluation can set a new search minimum without changing which parameters win.

| Observed quantity | GEMM 2048³ | RMSNorm 4096 × 4096 |
|---|---:|---:|
| Attempts across 18 searches | 432 | 216 |
| Repeated attempts | 80 | 57 |
| Repeats in the startup window | 1 | 3 |
| Repeats setting a strictly lower search minimum | 25 | 18 |
| Final winning attempt was a repeat | 9/18 | 7/18 |
| Different winner using first measurements only | 1/18 | 2/18 |
| Evaluation seconds spent on repeats | 240.08 / 1,296.56 | 162.52 / 620.44 |
| Distinct configurations across all searches / legal space | 196 / 432 | 12 / 12 |

The 402.59 seconds include trial setup, cold compilation and measurement as recorded by the evaluator. They exclude separate winner confirmations. Replacing a repeat with a new point still costs an evaluation.

The first-measurement calculation retains the original order, compares successful trials, and resolves ties in favor of the earliest attempt. These are the three changes, using one-based attempts.

| Search | Recorded winner | Winner using only first measurements |
|---|---:|---:|
| GEMM cold, seed 7 | 18 | 10 |
| RMSNorm cold, seed 2 | 7 | 10 |
| RMSNorm random legal three, seed 4 | 4 | 7 |

In GEMM seed 7, attempt 10 measured **85.134 µs** with `GROUP_M=4`. Attempt 16 changed only that value to 8 and measured 85.418 µs. Repeating it at attempt 18 gave 85.022 µs and changed the winner. These are exactly the two [earlier fast configurations](TRANSFER_ACCEPTANCE.md). Only the recorded winner was independently confirmed in this search. No alternative receives its confirmation time.

## Did equal counts imply equal coverage?

For each legal GEMM configuration, take all 15 pairs of its six named parameter values. For example, `BLOCK_K=64` together with `num_stages=3` counts once, regardless of the other four parameters. There are 119 possible pairs in the legal domain. The table averages distinct pairs within a search over the six seeds.

| GEMM initialization | After 3 attempts | After 6 | After 24 | Distinct full configs after 24 |
|---|---:|---:|---:|---:|
| Cold | 40.33 | 65.83 | 107.33 | 19.33 |
| RTX 4090 top three | 25.00 | 57.00 | 103.67 | 19.67 |
| Random legal three | 39.50 | 66.00 | 107.50 | 19.67 |

All three source configurations used the same 128 × 128 × 32 tile and three stages. Only warp count and `GROUP_M` varied. Their early coverage gap narrowed over the search. Neither the final configuration count nor the pair count can explain the earlier seed 1 outcome on its own.

## What could replace the first repeat?

At the **first** duplicate in each study, freeze the exact prefix and enumerate every statically legal, unseen alternative. Use Hamming distance, counting one for each parameter that differs. The three policies below use no latency, future proposals or historical target labels. A tie is uniform over all eligible alternatives.

| Replacement rule | Mean new GEMM pairs | Prefixes with a historical point eligible | Mean chance of selecting either historical point |
|---|---:|---:|---:|
| Uniform over unseen | 5.91 | 18/18 | 0.471% |
| Nearest to the repeated proposal | 2.41 | 4/18 | 2.071% |
| Maximize the minimum distance to all prior points | 11.17 | 1/18 | 0.222% |

For each prefix, divide the total new pairs across eligible alternatives by the number of alternatives. For the last column use the count of eligible historical points as the numerator. Average the individual expectations over 18 studies with equal weights. The two historical points are post-hoc labels from the previous 5090 session. Nearest-neighbor selection reaches them in only four prefixes, where its smaller candidate pools give those points more weight. Maximizing diversity adds the most pairs but seldom includes those two points. These single-step probabilities do not predict which policy wins after 24 attempts.

RMSNorm has only two parameters and 12 legal combinations. Every unseen point adds one pair. A 12-attempt enumeration can cover the entire domain. This makes exhaustive enumeration a useful control for RMSNorm. For GEMM, the next comparison should hold the queue and attempt budget fixed while varying only the duplicate rule, using fresh seeds and held-out winner confirmation. No search defaults changed.

## Reproduce on CPU

Use the repository root with Python 3.12 and Optuna 4.9.0. The default path reads the [648 recorded trials](evidence/initialization-20261213-trials.csv) and [frozen design](evidence/initialization-plan-v1.json). The replay asks for each proposal before telling Optuna its recorded latency. A different sampler version, mismatched proposal, modified trial file or mismatch against the recorded coverage trace stops the replay.

```bash
python -m runpod.diagnose_initialization
python -m runpod.diagnose_initialization --format studies > /tmp/studies.csv
python -m runpod.diagnose_initialization --format decisions > /tmp/decisions.csv
cmp /tmp/studies.csv runpod/evidence/initialization-20261213-replay-studies.csv
cmp /tmp/decisions.csv runpod/evidence/initialization-20261213-replay-decisions.csv
```

To rebuild the trial CSV from [Actions artifact 16674874757](https://github.com/jasonjiang8866/flashattentionanycard/actions/runs/49108313235/artifacts/16674874757), use the original ZIP bytes or `original.zip` from the retained evidence package. The importer checks the size and SHA-256 before parsing the ZIP, checks the receipt and both inner archives against the [record](evidence/initialization-20261213-record.json), regenerates the design from the 4090 source and verifies the measurement and confirmation records. The archive is optional for subsequent replay.

```bash
python -m runpod.diagnose_initialization --archive original.zip --format trials > /tmp/trials.csv
cmp /tmp/trials.csv runpod/evidence/initialization-20261213-trials.csv
python -m unittest runpod.tests.test_diagnose_initialization
```

The [summary](evidence/initialization-20261213-replay-summary.json) distinguishes the within-study distinct count summed over seeds and arms (`distinct`) from the union across the workload (`observed`). The [study table](evidence/initialization-20261213-replay-studies.csv) records each first repeat and both winners. The [decision table](evidence/initialization-20261213-replay-decisions.csv) retains the exact numerators and denominators for all 108 choices of prefix and policy. Historical labels apply only to GEMM.
