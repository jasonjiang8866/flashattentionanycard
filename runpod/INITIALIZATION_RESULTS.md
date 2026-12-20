# RTX 5090 initialization comparison

**2026-12-13 (SGT) · Measurements verified, cleanup recovered, formal paid acceptance withheld.** The [GPU job](https://github.com/jasonjiang8866/flashattentionanycard/actions/runs/49108313235) completed all measurements and verified their archive before failing during deletion. [Targeted recovery](https://github.com/jasonjiang8866/flashattentionanycard/actions/runs/49113360615) removed the Pod. The [independent observer](https://github.com/jasonjiang8866/flashattentionanycard/actions/runs/49113001973/attempts/2) confirmed absence on its second attempt. The original workflow failed, so finalization correctly skipped the paid acceptance step. The [prespecified comparison](INITIALIZATION_STUDY.md) used seeds 2–7, excluding both exploratory seeds.

## Choosing the initial three configurations

The primary comparison divides the confirmed latency of the RTX 4090 top-three arm by the arm with three random legal points within each seed. Negative changes favor the source arm. Each latency is the median of six fresh candidate measurements paired with PyTorch. These pairs compare each winner with PyTorch. They do not yield a confidence interval between search arms.

| FP16 workload | Source vs random | Source lower | Source vs cold | Random vs cold |
|---|---:|---:|---:|---:|
| GEMM 2048³ | -0.382% | 3/6 | -0.501% | +0.648% |
| RMSNorm 4096×4096 | +0.040% | 3/6 | +0.265% | +0.465% |

Neither workload showed a consistent advantage over random starting points. GEMM ranged from −8.246% on seed 5 to +3.833% on seed 7. Each summary percentage is 100 times the median within-seed ratio minus 100. One device session, one source seed and six target seeds support descriptive comparisons only.

| Workload | Seed | Cold ms | Source ms | Random ms | Source / random | Source / cold | Random / cold |
|---|---:|---:|---:|---:|---:|---:|---:|
| gemm | 2 | 0.088433001 | 0.087361999 | 0.085136000 | 1.026146 | 0.987889 | 0.962718 |
| gemm | 3 | 0.089591000 | 0.088162001 | 0.088133000 | 1.000329 | 0.984050 | 0.983726 |
| gemm | 4 | 0.087010998 | 0.087373003 | 0.088075001 | 0.992030 | 1.004160 | 1.012228 |
| gemm | 5 | 0.088473998 | 0.086732000 | 0.094526999 | 0.917537 | 0.980311 | 1.068416 |
| gemm | 6 | 0.089522999 | 0.089711003 | 0.095616002 | 0.938243 | 1.002100 | 1.068061 |
| gemm | 7 | 0.085115001 | 0.088442001 | 0.085177001 | 1.038332 | 1.039088 | 1.000728 |
| rmsnorm | 2 | 0.012472000 | 0.012591000 | 0.012579000 | 1.000954 | 1.009541 | 1.008579 |
| rmsnorm | 3 | 0.012560000 | 0.012456000 | 0.012584000 | 0.989828 | 0.991720 | 1.001911 |
| rmsnorm | 4 | 0.012583000 | 0.012578000 | 0.012580000 | 0.999841 | 0.999603 | 0.999762 |
| rmsnorm | 5 | 0.012462000 | 0.012591000 | 0.012554000 | 1.002947 | 1.010351 | 1.007382 |
| rmsnorm | 6 | 0.012563000 | 0.012546000 | 0.012453000 | 1.007468 | 0.998647 | 0.991244 |
| rmsnorm | 7 | 0.012469000 | 0.012540000 | 0.012569000 | 0.997693 | 1.005694 | 1.008020 |

## Coverage

The [CPU replay](INITIALIZATION_REPLAY.md) reproduces all 648 proposals, examines repeat sensitivity and compares three first-repeat replacement rules.

| Workload | Initialization | Mean distinct per study | Repeats / attempts | Winners from queue |
|---|---|---:|---:|---:|
| gemm | cold | 19.33 | 28/144 | — |
| gemm | source_top3 | 19.67 | 26/144 | 0/6 |
| gemm | random_legal3 | 19.67 | 26/144 | 0/6 |
| rmsnorm | cold | 8.50 | 21/72 | — |
| rmsnorm | source_top3 | 9.00 | 18/72 | 6/6 |
| rmsnorm | random_legal3 | 9.00 | 18/72 | 2/6 |

### Exploratory GEMM check

The [earlier 5090 run](TRANSFER_ACCEPTANCE.md) had two fast GEMM configurations that warm seed 1 missed. Cold seed 1 and grid seed 0 selected 64 × 64 × 64 blocks, four warps and three stages, with GROUP_M 8 and 4 respectively. The comparison matches all six parameters exactly. In this run, cold visited at least one of the two in **1/6** seeds, source top three in **0/6**, and random legal three in **2/6**. The source and random arms each visited 118 distinct configurations summed within studies, with 26 repeated attempts each in 144 trials. The three studies that reached a historical reference selected one, with medians of 85.115–85.177 µs. A different configuration may achieve similar latency. This analysis cannot establish why the earlier seed 1 search missed those points.

The [first-hit table](evidence/initialization-20261213-gemm-hits.csv) uses one-based attempts. A blank means the point was never visited. The current cold reference is the winner for the same seed. The [study table](evidence/initialization-20261213-studies.csv) retains selected parameters, repeated attempts, independent medians and the search-best trial. The [baseline table](evidence/initialization-20261213-baseline-summary.csv) includes all paired speedups and intervals against PyTorch.

## Recovery and accounting

The original controller expected an empty array in the detail response. The [read-only inspection](https://github.com/jasonjiang8866/flashattentionanycard/actions/runs/49113259568) found explicit empty objects in both the inventory and the detail. After checking the original allocation ID, ownership, controller, image, start time, GPU, region, disk and empty mounts in both responses, recovery issued a single Pod deletion. Only the observer was rerun. The original and [initial observer](https://github.com/jasonjiang8866/flashattentionanycard/actions/runs/49113001973/attempts/1) cleanup receipts retain their original `unknown` states. No second GPU was provisioned.

- One NVIDIA GeForce RTX 5090 in EUR-IS-2 at US$1.39 per GPU hour. The accepted RTX 4090 source was reused. The immutable image and workload are pinned in the [record](evidence/initialization-20261213-record.json).
- 25 GPU tests passed. All 36 studies have six independent pairs each. The 648 attempts included 72 queued points. States were 648 complete, 0 failed, 0 pruned.
- The recovery job and independent observer recorded 3 and 8 consecutive absence checks respectively. The intent-to-independent-absence window was 3198.004 s (53.30 minutes). The GPU and temporary disk estimate is US$1.240073, within US$4 and 130 minutes. Provider invoices determine actual charges.
- Starting with US$1.39 and 3,027 s brings the transfer ledger to US$2.630073 and 6225.004 s. Round up to US$2.64 and 6,226 s for this series. Include the [separate MiniMind run](evidence/minimind-20261213-record.json) once when reconciling the full project. This run consumed its grant. No retry is authorized.

## CPU verification

The record preserves the original ZIP identifiers, hashes, expiry dates, provisional measurements, failed cleanup states, recovery and independent absence receipts, plan hash, per-study best-so-far curves, comparisons and CSV hashes. The committed CSV files use LF. Preserve the original ZIPs separately because Actions artifacts expire.

Local verification used Python 3.12, Optuna 4.9.0 and a full checkout of controller `4077e08d2f45b23fa229abff03081dd8fff15dc6`. All ZIP hashes matched GitHub. Replaying the archive verifier reproduced every measurement field in the provisional report. The time and cost reconciliation is a separate local calculation using the original intent and the independent observation.

To check the raw measurements offline, extract the verified original GPU ZIP to an empty directory. Run the following at that controller revision with `EVIDENCE_DIR` pointing to the extracted directory. This rechecks both archives and the 36 studies. The recovery and observer receipts cover cleanup. No formal payment acceptance receipt exists.

```bash
FAAC_INITIALIZATION_STUDY=1 python - <<'PY'
import json
import os
from pathlib import Path
from runpod.paid_transfer import verify_result

folder = Path(os.environ["EVIDENCE_DIR"])
evidence = json.loads((folder / "preflight.json").read_text())
result = json.loads((folder / "result.json").read_text())
report = verify_result(folder, evidence, result)
print(json.dumps(report["six_seed_median_ratios"], indent=2))
PY
```
