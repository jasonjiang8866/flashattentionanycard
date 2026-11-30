# Bounded single-GPU large-shape pilot

**Accepted on RTX 4090 on 2026-11-29 SGT; reconciled on 2026-11-30 SGT.**
The US$10 / 500-minute single-run experiment completed 25 GPU tests without skips,
12 studies, exactly 216 attempts, 12 confirmations and 72 paired workers. Both the
originating run and independent recovery confirmed the temporary Pod absent.

- [Accepted run 46254063829](https://github.com/jasonjiang8866/flashattentionanycard/actions/runs/46254063829)
- [Independent recovery 46256159141](https://github.com/jasonjiang8866/flashattentionanycard/actions/runs/46256159141)
- [Acceptance, provenance and budget record](evidence/pilot-20261129-record.json)
- [Original baseline CSV](evidence/pilot-20261129-baseline-summary.csv), preserved byte-for-byte
- Rebuilt diagnostics: [Markdown](evidence/pilot-20261129-diagnostics.md), [JSON](evidence/pilot-20261129-diagnostics.json), [CSV](evidence/pilot-20261129-diagnostics.csv)

The completed one-off authorization is **closed**. `authorize` and paid `run`
reject before admission/network/create, even if the retained marker later expires.
Read-only plan/preflight and owned-resource cleanup remain available. No new GPU
run or image publication accompanies this evidence/diagnostics change.
M1's earlier small-shape acceptance remains in [M1_ACCEPTANCE.md](M1_ACCEPTANCE.md).

## Fixed workload and provenance

| Item | Accepted pilot contract |
|---|---|
| Workloads | FP16 GEMM 2048³ and RMSNorm 4096×4096 |
| Search | Grid / Random / multivariate TPE; seeds 0 and 1; full categorical domains |
| Budgets | GEMM 24 attempts per method/seed; RMSNorm 12; failures/pruning/duplicates consume attempts |
| Measurement | Warmup 10, repeats 15, graph batch 16, two validation inputs; six held-out alternating-order pairs per winner |
| Total | 12 studies, 216 attempts, 12 frozen winners, 72 paired workers |
| Hardware | NVIDIA GeForce RTX 4090; capability 8.9, 128 SMs; EUR-NO-1 |
| Software | PyTorch 2.9.0+cu128, Triton 3.5.0, Optuna 4.9.0 |
| Controller main | `9a1b65cf7824971f50392d3fb01659eeac449792` |
| Workload/image source | `f979f1af25b5e9e4a3254ec2e195cf681c61e84d` |
| Image | `ghcr.io/jasonjiang8866/flashattentionanycard-runpod@sha256:972e5e3fbfbc80fde96cbfadfd117e5501fa81d6ce4899295dc8122af632f37d` |

Workload code, runner, configuration and pinned dependencies remain unchanged.
The CPU verifier checks the original code fingerprint and runner hash. No warm-start
source, runtime seed/repetition override or arbitrary suite was used.

## Observed results

Speedup is the **median of six paired PyTorch/candidate ratios**, not the ratio of
the two aggregate medians. Below 1 means the frozen candidate was slower.

| Method | Seed | GEMM paired speedup | RMSNorm paired speedup |
|---|---:|---:|---:|
| Grid | 0 | 1.007376× | 1.269706× |
| Grid | 1 | **0.962476×** | 1.276806× |
| Random | 0 | **0.889278×** | 1.278346× |
| Random | 1 | 1.009777× | 1.277942× |
| TPE | 0 | 1.012015× | 1.276493× |
| TPE | 1 | 1.008393× | 1.274147× |

All 216 trials completed; none failed or were pruned. There were **23 duplicate
attempts** and **193 unique configurations summed within studies** (not 193 pooled
configurations). Repeated candidates are independently remeasured by design.
GEMM's 24 attempts cover only a prefix/sample of its 432-point domain. RMSNorm Grid
covers all 12 configurations; Random/TPE may repeat and therefore cover fewer.
Every RMSNorm winner had `ROWS_PER_CTA=1, num_warps=16`.

The diagnostic tool reconstructs the observed cohort best × 1.05 target from trial
values. Four of six GEMM studies hit it; Grid seed 1 and Random seed 0 remain
right-censored with null hit attempt/time. All six RMSNorm studies hit. These targets
are post hoc and exploratory. Search times include process/compilation/validation
costs; kernel milliseconds and search wall time are reported separately.
The two GEMM regressions remain in every report. This experiment does not establish
a kernel defect or general algorithm superiority. Six-pair intervals describe each
frozen winner in one device/session, not variability across search seeds or GPUs.

## Budget reconciliation and cleanup

Authorization: `faac-pilot-20261128-usd10-500m`, approved 2026-11-28.
The total **US$10** cap includes the previous **$0.41** reserve. The **500 minutes**
cover this pilot's provisioning, work, transfer and cleanup. The accepted execution
allowed at most 120 minutes work + 10 minutes cleanup, with transfer reserved inside
the work deadline. A live quote selected the 4090 at $0.89/hour, with 40 GB ephemeral
disk at $0.005952381/hour. No persistent volume was created.

| Accounting item | Conservative result |
|---|---:|
| Create intent → originating cleanup absence | 1,495.930417 s |
| Create intent → independent recovery absence | **1,529.236261 s / 25.487271 min** |
| GPU + ephemeral disk increment, using the longer interval | **$0.380589686** |
| Prior $0.41 + increment | **$0.790589686** |
| Cumulative money reserve rounded upward | **$0.80** |
| Pilot time charged, rounded upward | **1,530 s / 25.5 min** |
| Remaining accounting headroom | **$9.20 / 474.5 min** |

This is an intent-to-independent-absence estimate, **not a provider invoice**.
The workload's 1,082.009570 seconds exclude provisioning and cleanup and are not used
as the billing bound. The recovery record's `creation_confirmed=false` means the
independent runner had no local provision intent; the originating provision record
confirms creation. Both records require three consecutive absence checks.

The ledger records consumed run **46254063829** and exact marker artifact
**15306953689**, and closes this accepted single experiment. Remaining headroom does
not reopen it. The old smoke window remains expired; the historical pilot cutoff
was 2026-12-05 00:00 UTC / 08:00 SGT, but the closed flag blocks launches already.

The original controller retains its money/time admission, account headroom and monthly
guard, single-create/no-retry behavior, interrupt/deadline cleanup, `always()` cleanup
and independent `workflow_run` recovery. Cleanup matches repository, authorization,
run and Pod identities and refuses unrelated resources or persistent mounts.

## Offline reproduction

Download result artifact **15307783989** from the accepted run and extract its
`pilot.tar.gz`. Result ZIP SHA-256:

```text
19094d3f1a336a7fce1be01ee122c7ee7834ff23f3f7b83b795421dbc730667a
```

The result and recovery artifacts expire on 2026-12-29 UTC; marker retention ends
2027-02-27 UTC. Preserve the original downloaded ZIPs and inner archive with their
hashes. The repository stores small records and derived summaries, not the full
archive; summaries alone cannot reconstruct or reverify raw measurements.

From this checkout, in a CPU environment with Optuna 4.9.0, run:

```bash
python -m pip install 'optuna==4.9.0'
python -m runpod.diagnose_pilot /path/to/pilot.tar.gz \
  --expected-sha256 d35d497853fb6673f783adffbfeec0a650004a1fa20ff09ed82b56e68cb96a24 \
  --expected-gpu 'NVIDIA GeForce RTX 4090' \
  --output /tmp/pilot-diagnostics-new
cmp /tmp/pilot-diagnostics-new/diagnostics.json runpod/evidence/pilot-20261129-diagnostics.json
cmp /tmp/pilot-diagnostics-new/diagnostics.csv runpod/evidence/pilot-20261129-diagnostics.csv
cmp /tmp/pilot-diagnostics-new/diagnostics.md runpod/evidence/pilot-20261129-diagnostics.md
```

The expected hash must come from the trusted record, not be recomputed from an
untrusted input merely to bypass admission. No CUDA, credentials or network are
needed to diagnose after installing the CPU dependency. Existing output directories
are refused. Reports contain no current timestamps or local paths and reproduce
byte-for-byte for the same archive.

The tool first runs the full paid archive verifier: safe bounded extraction, every
member hash, exact workload/plan/source, all receipts, 24/12 attempt sequences, GPU
test evidence, frozen source bindings, held-out samples and recomputed statistics.
It then validates duplicate flags, parameter domains, unique-success counts and
search timelines, and rebuilds coverage, winner, search/confirmation gap, regressions
and censored convergence directly from trial records. It does not trust figure CSVs.
JSON retains full-precision values/parameters; CSV provides per-study rows and
Markdown a compact view. `python -m runpod.verify_paid ... --suite pilot` remains
compatible for acceptance-only checks.

CPU-only planning still works, explicitly reporting `authorization_closed: true`:

```bash
python -m runpod.paid_smoke plan --suite pilot
python -m runpod.launch pilot --confirm-repetitions 6 --dry-run
```

## Next development boundary

Prepare a matched cross-GPU cold/warm controller and verifier using the protocol in
[PILOT.md](PILOT.md): explicit source/target identity, fixed source seed/top-k,
source-archive provenance, target remeasurement, equal target attempt budgets and
source-plus-target cost accounting. Declare targets and interpretation before any
new execution. A 3090/5090 transfer study, BF16/MoE large-shape validation and broader
independent repeats remain unvalidated; this two-seed 4090 run does not substitute
for them. Any changed dependency pin requires consistent image/source provenance.
