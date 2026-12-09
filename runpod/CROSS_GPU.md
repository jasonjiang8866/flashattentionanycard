# Cross-architecture pilot preparation, execution and evidence verification

Updated **2026-12-05 SGT**. **The RTX 4090 → RTX 5090 experiment passed execution,
archive verification and independent lifecycle acceptance.** It completed 25 GPU tests,
16 target studies, 288 attempts and 96 confirmation pairs. The one-off authorization
is now closed. See [actual results, costs and reproduction](TRANSFER_ACCEPTANCE.md).

The source is the accepted RTX 4090 archive from [PILOT_ACCEPTANCE.md](PILOT_ACCEPTANCE.md).
No source rerun, model fallback, paid retry or persistent volume was used. Actual target
incremental cost is conservatively estimated at $0.580383; with the old $0.80 reserve,
the project estimate is **$1.380383 / 50.45 minutes**, within **US$10 / 500 minutes**.
Both cleanup workflows confirmed Pod absence. Estimates are not provider invoices.

No warm-start benefit was observed: GEMM seed 1 warm latency was 9.41% higher than cold,
while the other three differences were under 0.04%. These are exploratory observations
from two target seeds and one source seed, not general transfer claims. The historical
controller and experiment contract below remain documented for exact reproduction.

## Fixed comparison

| Item | Contract |
|---|---|
| Source | Accepted run 46254063829, RTX 4090 (Ada), exact archive hash from the committed acceptance record |
| Source selection | Cold TPE seed 0 only; at most three distinct successful candidates, ranked by source latency and filtered for target legality |
| Target | Explicitly declared GPU model and compute capability; actual archive must match and have a different capability and UUID from the source |
| Target methods | Grid, Random, cold TPE, warm TPE; seeds 0 and 1 |
| Workloads | Same FP16 GEMM 2048³ and RMSNorm 4096×4096, full domains, same code and measurement settings |
| Attempts | GEMM 24 and RMSNorm 12 per method/seed, including failed/pruned/duplicate/queued attempts |
| Target total | 16 studies, 288 attempts, 16 confirmations, 96 paired workers |
| Source plus target | 28 studies, 504 attempts, 168 paired workers; source is reused, not rerun |
| Primary descriptive metric | Cold TPE confirmation median / warm TPE confirmation median, separately per target seed; below 1 means warm regressed |
| Source cost | $0.380589686 conservative increment and 1,529.236261 seconds; report separately, include in cumulative accounting |

This is an **Ada-source** experiment. It does not constitute the originally proposed
3090/Ampere → 5090/Blackwell validation. Preparing another source requires a newly
reviewed source acceptance record and scope. The generic CPU planner accepts a declared
target; the paid controller fixes **RTX 5090 / capability 12.0**, without model fallback.
Capacity, price, driver compatibility and actual hardware remain unverified.

Parameters are enqueued and recompiled/validated/measured on the target. Source
latencies never become target observations. If target legality leaves fewer than
three candidates, record the actual count; zero candidates reject the experiment.
Cold/warm results come from the same target suite; do not compare source milliseconds
against target milliseconds as evidence of a search-method advantage. Two target
seeds and one source seed remain exploratory. Ratios of independent confirmation
medians are descriptive, not paired cold/warm confidence intervals. Negative transfer,
failed attempts and pruning remain in the report.

## Prepare on CPU

Use this checkout in a CPU environment with Optuna 4.9.0. Retrieve the original result
ZIP (artifact 15307783989) as described in [pilot acceptance](PILOT_ACCEPTANCE.md#offline-reproduction).
The tool itself requires the exact inner archive hash recorded in the repository:

```text
d35d497853fb6673f783adffbfeec0a650004a1fa20ff09ed82b56e68cb96a24
```

```bash
python -m pip install 'optuna==4.9.0'
python -m runpod.cross_gpu prepare /path/to/pilot.tar.gz \
  --target-gpu 'NVIDIA GeForce RTX 5090' --target-capability 12 0 \
  --hypothetical-gpu-rate 1.50 \
  --output /tmp/cross-gpu-prepared
```

This verifies the entire source archive, GPU test evidence, all studies and raw-sample
confirmations before writing anything. It checks the full manifest against the accepted
record, then writes a deterministic `contract.json` and copies the two source TPE
studies with their original result/CSV/database/receipt bytes under `source/cases/`.
The CLI prints the contract SHA-256; retain it from the reviewed preparation output.
An existing output directory is refused. No CUDA library, credential, API call or
Pod is needed for preparation after installing the CPU dependency.

The contract's target metadata is **declared, not probed**. Source seed, top-k,
workload, method order, attempts, confirmation count and image are fixed. There is no
source-seed/top-k/workload CLI override. Source and target must retain the accepted
image's workload source `f979f1af25b5e9e4a3254ec2e195cf681c61e84d`, runner and dependency
pins. The new CPU tools run outside that existing image; no image publication is
required for this slice.

For a CPU-only preview using the unchanged runner:

```bash
python -m runpod.launch pilot --confirm-repetitions 6 --dry-run \
  --source-run /tmp/cross-gpu-prepared/source --source-seed 0 --top-k 3 \
  --output /tmp/future-target/faac-pilot
```

This must report 16 studies, 288 attempts and 96 confirmation workers. The runner's
ordinary dry-run still defers target legality to GPU preflight. The prepared source
receipts and the contract must be rechecked before any later paid creation/execution.

## Budget planning is not authorization

The contract carries the previously reserved **$0.80 and 1,530 seconds**, rather than
treating source acquisition as free. Under the existing reference $10 / 500-minute
ceiling and a **hypothetical** target GPU rate of $1.50/hour, 120 minutes work plus
10 minutes cleanup yields:

- Target incremental estimate: **$3.262896825**, including 40 GB ephemeral disk.
- Project cumulative estimate: **$4.062896825**, including the $0.80 reserve.
- Project time accounted: **9,330 seconds / 155.5 minutes**, including the source.

These are planning calculations, not live quotes, invoices or renewed permission.
`launch_authorized` is always false. No automatic retry or source rerun is included.
The 384 target workers have a combined timeout allowance of **23,040 seconds**;
this is not an expected runtime or a suite billing cap. The proposed 120-minute work
window may expire before all studies finish; partial results cannot pass the complete
fair-budget gate. Startup, GPU tests, transfer and CPU verification also consume time.

The transfer controller enforces fresh inventory/quote/account checks, source delivery
integrity, a bounded deadline, no duplicate creation, result retrieval and owned-resource
cleanup with independent absence verification. The separate cold paid workflow still
rejects the 16-study transfer plan.

## Verify returned target evidence on CPU

The future target must use the output basename **`faac-pilot`** so its archive root
matches the fixed verifier. Keep source and target archives in separate directories.
Get the target SHA-256 from the trusted worker/result retrieval record; do not derive
an "expected" hash from an untrusted input merely to bypass the pin.

```bash
python -m runpod.cross_gpu verify \
  /path/to/source/pilot.tar.gz /path/to/target/faac-pilot.tar.gz \
  --contract /tmp/cross-gpu-prepared/contract.json \
  --contract-sha256 REVIEWED_CONTRACT_SHA256 \
  --target-sha256 RETRIEVED_TARGET_SHA256
```

Verification rebuilds the contract from the pinned source and fixed protocol, then
reuses the full archive safety, member-hash, study/confirmation receipt, exact-plan,
GPU-test and sample-statistic gates. Additional transfer gates check:

- Target name/capability, a distinct nonunknown UUID, complete hardware properties,
  and identical dependency versions across source, target manifest and target studies.
- Source-result hashes and fixed source seed/top-k in the target manifest.
- Recomputed target-legal candidate queue and exact warm prefix parameters/ranks.
  Cold studies and later ordinary trials cannot carry warm-start ranks.
- Exact transfer metadata, startup count, timeout, precision/measurement protocol,
  no heuristic pruning override, terminal trial states and static legality of successes.
- All 16 studies, 288 attempts and 96 held-out paired workers; each confirmation is
  bound to its corresponding target study and recomputed from raw samples.

The returned status is **`artifact_evidence_verified`**, with
`paid_execution_accepted: false`. This intentionally does not certify provider
billing or Pod cleanup. Both remain necessary for end-to-end paid acceptance.

## Bounded controller and independent acceptance

The manual workflow `runpod-gpu-transfer.yml` uses the same serialized paid-experiment
concurrency group as smoke/pilot. Read-only dispatches retrieve the accepted source,
verify its hash and full contents, and check current 5090 capacity, CUDA admission
floor 12.8, quote and account headroom. They do not create a Pod or consume an attempt.
Missing/expired source artifacts fail closed before provider access; restore exactly
the accepted bytes through a reviewed workflow change rather than rerunning the source.

The workflow currently retrieves original artifact **15307783989**, named
`runpod-gpu-pilot-46254063829-1`, from run **46254063829**. Its retention expires
2026-12-29. The inner archive is independently pinned to the committed acceptance record.

For the now-consumed execution activation, the controller enforced manual main,
exact current SHA, first attempt, finite expiry and a durable one-off marker. A fresh
quote regenerates the deterministic contract and must agree with the cumulative paid
ledger. The controller records create intent before its only `POST /pods`, verifies
ownership/model/region/rate, then sends the original source archive and contract through
the authenticated Pod proxy. Uploads have exact sizes and SHA-256 pins, no redirects,
bounded extraction and idempotent retries. Upload time is inside the 120-minute work
deadline; the final 180 seconds are reserved for result retrieval/verification.

The Pod receives only an ephemeral result token and nonsecret evidence bindings.
RunPod/GitHub account credentials stay on Actions. Both current worker modules are
injected into the existing immutable image; workload/image pins are unchanged. Before
launching, the worker probes the actual GPU and verifies source receipts, target legality
and the contract's candidate sources. An exclusive attempt marker prevents a container
restart from rerunning the experiment. The target uses the `faac-pilot` archive root.

The original controller retrieves `transfer.tar.gz`, independently rechecks all source,
warm-queue, study, test and confirmation evidence, and records only
**`artifact_verified_cleanup_pending`**. Its `finally` path and final workflow step
reconcile/delete the exact owned temporary Pod, including an unknown create outcome.

`runpod-transfer-cleanup.yml` runs independently after completion/cancellation/failure
of a same-repository manual main run. It checks out that run's exact controller revision
and cleans up **before** installing verifier dependencies or downloading artifacts.
Only after fresh repeated absence does it reverify the original source/target archives,
contract, allocation, worker bindings and original cleanup. It recomputes cumulative
GPU + ephemeral-disk cost from original create intent through independent absence,
including the $0.80 / 1,530-second prior reserve. Both $10 and 500-minute caps must pass.
Only then is `transfer-acceptance.json` marked **`accepted`**. Failed/missing evidence
cannot leave an earlier accepted receipt. A preflight-only or incomplete run can receive
cleanup evidence without being labeled a successful paid experiment.

Cost remains a conservative estimate, not a provider invoice or hard provider spending
cap. Delayed/failed deletion can overrun; the independent reconciler is retained even
when experiment verification fails. Confirmation of absence cannot reconstruct billing
without the original intent, so that record is mandatory for final acceptance.

## Validation evidence and next slice

[Preparation check](evidence/cross-gpu-preparation-20261202.json) records the actual
CPU reconstruction using the accepted 4090 archive and a declared 5090 target.
It contains no target measurements. Synthetic CPU tests exercise complete target
archives, rehashed source/protocol/queue substitutions, distinct identity, short
budgets, target legality, failures/pruning, negative transfer and output preservation.
The original 12-study cold verifier remains strict and its accepted archive still
passes unchanged.

Controller tests use synthetic source/target archives, an actual local HTTP upload
receiver, mocked provider transport and the real archive verifier/cleanup/finalizer.
They cover wrong tokens/hashes/sizes, target mismatch, unsafe extraction, unavailable
5090 capacity, cancellation/unknown create, stale cleanup, receipt substitution and
cumulative budget overruns. They do not establish actual CUDA compatibility or transfer
performance. The original source still reconstructs the same preparation contract hash
`67d1c7fd3268b47a93b77c4c24dcebac6e8d54252002a06d6bcd043d39557e97`
at the hypothetical $1.50/hour rate.

Next: use the accepted archives for CPU-only trial and source-candidate diagnostics,
including the GEMM seed 1 gap. Preserve all methods and seeds, equal attempt budgets
and the accepted primary metric. Any later GPU experiment requires a new scoped grant
with at least $1.39 / 3027 seconds carried forward; neither the remaining balance nor
the original admission expiry reopens the closed one-off authorization.

The [initialization comparison](INITIALIZATION_STUDY.md) specifies the six new target seeds, three equal-budget arms, and a CPU rehearsal using the accepted 4090 source.
