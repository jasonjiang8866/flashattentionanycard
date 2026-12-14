# RTX 4090 → RTX 5090 transfer acceptance

Accepted **2026-12-05 (SGT)**. [Original run](https://github.com/jasonjiang8866/flashattentionanycard/actions/runs/47496660836) and [independent cleanup/acceptance](https://github.com/jasonjiang8866/flashattentionanycard/actions/runs/47498826912) both succeeded. The downloaded ZIP hashes matched GitHub's digests; local full reconstruction at controller revision `1f9e3d129371f42eba2d0cb27ad29462dcbc692f` exactly matched the original independent receipt.

The execution and evidence protocol passed. **This experiment did not show warm-start benefit.** GEMM seed 1 warm confirmation latency was 9.4088% higher than cold TPE; the other three comparisons differed by only 0.02–0.03%. These are descriptive results for two target seeds, one prespecified source seed and one device/session, not evidence of general transfer benefit or harm.

## Scope and completeness

- Source: accepted RTX 4090 (Ada, capability 8.9) pilot, reused without rerunning; cold TPE seed 0 and top three distinct legal candidates per workload.
- Target: one RTX 5090 (Blackwell, capability 12.0), EU-CZ-1, quote/allocation $1.39/hour, 40 GB ephemeral disk; different GPU UUID from source.
- Same immutable image and workload revision, Torch 2.9.0+cu128, Triton 3.5.0 and Optuna 4.9.0. Full hardware, software and source selection metadata are in the [record](evidence/transfer-20261205-record.json).
- **25 GPU tests passed, zero skips; 16 studies / 288 attempts / 16 confirmations / 96 independent candidate/PyTorch pairs.** All 288 attempts completed, with 0 failed and 0 pruned. Duplicate and queued attempts still consume the fixed budgets.
- FP16 GEMM 2048³: 24 attempts per method/seed; FP16 RMSNorm 4096×4096: 12. Methods: Grid, Random, cold TPE and warm TPE; target seeds 0 and 1.
- Source plus target: 28 studies, 504 attempts and 168 confirmation pairs. Source timings only rank initial parameters; they are never target observations.

## Primary cold/warm comparison

Ratio = cold TPE confirmed median / warm TPE confirmed median; below 1 means warm was slower. Percent change = warm / cold − 1. Medians come from separate frozen-winner confirmations, so candidate/PyTorch bootstrap intervals must not be reused as cold/warm confidence intervals.

| Workload | Seed | Cold median (ms) | Warm median (ms) | Cold / warm | Warm latency change |
|---|---|---|---|---|---|
| gemm_fp16 | 0 | 0.095906001 | 0.095934004 | 0.999708× | +0.0292% |
| gemm_fp16 | 1 | 0.086312998 | 0.094434001 | 0.914003× | +9.4088% |
| rmsnorm_fp16 | 0 | 0.012919000 | 0.012922000 | 0.999768× | +0.0232% |
| rmsnorm_fp16 | 1 | 0.012908000 | 0.012912000 | 0.999690× | +0.0310% |

The machine-readable gate marks all four ratios below 1 as `warm_regressed=true`. The three tiny differences do not establish a meaningful regression. The GEMM seed 1 gap warrants diagnosis, with uncertainty from the small number of search seeds retained.

## All methods against PyTorch

Each row retains six independent candidate/PyTorch pairs. These paired speedup medians are distinct from the ratio of the two separate medians above. The unchanged [baseline CSV](evidence/transfer-20261205-baseline-summary.csv) also retains search-best values and the original descriptive bootstrap intervals.

| Workload | Method | Seed | Candidate median (ms) | Median paired speedup vs PyTorch |
|---|---|---|---|---|
| gemm_fp16 | tpe | 0 | 0.095906001 | 1.004422× |
| gemm_fp16 | grid | 0 | 0.086444002 | 1.114033× |
| gemm_fp16 | random | 0 | 0.100157000 | 0.961967× |
| gemm_fp16 | tpe_warm | 0 | 0.095934004 | 1.003941× |
| gemm_fp16 | tpe_warm | 1 | 0.094434001 | 1.019471× |
| gemm_fp16 | grid | 1 | 0.094080001 | 1.023618× |
| gemm_fp16 | tpe | 1 | 0.086312998 | 1.115348× |
| gemm_fp16 | random | 1 | 0.087818999 | 1.096642× |
| rmsnorm_fp16 | tpe | 0 | 0.012919000 | 1.252110× |
| rmsnorm_fp16 | grid | 0 | 0.012922000 | 1.251241× |
| rmsnorm_fp16 | random | 0 | 0.012864000 | 1.256995× |
| rmsnorm_fp16 | tpe_warm | 0 | 0.012922000 | 1.251361× |
| rmsnorm_fp16 | tpe_warm | 1 | 0.012912000 | 1.254371× |
| rmsnorm_fp16 | grid | 1 | 0.012922000 | 1.251681× |
| rmsnorm_fp16 | tpe | 1 | 0.012908000 | 1.254978× |
| rmsnorm_fp16 | random | 1 | 0.012893000 | 1.255543× |

GEMM Random seed 0 regressed versus PyTorch. Target RMSNorm speedups span 1.251–1.257× and GEMM 0.962–1.115×; this does not demonstrate TPE superiority or production performance.

## Cleanup and cumulative accounting

Both original and independent cleanup recorded three consecutive absence checks for the exact owned Pod. No persistent volume was created. Final receipt: `status=accepted`, `paid_execution_accepted=true`.

| Item | Reconciled value |
|---|---|
| Intent through independent absence | 1496.739562 seconds / 24.9457 minutes |
| Target GPU + ephemeral-disk estimate | $0.580382543 |
| Previous reserve | $0.80 / 1530 seconds |
| Cumulative estimate | $1.380382543 / 50.4457 minutes |
| Approved ceiling | $10 / 500 minutes; both satisfied |
| Conservative carry-forward for a future grant | $1.39 / 3027 seconds; does not authorize a new run |

These are conservative elapsed-time estimates, **not provider invoices**. The budget contract's projected $3.824563492 is a pre-run allowance, not realized usage. The accepted one-off authorization is closed in this change; accounting headroom does not permit another attempt. Preserve the historical $0.80 / 1530-second contract inputs to keep verification reproducible. A future explicitly approved experiment must include this target's reconciled cost/time in its new ledger.

## Controller version for replay and future receipts

Replay the December 5 artifacts with the SHA in the original run. The independent
workflow checks out the originating revision for cleanup and verification. The CLI
arguments are stable across these revisions. Preserve the originating and observer
ZIPs and their GitHub artifact digests together.

Future executions under the revised controller produce cleanup and final receipts
with `receipt_schema_version = 2`. The observer checks the completed original run's
GitHub event, repository, workflow path, first attempt, successful conclusion and
head SHA, alongside the observer identity in the runner environment. Independent
cleanup always requires eight consecutive inventories showing absence. The original
run can use three only after it had a confirmed ID when cleanup started. Cleanup
checks current Pod details and explicit empty mounts before deletion. If the
provider omits mount information, cleanup reports an unresolved resource.

These checks rely on the GitHub runner and artifact origin. Self-reported observer
fields alone cannot authenticate a receipt copied outside Actions. Pin both artifact
digests before offline replay. Historic receipts retain their original schema.

## Evidence and reproduction

[Acceptance record](evidence/transfer-20261205-record.json) pins all artifact ZIPs, inner target archive, baseline CSV and independent receipt. Original result artifact **15923537790** includes both source/target archives and the executed contract. Recovery artifact **15923362268** contains fresh cleanup and `transfer-acceptance.json`; marker artifact **15923096632** binds the consumed authorization. Result/recovery retention ends **2027-01-04 UTC**; preserve downloaded original ZIPs before expiration. Do not rebuild ZIPs and treat their hashes as the originals.

On a clean checkout of controller `1f9e3d129371f42eba2d0cb27ad29462dcbc692f`, install `optuna==4.9.0`, verify the ZIP hashes from the record and safely extract the result to `original` and recovery to `independent`. Keep original bytes unchanged. A CPU-only reconstruction can copy independent cleanup into a separate output directory and call:

```python
from pathlib import Path
from shutil import copyfile
from runpod import paid_smoke, paid_transfer, cross_gpu

origin = Path("/absolute/path/original")
independent = Path("/absolute/path/independent")
output = Path("/absolute/path/local-verification")
output.mkdir(exist_ok=True)
copyfile(independent / "cleanup.json", output / "cleanup.json")
paid_smoke.OUT = output
report = paid_transfer.finalize(
    origin,
    run_id="47496660836",
    controller_sha="1f9e3d129371f42eba2d0cb27ad29462dcbc692f",
)
assert report == cross_gpu.read(independent / "transfer-acceptance.json")
```

This rechecks the original source receipts, target tests, studies, warm queues, raw confirmation statistics, provenance, actual GPU identity, contract, allocation and ordered independent absence. It does not contact RunPod or create a GPU Pod.

## Search coverage

A CPU replay of the accepted ZIP matched every target attempt against the *complete*
parameter dictionary. All trial numbers below start at zero. [All 16 studies and winner matches](evidence/transfer-20261205-coverage.md) · [All 288 target trials](evidence/transfer-20261205-trials.csv).

**GEMM seed 1.** In 24 attempts, warm visited 19 distinct configurations and cold visited 22.
Cold selected trial 17 (0.086474 ms during search, 0.086313 ms on confirmation).
The grid seed 0 winner was similarly fast (0.086444 ms confirmed). The two configurations
differed only in `GROUP_M` (8 and 4). Warm tried neither. It first tried its eventual
winner at trial 18 and remeasured it at trials 19, 20 and 21. Trial 20 set its search
best of 0.094080 ms, followed by 0.094434 ms on confirmation. The gap was already visible
during search. For GEMM seed 0, cold and warm selected identical parameters.

**What transferred.** The 4090 cold TPE seed 0 study visited 20 distinct GEMM configurations
in 24 attempts. None of the eight 5090 GEMM study winners appeared among those 20. In
the seed 1 warm study, the three queued source configurations ranked 10th, 9th and 5th
among the 19 tried, ordered by each configuration’s fastest completed search trial.
For RMSNorm, all eight target study winners belonged to the three queued configurations.
Its search space has just 12 configurations. The two workloads and two target seeds
provide descriptive coverage evidence. They cannot isolate the effect of the three
initial points on later TPE proposals.

### Reproduce on CPU

Use Python 3.10+ from the repository root and the original result ZIP from artifact
**15923537790** (or its byte-identical backup). The command checks the ZIP, contract,
4090 archive and 5090 archive against the [acceptance record](evidence/transfer-20261205-record.json)
before reading the study JSON. It requires only the Python standard library.

```bash
python -m runpod.diagnose_transfer original.zip > trials.csv
python -m runpod.diagnose_transfer original.zip --format markdown > coverage.md
diff -u runpod/evidence/transfer-20261205-trials.csv trials.csv
diff -u runpod/evidence/transfer-20261205-coverage.md coverage.md
```

Each CSV row retains the observed trial, its first matching trial, its target search
latency and the best seen through that attempt. The source columns refer only to
the prespecified 4090 cold TPE seed 0. Source and target ranks use distinct completed
configurations within the corresponding study and use the fastest recorded measurement
for repeats. Only a frozen winner has a held-out confirmation value.

A follow-up experiment could compare cold TPE, three ranked source points, and three
random legal initial points at the same total attempt budget across more paired search
seeds. Predeclare the seeds and the frozen-winner comparison before collecting new data.
