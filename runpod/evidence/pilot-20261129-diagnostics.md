# Verified pilot diagnostics

Archive SHA-256: `d35d497853fb6673f783adffbfeec0a650004a1fa20ff09ed82b56e68cb96a24`.

Rebuilt from verified trial records and raw-sample-verified confirmation summaries.

| Case | Method | Seed | Attempts | Duplicates | Unique / domain | Search ms | Confirm ms | Paired speedup | Target attempt |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| gemm_fp16 | grid | 0 | 24 | 0 | 24 / 432 | 0.111488 | 0.111608 | 1.007376 | 1 |
| gemm_fp16 | grid | 1 | 24 | 0 | 24 / 432 | 0.116928 | 0.116832 | 0.962476 | miss |
| gemm_fp16 | random | 0 | 24 | 1 | 23 / 432 | 0.126014 | 0.126557 | 0.889278 | miss |
| gemm_fp16 | random | 1 | 24 | 0 | 24 / 432 | 0.111232 | 0.111517 | 1.009777 | 3 |
| gemm_fp16 | tpe | 0 | 24 | 4 | 20 / 432 | 0.111098 | 0.111097 | 1.012015 | 8 |
| gemm_fp16 | tpe | 1 | 24 | 3 | 21 / 432 | 0.111424 | 0.111488 | 1.008393 | 3 |
| rmsnorm_fp16 | grid | 0 | 12 | 0 | 12 / 12 | 0.018482 | 0.018624 | 1.269706 | 5 |
| rmsnorm_fp16 | grid | 1 | 12 | 0 | 12 / 12 | 0.018368 | 0.018557 | 1.276806 | 1 |
| rmsnorm_fp16 | random | 0 | 12 | 5 | 7 / 12 | 0.018430 | 0.018524 | 1.278346 | 4 |
| rmsnorm_fp16 | random | 1 | 12 | 4 | 8 / 12 | 0.018422 | 0.018523 | 1.277942 | 1 |
| rmsnorm_fp16 | tpe | 0 | 12 | 3 | 9 / 12 | 0.018368 | 0.018551 | 1.276493 | 2 |
| rmsnorm_fp16 | tpe | 1 | 12 | 3 | 9 / 12 | 0.018364 | 0.018588 | 1.274147 | 1 |

- One GPU/session and two search seeds; no general TPE or transfer conclusion.
- Duplicate configurations consume attempts and are independently remeasured.
- Coverage counts unique attempted configurations, including failed/pruned trials.
- The target is the observed case-cohort best times 1.05, chosen post hoc; hits are exploratory.
- Missing target hits remain null (right-censored); failed/pruned attempts remain counted.
- Paired speedup is the median of baseline/candidate pair ratios; below 1 means regression.
- Pair intervals describe one frozen winner/device/session, not cross-seed uncertainty.
