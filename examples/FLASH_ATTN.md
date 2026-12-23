# Causal attention forward

[English overview](../README.md) · [中文概览](../README.zh-CN.md)

This standalone FP16 prefill experiment asks how much tuning the same Triton implementation helps at S=2048, D=64.
CUDA correctness, performance and the comparison with PyTorch Flash SDPA are still open.

每个程序处理一个查询块，先遍历完全可见的前缀，再处理带掩码的对角区域。
最后一个块只加载有效行列。以下命令可以在没有显卡的 Linux 环境使用，最后一节的 GPU 测试除外。
编译清单记录每个配置的去向，耗时和排名要等真卡验证后再报告。

[Inspect all 216 configurations in the W1 report](https://jasonjiang8866.github.io/peft-fine-tuning-recipes-classification/MiniMind-FA2-W1.html#fa2) · [Offline copy](MiniMind-FA2-W1.html)

## Contract

- [Kernel](../bo_kernel_tuner/kernels/flash_attn_fwd.py) inputs and output are contiguous FP16 tensors in batch, heads, sequence, feature order. Q, K and V have the same shape. Output storage must be separate. The only supported operation is causal self-attention with scale 1/√D, zero dropout and D of 64 or 128.
- One program owns a query tile. It streams K/V through a fully visible prefix and a masked diagonal. FP32 row maxima, normalizers and output accumulators are carried between tiles. The probabilities for the value dot product are cast to FP16. The kernel stores only the output. No inner autotuner runs.
- [Worker](../bo_kernel_tuner/tuner/worker.py) checks finite results against explicit FP32 attention in chunks of 256 queries with TF32 disabled in the evaluation process. The existing FP16 tolerances are rtol 0.01 and atol 0.02. The torch comparison forces Flash SDPA. An unavailable backend fails the comparison.
- The model batch is `--model-batch`. The number of captured calls per graph is `--batch`. Attention shapes have their own transfer signature. Existing GEMM, RMSNorm and MoE signatures are unchanged.

## Reproduce without a GPU

From the repository root, install the project dependencies and pytest. The interpreter checks used Python 3.12 on Linux, PyTorch 2.9.0 CPU, NumPy 2.2.6 and Triton 3.5.0. Use a fresh Python process for each command.

```bash
python -m pytest -q bo_kernel_tuner/tests/test_attention.py
python -m bo_kernel_tuner.run_benchmark \
  --kernel flash_attn_fwd --mode tune --method grid --seeds 0 --trials 54 \
  --model-batch 1 --q-heads 8 --kv-heads 8 --seq-len 2048 --head-dim 64 \
  --warmup 10 --batch 16 --repeats 15 --dry-run
TRITON_INTERPRET=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
  python -m pytest -q -m 'not gpu' bo_kernel_tuner/tests/test_flash_attn_fwd.py
python -m pytest -q -m compile bo_kernel_tuner/tests/test_compile.py
python -m examples.flash_attn_compile --arch 89 --shared-limit 101376 > sm89.jsonl
```

The small compile tests target sm80, sm86, sm89 and sm120 with a tail at S=129.
The [offline inventory](flash_attn_compile.py) generates separate cubins for aligned pointers and records static exclusions, compiler errors, shared memory and cubin digests. A compile error produces a nonzero exit after the inventory completes.

Each shape has 54 tuples from M and N in {32, 64, 128}, warps in {4, 8} and stages in {2, 3, 4}.
First exclude N>D, then N>M. With these tile sizes, every remaining N divides M.

| S | D | N>D | N>M after first check | Built for sm89 | Above 101,376 bytes per block |
|---:|---:|---:|---:|---:|---:|
| 2048 | 64 | 18 | 6 | 30 | 0 |
| 512 | 128 | 0 | 18 | 36 | 8 |
| 512 | 64 | 18 | 6 | 30 | 0 |
| 2048 | 128 | 0 | 18 | 36 | 8 |

The comparison uses the [previous 4090 pilot](../runpod/evidence/pilot-20261129-record.json) limit and Triton 3.5.0 with 16-byte pointer alignment.
Keep the 16 over-limit rows visible. Recheck compiled resources on the actual device. Passing the memory check alone gives no guarantee of launchability or accuracy.

## CUDA follow-up

Run the following on a supported NVIDIA GPU with the interpreter disabled.

```bash
python -m pytest -q -m gpu bo_kernel_tuner/tests/test_flash_attn_fwd.py
```

Require all 30 tests to run without skips. These cover tails, multiple batches and heads, prefix means, future K/V perturbations, sentinel writes and a graph comparison with forced Flash SDPA.
Report the fixed Triton configuration (64, 64, 4, 2), tuned Triton and Flash SDPA separately using new input seeds for confirmation. The current pair test is only a smoke check.

## FA1 grid and independent confirmation

The [dedicated runner](../runpod/attention.py) uses an existing GPU. It cannot create a Pod or publish an image.
The legacy v1 suite still rejects attention workloads and retains its three-sampler plan.

```bash
# CPU only. No torch, Triton, GPU probe or output directory required.
python -S -m runpod.attention --dry-run

# Only on an already attached RTX 4090 with the pinned dependencies.
python -m runpod.attention --run results/fa1-01 --device 0

# CPU only. Use the original checkout and the unpacked result directory.
python -m runpod.attention --verify results/fa1-01
```

**Test gate.** The runner checks PyTorch 2.9.0+cu128, Triton 3.5.0, Optuna 4.9.0, device identity
and the exact 30 CUDA case names above. A skip, failure or missing case stops the experiment before search.
The worker timeout applies to a single candidate or triplet. It does not bound the total run time or cost.

**Search.** The four cases run in the table order, starting with S=2048 and D=64.
Every study uses B=1, eight heads, FP16, a seeded GridSampler (seed 0) and all 54 points.
Each row is validated, pruned or recorded as failed. The 84 static exclusions count toward
the 216 attempts. Up to 132 isolated workers can compile, validate and time candidates.
Only successful trials can win. Search uses input seeds 17 and 18, timing the first.

**Confirmation.** Freeze the lowest valid search median per shape before measuring on new inputs.
Each row below represents a separate process. Within each process the three arms share inputs,
10 warmups per arm, 16 calls per CUDA Graph and 15 timed replays. The first seed in each row is timed.

| Order | Input seeds | Order | Input seeds |
|---|---|---|---|
| ABC | 19, 20 | CBA | 21, 22 |
| BCA | 23, 24 | ACB | 25, 26 |
| CAB | 27, 28 | BAC | 29, 30 |

- A uses the preselected Triton configuration M=64, N=64, 4 warps and 2 stages.
- B uses the frozen winner. If it equals A, record a tuning ratio of 1 and keep both measurements for noise analysis.
- C forces PyTorch Flash SDPA. A separate untimed profile after the last triplet checks the ATen dispatch
  and the CUDA kernel names for that shape. Missing CUDA profiler support or fallback invalidates the comparison.

For each shape, take the median of six within-process latency ratios A/B and C/B.
A ratio above 1 favors B. The primary shape qualifies for a repeat when A/B reaches 1.05
and B wins at least five times against A. This is a follow-up criterion for a single session.
The comparison says nothing about model throughput or the relative efficiency of TPE and random search.

**Evidence.** Each case keeps Optuna storage, all attempted configurations, worker logs, the frozen
winner and six triplet files. A successful run writes `summary.json` and a sibling tarball.
CPU verification checks file hashes and recomputes the results, including each search winner,
from the raw records. Preserve the original archive separately. Local checksums alone do not authenticate its origin.
An ordinary worker or validation error leaves an incomplete archive with the failed phase and no accepted ranking.
Keep raw artifacts private since device IDs and environment details may be present.

### Image validation before GPU use

The [image workflow](../.github/workflows/runpod.yml) runs the [FA1 check](../runpod/attention_image.py)
in a separate container with networking disabled. Both PR builds and manually requested publications
check the embedded source revision, the pinned PyTorch, Triton and Optuna versions, and the runner's dry run.
The CPU interpreter runs all 29 numerical tests in a fresh Python process. A skipped test fails the check.
A separate process compiles the full aligned sm89 grid and checks each record against the planned shape,
tile, exclusion reason and shared memory limit. The fixed control must fit the historical 4090 limit.
Other over-limit tiles stay in the inventory and the search budget stays unchanged.

The image check and the FA1 controller use the same validator. Both inventories must match the
ordered grid with exactly eight fields for an exclusion. Compiled rows also require both hashes,
shared bytes and the over-limit flag. Duplicate JSON keys and unexpected fields fail validation.
Each compiled tile must match the reviewed PR #43 instruction digest and shared memory size.
The CPU regression suite replays the independent local inventory against that same reference.

The workflow retains `fa1-offline.json` in the `fa1-offline-<SHA>` validation artifact or the
`runpod-publication-<SHA>` publication artifact. The file includes the plan, executed test IDs,
per-shape counts, shared bytes and two hashes per compiled tile. For PR builds the SHA identifies the tested merge commit.

- `cubin_sha256` covers the complete file, including debug paths and file timestamps.
- `text_sha256` covers only the executable `.text._flash_attn_fwd` section. Compare this together with
  the shape, parameters and shared bytes across builds. Equal instruction bytes alone cannot establish
  equal runtime behavior. Keep compiler options unchanged when comparing results.

[PR #43 offline evidence](../runpod/evidence/fa1-sm89-20261220/README.md) preserves all 216 rows
and 29 interpreter identities. All 132 instruction hashes and shared memory sizes matched the independent build.
The 16 tiles above the historical limit remain in the grid. CUDA correctness and performance are still open.

For a local comparison, install the pinned `pyelftools` from [the image requirements](../runpod/requirements.txt)
and add `--hash-instructions` to the sm89 command above. To run the full check, set `IMAGE` to an image built
from a reviewed checkout and run from that checkout.

```bash
docker run --rm --network none --entrypoint /opt/venv/bin/python "$IMAGE" \
  -m runpod.attention_image --expected-revision "$(git rev-parse HEAD)" > fa1-offline.json
```

**Deployment.** This check runs without a GPU and cannot establish CUDA correctness or performance.
The historical paid image predates attention. Its controller still rejects the changed workload.
A new reviewed image digest, provisioning checks and independent cleanup are separate from this attached-device runner.

### Single 4090 validation

1. Inspect the offline plan with `python -S -m runpod.paid_smoke plan --suite attention`.
   The price in this command is hypothetical. Only the live preflight reads capacity and rates.
2. Publish the reviewed main SHA using [image validation](../.github/workflows/runpod.yml).
   Give the [manual FA1 workflow](../.github/workflows/runpod-gpu-attention.yml) that same
   `expected_sha` and the successful `publication_run_id`. Leave `confirm_paid_fa1` off.
   The preflight verifies the GHCR digest and revision, interpreter identities and sm89 instruction
   hashes against PR #43. It checks ownership, Secure Cloud availability, CUDA 12.8, pricing,
   monthly headroom and agreement of the two account reads. Investigate any discrepancy before launch.
3. Only with separate approval for one run, repeat the dispatch with confirmation enabled.
   Admission rechecks the current main SHA, price and budget. A durable marker precedes the
   single create request. Do not retry an ambiguous request. A failed attempt can consume the marker.
   The controller allows one 4090 at up to US$0.90/h and 40 GB of temporary disk without volumes.
   The US$1 and 60-minute limits include up to 50 minutes for startup, work and transfer
   (150 seconds reserved for transfer) plus 10 minutes for cleanup. These are controller
   estimates. A provider outage or delayed deletion can overrun them.
4. Require both a successful original run and [independent acceptance](../.github/workflows/runpod-attention-cleanup.yml).
   Each observer checks for absence eight times. The second runner reconciles the exact owned Pod
   before reading artifacts, including after a failed or cancelled attempt. A cleanup receipt alone
   cannot certify timings. Only `attention-acceptance.json` with `status=accepted` qualifies.

The controller verifies the raw archive on the ephemeral runner. Public artifacts retain the archive
hash, CUDA case names, all grid outcomes, timing samples, normalized Flash dispatch evidence and both
cleanup receipts. Device UUIDs, Pod IDs, raw profiles, exception strings, environment dumps, SQLite
and the full archive stay off public Actions artifacts. For CPU replay on the originating checkout
with Optuna installed, run the following in the repository root after placing `measurements.json` there.

```bash
python -c 'from pathlib import Path; from runpod import attention, paid_attention; print(paid_attention.replay(attention.read(Path("measurements.json"))))'
```

### 中文速览

在仓库根目录运行 `python -S -m runpod.attention --dry-run` 即可查看 4 个形状、216 个配置和 24 组三方复测。
实际运行仅使用已接入的 RTX 4090，先检查 30 个 CUDA 测试，再按形状逐一完成搜索与复测。
A/B 衡量同一内核的调优收益，C/B 衡量相对 PyTorch Flash SDPA 的表现。比值大于 1 表示调优配置更快。
如果固定配置本身获胜，调优收益按零报告。仅有离线编译结果时，不能据此推断真卡速度。
