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

The v1 RunPod launcher expands three samplers and tests a different set of kernels. It rejects attention cases until a grid-only suite with its own correctness and confirmation checks is available.
The existing paid controller checks the workload against its pinned image. It will reject a checkout containing the new kernel until an updated image and source pin have been reviewed.
