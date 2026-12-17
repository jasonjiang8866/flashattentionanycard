# MiniMind-3 64M Dense prefill

Does replacing two RMSNorms per decoder block improve eager prefill? The native arm loads the unmodified upstream model. Its copy shares the same parameter values and keeps the tied LM head, Q/K norms, final norm and attention implementation. Only `input_layernorm` and `post_attention_layernorm` in each of the eight blocks use the adapter. The adapter flattens contiguous B×S rows, passes the original weight and module epsilon, and restores the input shape. Each successful launch increments its module's counter.

**The model benefit varied across two RTX 4090 runs.** Eager RMSNorm ran about 1.8× faster in both. Eager prefill throughput rose less than 0.5% on December 13 and about 6.6% on December 15. On December 15 we also measured CUDA Graph replay, where changing only the norms raised prefill throughput by 16–23%.

## RTX 4090 results · 2026-12-15

One Secure Cloud RTX 4090 in EUR-IS-2, driver 595.112.07, Python 3.12.16, PyTorch 2.9.0+cu128, Triton 3.5.0 and Transformers 4.57.6. Both backends used the same upstream SFT weights, FP16, batch 1, seed 42 and full logits. Each row compares native → Triton **within one execution mode** on that GPU. We used 10 warmups per arm and 30 alternating pairs. Profiling started after timing finished.

| S | Mode | RMSNorm p50 (µs) | Norm speedup | Prefill p50 (ms) | Latency change | Tokens/s | Throughput change |
|---:|---|---:|---:|---:|---:|---:|---:|
| 128 | Upstream eager | 73.30 → 40.39 | 1.815× | 6.7090 → 6.2945 | −6.18% | 19,079 → 20,335 | +6.59% |
| 128 | Static eager | — | — | 6.5693 → 6.1612 | −6.21% | 19,485 → 20,775 | +6.62% |
| 128 | Graph replay | 11.725 → 1.387 | 8.453× | 1.0322 → 0.8426 | −18.37% | 124,013 → 151,918 | +22.50% |
| 512 | Upstream eager | 77.18 → 43.02 | 1.794× | 6.7447 → 6.3265 | −6.20% | 75,911 → 80,929 | +6.61% |
| 512 | Static eager | — | — | 6.2689 → 5.8863 | −6.10% | 81,673 → 86,981 | +6.50% |
| 512 | Graph replay | 14.501 → 1.734 | 8.365× | 1.4824 → 1.2765 | −13.89% | 345,386 → 401,101 | +16.13% |

Triton won 15/15 native-first and 15/15 Triton-first pairs in every row. The static control changes only the full forward, so it has no separate isolated norm measurement. Graph timings cover replay on fixed inputs. They exclude graph setup and reuse a captured output buffer. See [how the three modes differ](#cuda-graph-and-profiler-diagnostics).

### Trace counts

The 20 profiler files cover eight isolated RMSNorm traces and twelve full prefill traces.
Each isolated trace contains 32 calls at hidden size 768. The native implementation executed
256 GPU kernels across those calls and Triton executed 32. That saves seven kernels per norm.
All 16 replacements ran in every Triton prefill trace, accounting for **16 × 7 = 112 fewer GPU
kernel executions** per forward.

Each row below pairs two prefill traces. The counts come from the host launch API events
and device kernel events in the [recorded trace summaries](../runpod/evidence/minimind-20261215-record.json).
The last column shows native p50 minus Triton p50, computed from the **unprofiled** samples before rounding.

| S | Mode | Host launches, native → Triton | GPU kernels, native → Triton | Prefill p50 saved (µs) |
|---:|---|---:|---:|---:|
| 128 | Upstream eager | 468 → 356 | 468 → 356 | 414.54 |
| 128 | Static eager | 466 → 354 | 466 → 354 | 408.10 |
| 128 | Graph replay | 1 → 1 | 466 → 354 | 189.59 |
| 512 | Upstream eager | 476 → 364 | 476 → 364 | 418.22 |
| 512 | Static eager | 474 → 362 | 474 → 362 | 382.57 |
| 512 | Graph replay | 1 → 1 | 474 → 362 | 205.91 |

Static eager and graph replay executed the same number of kernels for each backend.
Replay submitted the entire graph with one `cudaGraphLaunch`. At S=128, replay saved
189.59 µs from a 1.0322 ms baseline, raising throughput by 22.50%. Eager saved 414.54 µs
from a 6.7090 ms baseline, raising throughput by 6.59%.
In a separate unprofiled pass the median CUDA stream span during replay fell from
1,027 to 839 µs at S=128 and from 1,481 to 1,275 µs at S=512.

### Verification and limitations

**Limits.** The two dates used different physical cards. The native eager baseline itself went from about 3.0 ms to 6.7 ms. The second run also prepared graphs before eager timing. These runs cannot isolate host load, clocks or preparation effects. The small change between the two eager controls on December 15 suggests that removing the upstream scalar read alone does not explain the larger graph speedup. Neither run measured decode.

**Validation.** All 25 GPU tests passed. For S=127, 128 and 512, all 48 local checks and all three full-logits checks passed. Maximum absolute errors were 0.001953125 and 0.04296875 respectively. Each static and replay output matched its own backend's eager result exactly. Both verifiers parsed all 20 traces. Both cleanup receipts recorded eight consecutive observations of absence. From create intent through independent confirmation, 528.83 seconds at US$0.89/hour plus temporary disk gave a conservative estimate of US$0.1316. Actual charges may differ.

[Execution](https://github.com/jasonjiang8866/flashattentionanycard/actions/runs/49439121855) · [Independent acceptance](https://github.com/jasonjiang8866/flashattentionanycard/actions/runs/49440381930) · [Raw timing samples, trace summaries, digests and receipts](../runpod/evidence/minimind-20261215-record.json) · [Measured revision](https://github.com/jasonjiang8866/flashattentionanycard/commit/4a3378fb7dd8335df0c5cfd82614323ea1f35a8b)

Recompute the medians and check the archived samples and receipts offline. The raw Chrome files are in `minimind.tar.gz` inside [the original Actions artifact](https://github.com/jasonjiang8866/flashattentionanycard/actions/runs/49439121855/artifacts/16832962347), scheduled to expire on January 14, 2027.

```bash
python -m examples.minimind_summary runpod/evidence/minimind-20261215-record.json
python -m unittest runpod.tests.test_paid_minimind.MiniMindRecord
```

The December 18 CPU replay verified the original archive and all 20 trace hashes.
To repeat that check, place `minimind.tar.gz` from the original artifact in the repository
root. This reads the traces directly from the archive and compares the recomputed
summaries with the independent acceptance record.

```bash
python - <<'PY'
import json
from pathlib import Path
from runpod.minimind_trace_check import verify_traces
from runpod.paid_minimind import check_timings

record = json.loads(Path("runpod/evidence/minimind-20261215-record.json").read_bytes())
verified = verify_traces(record["result"], Path("minimind.tar.gz"), check_timings)
if verified != record["independent_acceptance"]["diagnostics"]:
    raise SystemExit("Trace replay differs from the independent receipt")
print(verified["traces"], "traces verified")
PY
```

## RTX 4090 results · 2026-12-13

**RMSNorm took 46% less time. End-to-end prefill was effectively tied.** The median throughput gain stayed below 0.5% at both lengths, and the sign of the paired latency difference depended on execution order.

One RTX 4090 (driver 595.112.07), Python 3.12.16, PyTorch 2.9.0+cu128, Triton 3.5.0 and Transformers 4.57.6. Both arms used the pinned upstream SFT checkpoint in FP16, batch 1, seed 42 and full logits. Each entry shows native → Triton, after 10 warmups and 30 alternating pairs per length.

| S | RMSNorm p50 (µs) | Speedup | Prefill p50 (ms) | Latency change | Tokens/s | Throughput change |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 30.167 → 16.279 | 1.853× | 2.9923 → 2.9821 | −0.34% | 42,776 → 42,923 | +0.34% |
| 512 | 30.017 → 16.177 | 1.856× | 3.0550 → 3.0407 | −0.47% | 167,593 → 168,384 | +0.47% |

The isolated norm won 30/30 pairs at each length. Prefill won 20/30, with median savings of just 10.2 and 14.4 µs when comparing the two arms' p50s. Native latency MAD was 15.7 and 19.1 µs respectively. A hot loop of 32 isolated calls and a single synchronized forward measure different amounts of dispatch and synchronization overhead. Multiplying the isolated saving by 16 would overstate the observed model benefit.

| S | Native first, Triton wins | Median paired saving | Triton first, Triton wins | Median paired saving |
|---:|---:|---:|---:|---:|
| 128 | 6/15 | −11.5 µs | 14/15 | +35.5 µs |
| 512 | 5/15 | −21.3 µs | 15/15 | +46.0 µs |

For this order check, subtract Triton time from native time within each pair and then take the median. Even indices in the zero-based sample arrays are native-first. One run cannot establish a repeatable model speedup. The [earlier 1.270–1.278× pilot](../runpod/PILOT_ACCEPTANCE.md) used 4096×4096, a different baseline and CUDA Graphs.

All 25 GPU tests passed. At S=127, 128 and 512 every forward executed exactly 16 replacements. Across all three lengths the largest local absolute error was 0.001953125 and the largest full-logits error was 0.04296875. All 48 local comparisons and all three logits checks passed the tolerances below.

[Original run](https://github.com/jasonjiang8866/flashattentionanycard/actions/runs/49107275541) · [Independent acceptance](https://github.com/jasonjiang8866/flashattentionanycard/actions/runs/49107992153) · [Raw samples, inputs and receipts](../runpod/evidence/minimind-20261213-record.json)

To recompute the archived metrics and check the cleanup receipts offline, run `python -m unittest runpod.tests.test_paid_minimind.MiniMindRecord` from this repository. The benchmark ran at FAAnyCard commit `95e485451615dc2a80ebc55ffb30022166f31aad`.

## CPU wiring check

Verified with upstream SFT weights (63,912,192 unique parameters), seed 42, Python 3.12.16, PyTorch 2.9.1+cpu, Transformers 4.57.6 and FP32 inference. The CPU experiment uses a PyTorch reference with the same 2D launch interface. Every layer and logit passed exact equality (atol = rtol = 0).

| B × S | Calls to CPU adapter | Largest local norm error | Largest full-logits error | Logits shape |
|---|---:|---:|---:|---|
| 1 × 127 | 16 | 0 | 0 | 1 × 127 × 6400 |
| 1 × 128 | 16 | 0 | 0 | 1 × 128 × 6400 |
| 1 × 512 | 16 | 0 | 0 | 1 × 512 × 6400 |

## Reproduce

Run from this FAAnyCard checkout in a Python environment containing PyTorch. The example verifies the SHA-256 of the upstream Python file and checkpoint before use. The checkpoint is public and approximately 138 MB.

```bash
python -m pip install 'transformers==4.57.6'
git clone https://github.com/jingyaogong/minimind.git ../minimind
git -C ../minimind checkout --detach 96de8920ad12d888fb5c1c8ab4a42065f4c2ed98
curl -fL --retry 2 -o ../full_sft_768.pth \
  https://huggingface.co/jingyaogong/minimind-3-pytorch/resolve/edba70ec15e06bc4280fbb96ac3383d73a7eab91/full_sft_768.pth
```

The checkpoint SHA-256 is `5b8c49f6c9d965092e651cafeeaeb8705558632b3fd4ac8ab319cbc5a3cbc4a0`. To reproduce CPU wiring, use the following command. CI can supply `--seeded-weights` in place of the checkpoint to exercise a full, deterministically initialized model offline.

```bash
python -m examples.minimind_prefill --device cpu \
  --minimind ../minimind --checkpoint ../full_sft_768.pth --output results/minimind-cpu.json
```

On one available NVIDIA Ampere-or-newer GPU, including an already authorized RunPod Pod, use the same checkout and inputs. For a fresh Python 3.12 virtual environment on a compatible CUDA host, install the project's pinned GPU environment with `BO_PYTHON="$(command -v python)" bash runpod/install.sh` and then install Transformers as above. No provisioning workflow is required for this command.

```bash
CUDA_VISIBLE_DEVICES=0 python -m examples.minimind_prefill --device cuda \
  --minimind ../minimind --checkpoint ../full_sft_768.pth --batch 1 --lengths 128 512 \
  --warmup 10 --repeats 30 --output results/minimind-cuda.json
```

## Reading the CUDA report

- All computations use eval/inference mode. Both FP16 arms take identical seeded token IDs, disable KV caching and return all positions and 6,400 logits per position. Each adapter is checked against its upstream module on the same activation (atol/rtol 0.002/0.002). The final logits of the two independent forwards must agree at atol/rtol 0.05/0.01. All fixtures include S=127. Nonfinite values or a numerical mismatch fail the CLI before timing. Coverage failures raise an error.
- The isolated norm uses the captured input to block 0, at [B,S,768], including the adapter's reshape and output allocation. Fixed parameters are `ROWS_PER_CTA=4`, `num_warps=4`, `BLOCK=1024`. Every prefill calls the kernel exactly 16 times. The JSON records per-layer counts during validation and during measurement, plus the separate operator calls.
- After correctness and warmup, each pair alternates native-first and Triton-first. Both arms use synchronized host wall time, including eager dispatch. One operator sample averages 32 hot calls. Each model sample times one full forward. Under `timings.<S>`, `rmsnorm` and `prefill` retain all samples, median (`latency_ms`), MAD, percent latency change and native/Triton speedup. Prefill throughput is B×S×1000 / median ms. Values below 1× indicate a slowdown.

## CUDA Graph and profiler diagnostics

The isolated norm saved about 14 µs per call in the original run. The entire forward saved only 10–14 µs. To investigate where the time goes, compare both backends within each mode on one GPU.

| Mode | Prefill computation | Question |
|---|---|---|
| `eager` | Original MiniMind forward and all logits | Can we reproduce the first run? |
| `static_eager` | Embedding, original decoder blocks, final norm and LM head on fixed inputs | How much does the change to a capturable forward affect the result? |
| `graph` | Replay of the exact `static_eager` computation | Does reducing per-op host dispatch change the native/Triton gap? |

The [pinned upstream model](https://github.com/jingyaogong/minimind/blob/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98/model/model_minimind.py) checks `freqs_cos[0, 0]` in Python on every forward. A CUDA scalar read blocks ordinary graph capture. The static paths check initialized RoPE buffers before capture and omit that branch, the unused auxiliary loss and the output container. Compare replay to **static eager** to control for these changes. The difference between the two eager modes includes all three changes.

On CPU with the pinned SFT checkpoint, B=1 and S=127, 128 and 512, both static paths matched the original FP32 logits exactly. Both CPU and CUDA traces showed one `aten::_local_scalar_dense` per upstream eager forward and zero in the static path. The CPU regression also checks the scalar read at B=2 and S=127.

### Run on an available GPU

Use the checkout, pinned environment and inputs from [Reproduce](#reproduce). Keep the GPU idle and use a fresh trace directory. For the default two lengths the command produces 20 Chrome traces, one per workload, mode, backend and length. It uses the local device and makes no provisioning requests.

```bash
CUDA_VISIBLE_DEVICES=0 python -m examples.minimind_prefill --device cuda \
  --minimind ../minimind --checkpoint ../full_sft_768.pth \
  --batch 1 --lengths 128 512 --warmup 10 --repeats 30 --op-inner 32 \
  --trace-dir results/minimind-traces --output results/minimind-diagnostics.json
python -m examples.minimind_summary results/minimind-diagnostics.json
```

Use `--diagnostics` in place of `--trace-dir DIR` to run the unprofiled comparisons alone. Omitting both keeps the original CLI and report layout. For a quick offline comparison of the archived eager samples, run `python -m examples.minimind_summary runpod/evidence/minimind-20261213-record.json`.

### Interpret the results

1. **Correctness first.** After the original tolerance checks, static and replay outputs must match each backend's own eager result exactly, including S=127. The runner fills the captured output with NaNs before the validation replay. It checks actual adapter counts during capture and counts replay submissions separately. Capture failures never switch to eager.
2. **Unprofiled latency.** The original `timings` hold eager wall samples. `diagnostics.measurements.<S>.<workload>.<mode>` adds the other wall samples and order splits. Use even repeat counts. Each isolated graph contains 32 norm calls by default, each model graph one prefill. All reported latencies are per unit. Compare p50, MAD and both order splits before drawing conclusions.
3. **Submission and stream spans.** A second alternating pass records host time through submission and elapsed CUDA event time on the same stream. Submission includes any blocking inside the call. The stream can wait for host work. These clocks overlap, so subtracting them cannot isolate Python time.
4. **Profiler evidence.** Only after timing finishes does Kineto record a separate sample per trace. The submitting thread's nested ranges are charged once in priority order to launch APIs, synchronization APIs, other CUDA APIs, ATen, Python frames and remaining time. Python frames can include uninstrumented native work. The GPU section merges overlapping kernel intervals and reports gaps between them. Other work such as copies can occupy those gaps. Raw trace totals are per sample in µs. The summary divides by the unit count. Profiling perturbs execution, so use wall samples for speedups.

Inspect traces in Perfetto. Missing Python frames, CUDA activity, expected launch type or Triton kernel counts invalidate the trace run. Look for `diagnostics.trace_error` in the report. This requires Kineto/CUPTI with individual graph kernels visible. Traces may include local paths, so check them before sharing.

The optional GPU integration test uses the pinned source and seeded weights. To exercise the CPU regression with official weights, use the second command.

```bash
MINIMIND_SOURCE=../minimind python -m pytest -q examples/test_minimind_diagnostics.py -m gpu
OMP_NUM_THREADS=2 MINIMIND_SOURCE=../minimind MINIMIND_CHECKPOINT=../full_sft_768.pth \
  python -m pytest -q examples -m 'not compile and not gpu'
```

## Single RTX 4090 validation on RunPod

The [manual workflow](../.github/workflows/runpod-gpu-minimind.yml) ran the original eager comparison on one Secure Cloud RTX 4090 with a CUDA 12.8 minimum. **The December 13 grant is closed.** Both the original and independent jobs observed eight consecutive inventory checks with the Pod absent. The conservative estimate from create intent through independent confirmation was 475.65 seconds and US$0.1184, including the temporary disk at a GPU rate of US$0.89/hour. Actual invoiced cost may differ.

The controller preserved the original US$10 / 1,000-minute limits and US$1.39 / 3,027-second prior reserve for audit. The default `confirm_paid_minimind=false` is a read-only preflight. Use `python -m runpod.paid_smoke plan --suite minimind` to inspect the closed policy offline.

**The December 15 grant is also closed.** It allowed one graph and profiler study with US$1 and 40 minutes including cleanup. Inspect it offline with `FAAC_MINIMIND_TRACE=1 python -m runpod.paid_smoke plan --suite minimind`. The original and independent jobs each recompute the paired results and verify all 20 raw traces in `minimind.tar.gz`. A successful cleanup alone does not establish a valid measurement.

The Actions runner hashes the model, checkpoint, example and offline wheels before allocation. The authenticated worker verifies each chunk and the assembled bundle, runs the pinned image's 25 CUDA tests, then executes the example. The original artifact contains `result.json` with raw samples under `report.timings`. The [independent recovery workflow](../.github/workflows/runpod-minimind-cleanup.yml) checks the originating Pod's absence, then recomputes timings, call counts, and estimated cost. Require `minimind-acceptance.json` with status `accepted` for a complete result. A speedup below one is valid.
