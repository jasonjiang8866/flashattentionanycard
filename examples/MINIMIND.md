# MiniMind-3 64M Dense prefill

Does replacing two RMSNorms per decoder block improve eager prefill? The native arm loads the unmodified upstream model. Its copy shares the same parameter values and keeps the tied LM head, Q/K norms, final norm and attention implementation. Only `input_layernorm` and `post_attention_layernorm` in each of the eight blocks use the adapter. The adapter flattens contiguous B×S rows, passes the original weight and module epsilon, and restores the input shape. Each successful launch increments its module's counter.

## Results

Verified with upstream SFT weights (63,912,192 unique parameters), seed 42, Python 3.12.16, PyTorch 2.9.1+cpu, Transformers 4.57.6 and FP32 inference. The CPU experiment uses a PyTorch reference with the same 2D launch interface. Every layer and logit passed exact equality (atol = rtol = 0).

| B × S | Calls to CPU adapter | Largest local norm error | Largest full-logits error | Logits shape |
|---|---:|---:|---:|---|
| 1 × 127 | 16 | 0 | 0 | 1 × 127 × 6400 |
| 1 × 128 | 16 | 0 | 0 | 1 × 128 × 6400 |
| 1 × 512 | 16 | 0 | 0 | 1 × 512 × 6400 |

**CUDA correctness, 768-wide RMSNorm latency, prefill p50 and tokens/s are pending.** The local host exposed zero CUDA devices. The earlier 1.270–1.278× RTX 4090 measurement used 4096×4096, a different PyTorch baseline and a CUDA-Graph protocol. [Source pilot](../runpod/PILOT_ACCEPTANCE.md)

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

## Single RTX 4090 validation on RunPod

The [manual workflow](../.github/workflows/runpod-gpu-minimind.yml) runs the same command on one Secure Cloud RTX 4090 with a CUDA 12.8 minimum. On `main`, enter the full reviewed commit as `expected_sha`. The default `confirm_paid_minimind=false` stages inputs and checks live capacity and budget. A separately authorized `true` dispatch rechecks these immediately before provisioning and consumes a single-use marker. A new dispatch or rerun cannot silently provision another GPU.

The December 12 grant limits total cost to US$10 and time to 1,000 minutes. The controller conservatively carries US$1.39 and 3,027 seconds of earlier project usage. It caps this attempt at 30 minutes including allocation, delivery, GPU checks and retrieval, with 10 minutes for cleanup. At the US$1.50/hour admission ceiling, the planned incremental GPU and 40 GB temporary disk estimate is US$1.004. The price comes from the live catalog at dispatch. Inspect the offline ceiling with `python -m runpod.paid_smoke plan --suite minimind`.

The Actions runner hashes the model, checkpoint, example and offline wheels before allocation. The authenticated worker verifies each chunk and the assembled bundle, runs the pinned image's 25 CUDA tests, then executes the example. The original artifact contains `result.json` with raw samples under `report.timings`. The [independent recovery workflow](../.github/workflows/runpod-minimind-cleanup.yml) checks the originating Pod's absence, then recomputes timings, call counts, and estimated cost. Require `minimind-acceptance.json` with status `accepted` for a complete result. A speedup below one is valid.
