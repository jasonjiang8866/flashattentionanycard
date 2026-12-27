# RTX 4090 Inference Speedrun

**Question.** Can one RTX 4090 deliver **3.57×** the latency-qualified output tokens/s of
the best stock vLLM configuration in a declared search, with the same Qwen3-8B weights
and quality gates?

**Status · proposed protocol, no measurements.** [Parameter sheet](inference-speedrun-4090-v1.json)
· [English protocol](#what-counts) · [中文概览](../README.zh-CN.md).
[Run the CPU rehearsal](#cpu-rehearsal) to validate the parameter sheet and replay synthetic requests.
[Check the pilot inputs and streaming client](#stock-pilot-rehearsal) on CPU. The GPU scoreboard is empty.

[Workload](#workload-and-clocks) · [Scoring](#scoring-and-quality) ·
[Search](#find-and-freeze-the-operating-points) · [Confirmation](#confirm-on-fresh-traffic)
· [Engineering choices](#where-to-spend-engineering-time) · [Cost](#cost-and-evidence)

## 中文实验计划

主赛道采用单张 RTX 4090、Qwen3-8B 和 BF16 权重及 KV 缓存。每次请求输入 512 个 token，
输出 128 个 token。用相同的一组原生参数分别调优原版 vLLM 和候选实现，各自锁定配置和并发。
完整流式请求要同时满足首 token 等待不超过 500 ms、后续平均每 token 不超过 40 ms，
才计入有效吞吐。每个窗口至少 95% 的请求须同时达标，另查卡顿、错误、质量和相同到达率下的延迟。

| 阶段 | 要回答的问题 | 通过后保留的证据 |
|---|---|---|
| 0 · CPU | 能否从逐请求记录重算分数，识别漏记和超时？ | 固定样例、失败样例、版本与语料清单 |
| 1 · 原生基线 | 原生 vLLM 的最佳已测服务能力有多高？ | 默认值、完整搜索表、显存和排队曲线 |
| 2 · 性能分析 | 首 token 慢还是逐 token 生成慢？瓶颈在哪？ | 分离计时和采样，按耗时占比选第一项改动 |
| 3 · 单变量实验 | 更快的算子能否改善整个服务？ | 同配置消融、输出核对、失败记录 |
| 4 · 独立确认 | 变换样本和执行顺序后仍能重复吗？ | 6 组配对、同流量复测、原始记录与 CPU 复算 |

里程碑为 **1.50× → 2.00× → 3.57×**。须完成全部六组，配对比值中位数达到目标，
且至少五组达到目标。不同优化的局部倍率不能连乘。未达标时，保留最佳合格结果、失败原因和下一轮假设。
正式筛选与确认最多安排 108 个窗口，含预热共 17,856 次请求。另计加载、试跑、开发、质量检查和诊断。
第一轮只需在 CPU 上验证评分和回放。后续单卡试跑先测原版，按实际速度估算时间和费用。
本计划不包含租卡授权。

## CPU rehearsal

[Open the original compact report](FAAC-Inference-P0.html) (中文, December 23).
Switch between 243 and 244 qualifying requests, then filter all 108 windows.
This snapshot records the original 52 tests. The expanded report below adds exact
milestone votes and more boundary cases. Both use the same frozen synthetic streams.

[Download the interactive report](FAAC-P0-Scorer.html) (中文) and open it locally
in a browser. Inspect all 108 synthetic windows, change the pass counts and
pair ratios, or export the replay and 22 boundary cases as JSON.

在仓库根目录运行下列命令即可复算合成样例。第一组的 1.984× 用来检查评分公式，
六组的中位数也刻意设为 1.984×。真实模型的分词、输出质量和 GPU 性能尚未验证。

Use Python 3.10+ from the repository root. The commands work with site packages
disabled. They do not load vLLM or Qwen, use the network, or allocate a GPU.

```bash
python -S -m examples.inference_speedrun plan
python -S -m examples.inference_speedrun boundaries
python -S -m examples.inference_speedrun fixture results/speedrun-p0
python -S -m examples.inference_speedrun replay results/speedrun-p0 \
  --expect-freeze db2ec200f47d17eb24635b7fa2386cac305203665fa54791b37a3b167f3e5d2d \
  > results/speedrun-p0-summary.json
```

The `boundaries` command exercises 22 synthetic cases and exits nonzero on an
unexpected decision. On eligible replays, inspect `ratios_exact`, `median_exact`
and `milestone_checks` for the six votes per threshold. Decimal display fields
can round up to the target. `target_reached` uses exact fractions. A valid
rehearsal exits zero even when it falls below the target.

The fixture needs a new directory and about 24 MB. It exercises 42 screen, 42
refinement, 12 capacity and 12 guard windows. The 5,184 warmups use separate
clocks. Only the 12 capacity windows can contribute to the ratio.
The first pair reproduces the [worked fixture](#scoring-and-quality). The other
pairs vary candidate duration to exercise order splits and whole-pair resampling.
The expected synthetic median is 248/125. No result from this command qualifies
as a hardware observation.

| Input | What replay checks |
|---|---|
| `manifest.json` | Exact canonical v1 plan hash, fixture schema, generator, profiles and 76 ordered split hashes. `prompt_ids` uses printable ASCII byte IDs. No actual model tokenizer runs. |
| `requests.jsonl` | One row per scheduled request in release order within each window. Verify the window, request, prompt and output digests, attempt, relative nanosecond clocks, finish and ordered `[receive_ns, delta_ids]` frames. A zero-length delta means metadata. |
| `freeze.json` | Rebuild the selection table and its raw input hash, both winners and the exact common rate before consuming confirmation rows. The external pin above also checks the known fixture. |
| `quality.json` | Exercise the thresholds with synthetic aggregate counts for the stock repeat and candidate. NLL deltas are totals in millionths of a nat. No logits, answers or model quality were measured. |
| `SHA256SUMS` | Check the four inputs against their recorded byte digests. Keep an independent copy of the checksums if the directory may change. |

The fixture treats auto as a distinct synthetic profile. Its two winners are
profile 1 at C=8 and profile 4 at C=16. The guard offers 256/125 requests/s
to both arms. Releases use the nearest integer nanosecond, ties to even.
The replay command reads raw observations, ignores previous summaries and emits
all window diagnostics. Exit 0 indicates a valid rehearsal, 1 a candidate miss
or failed reference, and 2 invalid evidence or arguments. No failed run emits a
headline ratio. Run `python -m pytest -q bo_kernel_tuner/tests/test_inference_speedrun.py`
for fault injection and boundary tests.

## Stock pilot rehearsal

**P1 · CPU checks only.** Verify a different input set from P0, then exercise the
client against a temporary HTTP server on the local machine. These commands have
no live target, model loader, provider API or GPU dispatch. The socket timings
describe a Python test server on the same CPU. They cannot set a baseline.

P1 使用固定版本 Qwen3-8B 的词表。四档并发各有 48 条预热和 32 条测量请求。
本地 HTTP 服务只生成模拟回复。它可以验证分词、计时和并发补位，不能衡量 GPU 推理速度。

```bash
python -S -m examples.inference_speedrun.pilot plan
python -S -m examples.inference_speedrun.pilot loopback results/stock-client
python -S -m examples.inference_speedrun.pilot replay results/stock-client
python -m pytest -q bo_kernel_tuner/tests/test_inference_pilot.py
```

Use a new output directory. The two reports for a single capture must agree.
A fresh capture will have different timestamps. The plan and ordered prompt
digests must stay fixed. Rows contain relative times, synthetic IDs and digests.
Response text, server IDs and host addresses are discarded.

| Pilot check | What the test covers |
|---|---|
| Workload | Seed 301, C = 1, 8, 16, 32. Eight disjoint splits contain 320 unique synthetic equipment logs. Each has 16 lines of 32 tokens. No padding, chat template or special tokens. The tiny fixed ID mapping lets CI rebuild all prompts offline. |
| Memory | BF16 raw KV needs 147,456 bytes per resident token. At 640 tokens, C = 32 would use 2.8125 GiB if all sequences were resident. Measure actual block availability after model load and graph capture. |
| Streaming | One completion per HTTP POST. Verify the echoed input, one stable stream identity, generated ID deltas, length finish, usage totals and final marker. Reject errors, late completion and malformed frames. Count all ID deltas at their observed frame times. |
| Scheduling | Start the first C slots together. Refill each slot as it drains. Record dispatch delay and completion on the same monotonic clock. Score the observation rows with the existing window logic. Pilot data cannot fill a confirmation slot. |

The wire contract follows the pinned vLLM [completion request](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/entrypoints/openai/completion/protocol.py)
and [streaming implementation](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/entrypoints/openai/completion/serving.py).
The parser expects one data line per event and requests final usage for independent counting.

### Verify a local Qwen3 snapshot

[File sizes and SHA-256](inference_speedrun/qwen3-8b.json) refer to
[the pinned snapshot](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218).
Seven small files were checked against their upstream objects. Expected hashes of
the five shards come from the [revision metadata](https://huggingface.co/api/models/Qwen/Qwen3-8B/revision/b968826d9c46dd6066d109eabc6255188de91218?blobs=true).
No weights are included. Supply an existing local directory. Only these two
commands need the optional `tokenizers` package (tested with 0.22.2).

```bash
python -m examples.inference_speedrun.pilot check /path/to/snapshot
python -m examples.inference_speedrun.pilot check /path/to/snapshot --weights
```

The first command checks the configuration files, vocabulary, merges, tokenizer
and weight index. It encodes and decodes all 320 full prompts with the pinned
tokenizer, comparing all 163,840 IDs. It reports zero verified weight shards.
The second also reads and hashes all five local shard files and rejects extra
safetensors. Neither command executes model code.

Before a real run, verify the serving image, resolved engine settings, host
isolation, actual KV capacity, stock repeatability, per-case quality and client
headroom at twice the observed peak event rate. A live pilot requires a separate
budget decision. Leave the 3.57× comparison empty until the full protocol passes.

## What counts

[OpenAI Voyager](https://openai.com/index/voyager/) reported a best-case hardware
budget of $28M for traffic that would otherwise take $100M, conditional on generation
speed. [SemiAnalysis](https://inferencex.semianalysis.com/news/2026-12-21-kimi-k31-pro-gb300-gpt-ada)
benchmarked Kimi K3.1 Pro on a different platform. We round 100/28 to **3.57** and
use it only as a stretch target. This experiment has its own workload and denominator.

| Comparison | What it answers | Counts toward 3.57× |
|---|---|---|
| Stock auto vs tuned stock | What did configuration alone buy? | No |
| Candidate vs stock at identical settings and client concurrency | Did the code change help? | Diagnostic |
| **B, frozen candidate / A, frozen best tested stock** | How much qualified capacity did the implementation add after tuning both? | **Yes** |
| Quantized weights or KV, a draft model, repeated prefixes, offload or extra devices | What changes with a different resource or precision contract? | Separate future studies |

The earlier [MiniMind results](MINIMIND.md) used batch 1, FP16 and full prefill logits.
On December 15, replacing 16 RMSNorms raised graph-replay prefill throughput by
22.50% at 128 tokens and 16.13% at 512. Eager prefill improved by less than 0.5%
on December 13. Neither run measured decode or multi-user service. Preserve these
as regression fixtures. Start the serving scoreboard empty.

## Freeze the system

- **One host and GPU.** Use one exclusive 24 GB GeForce RTX 4090 (sm89) under Linux.
  Place the server and a separate load generator on loopback with disjoint fixed CPU
  affinity. Use TP=PP=1. Keep power limits, clocks policy, CPU allocation, thermal
  conditions and driver fixed. Record temperatures, clocks, throttle reasons, power,
  VRAM and competing processes. Do not change device settings to rescue a run.
- **Model.** Pin [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218)
  and tokenizer to the same revision. Verify every shard, index, tokenizer, template
  and [config](https://huggingface.co/Qwen/Qwen3-8B/blob/b968826d9c46dd6066d109eabc6255188de91218/config.json)
  against the frozen manifest. Keep weights, activations and KV storage BF16, with
  the same permitted accumulation precision. No remote model code or weight changes.
- **Engine.** Start from [vLLM 0.35.0](https://github.com/vllm-project/vllm/releases/tag/v0.35.0)
  at the commit in the parameter sheet. Build an isolated serving environment. Lock the
  base image digest, resolved PyTorch, CUDA, Triton, attention libraries, compiler,
  tokenizer and client before timing. A and B differ only by the declared patch and
  selected settings. Verify sm89 startup, graph behavior, memory and streaming first.
  A missing backend or incompatible build stops this version pending review.
- **Common settings.** Context limit 4,096, GPU memory fraction 0.90, chunked prefill
  enabled, prefix caching off, seed 42. Disable offload, speculative decoding,
  quantization and response caching. Preserve stock automatic graph and attention
  dispatch in the reference. Record requested and resolved settings, including KV
  dtype, block size/count, compilation mode, backend and graph capture sizes.

**Memory check.** The model has 36 layers, 32 query heads, 8 KV heads and head size 128.
Each resident token needs 2 × 36 × 8 × 128 × 2 = **147,456 bytes** for BF16 keys and values.
At 640 tokens per sequence, 32 fully resident sequences use 2.8125 GiB of raw KV,
48 use 4.21875 GiB. About 16.4 GB of weight files already occupy much of the budget.
Measure actual block capacity after weights, workspaces and graphs. Client concurrency
includes queued requests and can exceed resident sequences.

## Workload and clocks

| Stream | Input / output tokens | Use |
|---|---:|---|
| Interactive | 512 / 128 | Primary capacity and common-rate guard |
| Long input | 2,048 / 128 | Isolate prefill and interference with decode |
| Long output | 128 / 512 | Isolate steady decode and KV growth |

Only the first row scores. For each diagnostic row run 32 measured requests at client
concurrency 1 and 8 on both frozen configurations, after separate warmup. Publish
per-row latency and throughput, including regressions. Never choose a row after timing.

1. Generate synthetic, non-sensitive text with unique identifiers and varied content.
   Tokenize once, verify exactly the declared lengths and freeze ordered token-ID
   lists. Reject padding, repeated prompts, special-token injection and duplicate IDs.
   Derive each split from its seed, workload, phase and window index. Reuse the same
   ordered requests for every comparable arm. Use disjoint warmup, search, diagnostic,
   quality and confirmation pools. The screen and refinement use one list per
   C across settings. Use one distinct list per pair and test in confirmation.
   Publish generator version and split hashes first. Retire opened holdouts from
   future tuning rounds. Any rules change requires a new version and fresh splits.
2. Stream [completions](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/entrypoints/openai/completion/protocol.py)
   with raw IDs, no extra special tokens, greedy sampling, one sequence, fixed
   `max_tokens`, `ignore_eos=true`, `stream_interval=1` and `return_token_ids=true`.
   Count actual emitted IDs exactly once. Log delta sizes and receive times. Skip
   metadata-only frames. Verify prompt IDs and output counts. Keep detokenization,
   transport, final flush and client processing in the measured path.
3. For each request use monotonic client time. Let `a` be release time, `f` and `l`
   the first and last frames with generated IDs, and `d` successful stream completion.
   TTFT = `f − a`, TPOT = `(l − f)/(output_count − 1)`, end-to-end = `d − a`.
   Record the largest gap between consecutive token-bearing frames and the final
   flush delay. Reject missing terminal markers, impossible timestamps, buffered
   single-frame replies, and any timeout at 30 s. Never fabricate per-token times
   for coalesced frames.
4. In capacity windows release the first C requests together. Refill a slot at
   completion until all N requests have been issued. Count from first release through
   last terminal event, including queueing and drain. Report client dispatch delay.
   In the open-loop guard schedule every release by wall time, even when earlier
   requests are still pending. Include dispatch lag in TTFT.

## Scoring and quality

A request qualifies only if successful **and** TTFT ≤ 500 ms **and** TPOT ≤ 40 ms.
Every scored window needs zero errors, at least 95% of all scheduled requests jointly
qualifying, and p99 of per-request maximum frame gaps ≤ 200 ms. Use nearest rank
`ceil(p × N)` with one-based indexing, including all completed requests. Timeouts,
truncation, OOM, retries, dropped requests and malformed streams cannot be discarded.

```text
G = sum(output token counts of qualifying requests) / elapsed window seconds / GPU count
R_i = G(B, capacity, pair i) / G(A, capacity, pair i)
score = median(R_1 ... R_6)
```

Count each output token of a qualifying request. Exclude input tokens, speculative
proposals, warmup and profiling. Report raw output tokens/s, requests/s, p50/p95/p99
TTFT, TPOT, frame gaps and end-to-end latency too.
[vLLM's built-in goodput](https://docs.vllm.ai/en/stable/cli/bench/serve/) counts
requests/s. Retain per-request records for the token-based score.

**Worked fixture, synthetic.** A serves 250 qualifying requests out of 256 in 100 s.
B serves 248 out of 256 in 50 s. With all other checks passing, A delivers 320 and B
634.88 qualified output tokens/s. That pair scores **1.984×**. At 243/256 the window
fails, even with higher raw throughput. Test both sides of the boundary at 243 and 244.

**Quality is a gate.** Before timing a candidate, require the following on development
cases. After freezing the winners repeat on untouched cases. Keep separate evaluation
inputs, no timed logging of logits, and a stock reference under identical batch shapes.

| Check | Planned acceptance |
|---|---|
| Kernel correctness | Finite outputs and FP32-reference checks on representative and tail shapes. For BF16 use the [existing tolerances](../runpod/MEASUREMENT.md) of rtol 0.02 and atol 0.15 elementwise. Test residual writes, paged KV boundaries, slot reuse and cross-request isolation where applicable. |
| Teacher forcing | Compare 64 sequences × 32 fixed continuation positions, using the same preceding IDs. Require finite logits, ≥99% top-1 agreement and mean NLL increase ≤0.01 nats/token versus A. Cover prefill and cached decode. |
| Greedy functional tasks | 64 key lookups and 64 integer problems with known answers. Freeze templates, disable thinking, allow natural EOS, cap at 64 new tokens, trim outer whitespace and require the exact canonical answer. At least 116/128 correct in each arm, with B losing at most one net correct answer. Count truncation as wrong. |
| Under load | Interleave tagged lookups with different prefixes and KV page lengths in a separate quality replay at each selected concurrency. Check the same task gates and retain paired answers and changed cases. Reject stale or cross-request output. |

[Online execution can vary with scheduling](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/docs/usage/reproducibility.md).
Measure stock against itself first. If repeatability fails the numerical gates, stop and
revise the protocol before competition. A seed alone does not guarantee identical text.
These checks bound regressions on this suite. They cannot establish general model parity.

## Find and freeze the operating points

**Proposed GPU pilot, requires separate approval.** Load stock only, check actual KV blocks
and streaming, repeat the quality control, then probe C = 1, 8, 16, 32 with 32 measured
requests each. Confirm the client keeps up using a local synthetic stream at twice
the observed peak event rate. Capture one unscored timeline each at low load and near
saturation. If no point passes, identify the cause and version any protocol changes
before evaluating candidates. This pilot cannot set a score.

**Development.** Change one factor at C = 8 and at the best
feasible pilot C. At each distinct C alternate stock and patched windows in AB then
BA order, with 64 measured requests per window. Hold engine knobs constant. Use
development traffic only. Keep a change for further study if it passes correctness
and its median paired G ratio reaches 1.05 at a tested C and stays at or above
0.95 at the other. An underloaded tie can advance only as a documented hypothesis for the
next capacity search. Log every rejected patch and the time spent on it.

**Formal search.** Freeze one candidate patch before both searches. Apply the identical
protocol below to stock and candidate. Profile choices are stock auto for the two
scheduler knobs, plus the Cartesian product of `max_num_seqs` in {8, 16, 32} and
`max_num_batched_tokens` in {512, 2048}. Keep chunked prefill enabled. The auto
profile retains both native defaults inside the common hardware and workload limits.

| Pass per implementation | Profiles | Client concurrency C | Measured requests per window | Windows |
|---|---:|---|---:|---:|
| Screen, seed 401 | 7 | 8, 16, 32 | 64 | 21 |
| Refine, seed 402 | Auto + best two non-auto profiles | 4, 8, 12, 16, 24, 32, 48 | 128 | 21 |

- Use a fresh server per profile and pass. Alternate which implementation starts by
  profile. Order profiles as auto, then ascending sequence cap and token budget.
  Sweep C in ascending order. Prime each window with 48 separate requests at the
  same load, drain fully and reset measurement counters. Apply this warmup rule to
  pilot, development and diagnostic windows too. Isolate compilation caches
  across servers. Report boot, compilation, warmup and capture times separately.
- Rank profiles by best eligible G. Break exact ties by lower p95 TTFT, then lower
  C, then profile order. Retain auto even if the screen is poor. Identical resolved
  settings share one result and consume their slots. Never give one side extra attempts.
  Record all invalid configurations and failed attempts. A workload OOM or SLO
  failure during search consumes the slot without qualifying. Infrastructure errors
  invalidate the search. Fewer than two eligible distinct
  non-auto profiles, a broken auto control or incomplete evidence stops selection.
- Select each winner from refinement only using the same rule. If either winner lies
  at the smallest or largest C, mark the sweep **unbracketed**. Extend both grids in
  a new plan before claiming the target. Also stop if the winning stock result is
  weaker than a verified stock setting on the same refinement traffic. Report every
  point including the auto frontier.
  Replay B at A's selected settings and C for attribution on the same refinement
  requests. Keep that result unscored.
- Freeze the source commits, patch, environment, requests, profile IDs, C values,
  runner, scoring rules and entire selection table by digest. A configuration-only
  change available to unmodified vLLM belongs in both searches. No retuning on holdout.

## Confirm on fresh traffic

Use the same physical card for both arms. Each arm in a pair gets a fresh server.
Run capacity first at that arm's locked C, then the common-rate guard after draining.
Use 48 separate warmup requests before each measured window. Never profile a timed
window. Reject evidence if the device, power policy, fixed software or CPU assignment
changes, if another workload occupies the device, or if thermal throttling occurs.
Record ordinary power-limit behavior separately. The pair shares prompt IDs and order for each test.

| Pair seed | 801 | 802 | 803 | 804 | 805 | 806 |
|---|---|---|---|---|---|---|
| Server order | AB | BA | BA | AB | AB | BA |

- **Capacity.** 256 measured requests per arm. Both arms must pass the same absolute
  latency and correctness gates. Separate C values estimate the best qualified
  service capacity found for each implementation.
- **Common-rate guard.** 128 other measured requests per arm at equal intervals.
  Freeze the rate at 80% of A's selected refinement **completed requests/s** (requests divided by
  elapsed seconds, including drain).
  For release index j starting at zero, use `a_j = t0 + j/rate`. Require both arms
  to pass the window gates with p99 client dispatch lateness ≤5 ms. B's p95 TTFT
  must be ≤1.05 × A's p95 TTFT + 2 ms. Apply ≤1.05 × A's p95 TPOT + 1 ms to TPOT.
  This checks latency at the same offered load. It contributes no extra throughput.
- **Decision.** Require all six pairs, every guard, the frozen quality checks and
  a median absolute deviation of stock G ≤10% of its median. Missing records or host drift
  invalidate the run. A candidate performance or quality failure is a recorded miss.
  A failed stock reference leaves the comparison unscored. Do not publish a
  partial headline ratio or replace any pair.
- **Report.** Use the mean of the middle two ordered ratios for the median.
  A milestone requires that unrounded median and at least five of six unrounded
  ratios to reach it. Publish all ratios, range, order split and a descriptive 95%
  paired bootstrap interval. Draw six whole pairs with replacement 10,000 times
  using one Python `rng = random.Random(357)` and successive `rng.randrange(6)` draws.
  Take the median each time, then use nearest-rank percentiles. Never resample individual tokens as independent runs.
  Describe any milestone as a single-session result until independently repeated.

## Where to spend engineering time

Use paired, uninstrumented windows for decisions. In separate runs, split time across
queueing, prefill, decode, sampling, CPU submission and transport. Inspect device
activity unions, graph hits, memory traffic, KV occupancy and preemptions. Confirm
the intended kernels actually ran. An unexplained timeline gap is not evidence of
a particular bottleneck.

| Evidence | First comparison | What would change the plan |
|---|---|---|
| Small decode batches show host gaps | Stock graph path vs the same path with one additional hot capture size. Use eager only to diagnose. | If stock already captures these shapes, move on. If a stock flag fixes it, strengthen A too. |
| Repeated residual and norm passes | Compare native fused residual + RMSNorm with one BF16 adapter based on [RMSNorm](../bo_kernel_tuner/kernels/rmsnorm.py). Check both returned states and epsilon. | Stop if the stock kernel is already fused and the measured share is small. |
| Prefill dominates TTFT | Compare the selected stock backend with a verified GQA prefill implementation on actual ragged lengths. Include layout conversions. | The [FA1 kernel](FLASH_ATTN.md) requires equal head counts and contiguous FP16 tensors. Implement and test BF16 GQA and masking before integration. |
| Decode slows with context or KV pressure | Isolate block-table access and KV reads. Compare one paged-decode change with identical cache precision and page contents. | Check partial pages, block reuse, uneven sequences and memory peaks. Do not materialize expanded K/V to fit FA1. |
| Queueing dominates mixed traffic | Replay a single scheduling change at locked settings, then compare the full searched curves. | Exclude any throughput win that sacrifices the latency guard. |
| Exact path plateaus | Record the best qualified result. Propose separate studies for speculative decoding, quantization, prefix reuse or offloading. | Give each a new control, quality contract and score. Keep the original denominator. |

**Feasibility check.** For a fixed serial path, even deleting a fraction p of elapsed
time gives at most `1 / (1 − p)` speedup. A 3.57× speedup would need about **72%**
of that path to disappear. Use measured non-overlapping shares to prioritize work.
Changing concurrency can change the bottleneck. Re-measure the full service after
each change and never multiply microbenchmark gains.

## Cost and evidence

At a common all-in hourly rate h, qualified tokens per dollar = `3,600 × G / h`.
The ideal hardware fraction for fixed demand is `1 / score`. At 3.57× this is
**28.01%**, or **71.99%** less capacity before rounding to whole machines. Actual
spend also includes startup, tuning, idle time, storage, transfer and cleanup.
Publish those costs separately from the steady-state ratio.

| Formal work only | Windows | Requests including 48 warmups per window |
|---|---:|---:|
| Two screens | 42 | 4,704 |
| Two refinements | 42 | 7,392 |
| Six capacity pairs | 12 | 3,648 |
| Six guard pairs | 12 | 2,112 |
| **Total before extras** | **108** | **17,856** |

This schedules 2,285,568 generated tokens if every formal window runs. At an
illustrative average 2 requests/s the request traffic alone would take 148.8 minutes.
Estimate a real ceiling from pilot rates per load, server startup count, development,
quality, diagnostics, data staging and cleanup. Reconcile the estimate with the approved
time and spend limits before any paid stage. A short budget can fund a separately
scoped pilot. It cannot turn partial confirmation into an accepted score.

**Implementation sequence.** Review each stage before moving on.

1. **CPU contract and replay.** [Rehearse the formal schedule](#cpu-rehearsal) and
   review the [boundary and corruption tests](../bo_kernel_tuner/tests/test_inference_speedrun.py).
2. **Untuned pilot.** Separately review the serving image and preflight. On one
   authorized card, validate the client, memory envelope and workload. Deliver a
   feasibility report and a cost estimate before a tuning campaign.
3. **Optimize and select.** Profile stock, develop one change at a time, then run
   the two equal searches. Publish the locked settings and hashes before opening
   confirmation results. If stock wins, record that outcome.
4. **Confirm and reproduce.** Replay the held-out pairs and diagnostics, recompute
   the score independently on CPU, and publish the latency–throughput curves,
   matched-load deltas, quality changes, per-pair data and exceptions.

**Proposed evidence bundle**

| File | Minimum contents |
|---|---|
| `manifest.json` | Protocol, commits, image, dependency lock, device/session identity, memory, clock policy, seeds, split hashes and resolved settings |
| `search.jsonl` and `freeze.json` | Every attempt, ordering, failures, settings, resource use, selection rule, winners, common rate and freeze digest |
| `requests.jsonl` | Pair, arm, workload, window, request ID, expected counts, relative release/send/frame/terminal times, delta counts, ID digests, finish reason and errors |
| `quality.json` and `telemetry.jsonl` | Per-case outputs or hashes and paired scores, NLL sums, token counts, temperature, clocks, power, peak VRAM, cache pressure and dispatch evidence |
| `summary.json` and `SHA256SUMS` | Recomputed eligibility, raw and qualified rates, ratios, intervals, cost assumptions and checksums for every input and result |

Use [paired confirmation](../bo_kernel_tuner/tuner/confirmation.py) as a design
reference. Its CUDA-event ratios do not measure a streaming service. Keep original
evidence private. Publish sanitized relative timestamps, synthetic inputs or a
reproducer, de-identified session labels and separate public checksums. Exclude
credentials, addresses, device UUIDs and provider identifiers. Preserve failed
attempts and stop on budget exhaustion. No automatic retry.

The [existing RunPod controls](../runpod/README.md) and [previous grants](../runpod/paid_policy.py)
remain unchanged. This proposal authorizes no allocation, workflow dispatch, image
publication or deployment.
