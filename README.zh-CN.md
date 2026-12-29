# bo-kernel-tuner

[English](README.md) | **简体中文**

基于 **Optuna multivariate TPE + Triton** 的硬件感知 GPU 算子调优与跨架构迁移实验框架。
独立调优器支持 GEMM、Fused RMSNorm、MoE grouped GEMM，以及实验性的
[FlashAttention-2 因果前向内核](examples/FLASH_ATTN.md)。
目标平台为 Linux + NVIDIA CUDA、compute capability 8.0 及以上，包括 Ampere 与 Blackwell。

[W1 交互报告 · FA2 离线编译清单](https://jasonjiang8866.github.io/peft-fine-tuning-recipes-classification/MiniMind-FA2-W1.html#fa2) · [离线 HTML](examples/MiniMind-FA2-W1.html)

[CPU 调优策略交互报告](examples/FAAC-CPU-Policies.html) · 下载后用浏览器打开，可逐步回放 3,456 场 GEMM 和 RMSNorm 合成搜索。

## 项目进度

### RTX 4090 上的 MiniMind-3 64M Dense 整模型 prefill

用 Triton 替换解码器中的 16 处 RMSNorm 后，**每次 prefill 少执行 112 个 GPU kernel**。
[2026 年 12 月 15 日实测](runpod/evidence/minimind-20261215-record.json)使用同一份 SFT 权重和输入，
以 FP16 运行并输出所有位置的 logits。每个箭头表示同一执行模式下的原生实现 → Triton。
批大小为 1，每对测量轮换执行顺序，共测 30 对，按各自的延迟中位数计算吞吐量。

| 序列长度 | Eager RMSNorm 加速比 | Eager prefill（tokens/s） | CUDA Graph 回放（tokens/s） |
|---:|---:|---:|---:|
| 128 | 1.815× | 19,079 → 20,335 (+6.59%) | 124,013 → 151,918 (+22.50%) |
| 512 | 1.794× | 75,911 → 80,929 (+6.61%) | 345,386 → 401,101 (+16.13%) |

[12 月 13 日在另一张 RTX 4090 上的实测](runpod/evidence/minimind-20261213-record.json)中，
单算子加速比相近，Eager 整模型吞吐量却只提高了 **0.34% 和 0.47%**。
CUDA Graph 使用固定输入，计时不含图捕获。两次实验均未测量 decode。

[复现步骤](examples/MINIMIND.md#reproduce) · [20 份 trace 的计数核对](examples/MINIMIND.md#trace-counts)

### RTX 4090 推理挑战 · 实验计划

固定模型质量和延迟要求，单张 RTX 4090 的达标输出吞吐能否达到本轮调优后原生 vLLM 的 **3.57 倍**？
[查看 Qwen3-8B 实验计划](examples/INFERENCE_SPEEDRUN.md) · [拟定参数](examples/inference-speedrun-4090-v1.json)。
[运行 CPU 评分器](examples/INFERENCE_SPEEDRUN.md#cpu-rehearsal) · [下载离线交互报告](examples/FAAC-P0-Scorer.html)。
下载后用浏览器打开 HTML。报告仅使用合成数据，尚未实测 GPU 推理性能。

### 算子调优与跨卡迁移

**2026-12-15 · [CPU 完整回放 648 次提案](runpod/INITIALIZATION_REPLAY.md)**。
其中 137 次为重复配置。固定原有搜索轨迹，每个配置只保留首次测量，36 组中仅 3 组换了最优配置。
另对首次重复时的三种替换策略比较了覆盖率，未推算未测配置的 GPU 延迟。
下载 [RTX 5090 交互回放](examples/FAAC-5090-Replay.html) 后用浏览器离线打开，可逐轮查看这 3 组的最优配置如何变化。

**2026-12-13（新加坡时间）**。[RTX 5090 初始化对照实验](runpod/INITIALIZATION_RESULTS.md)已完成实机测量和原始数据复核。
25 项 GPU 测试通过，完成 36 组搜索、**648 次尝试和 216 对独立复测**。
在种子 2–7 上，用 RTX 4090 排名前三的配置初始化，相对随机三个合法起点的复测延迟变化为
**GEMM -0.382%，RMSNorm +0.040%**。结果按种子计算延迟比再取中位数，负值表示源端前三组延迟更低。
两个算子各赢 3/6 个种子，未见稳定收益。[清理经过与费用](runpod/INITIALIZATION_RESULTS.md#recovery-and-accounting)。

| 里程碑 | 已验证状态 | 证据 / 下一项交付 |
|---|---|---|
| M0：执行链路 | PRO 6000 Blackwell MIG 24GB 验收通过；19 项 GPU 测试、18 项 study、36 次尝试 | [M0 运行](https://github.com/jasonjiang8866/flashattentionanycard/actions/runs/43743010737) |
| M1：PyTorch 基线与独立复测 | 同型号 GPU 验收通过；25 项 GPU 测试、18 项 study、108 个配对 worker | [M1 验收](runpod/M1_ACCEPTANCE.md) |
| 单卡大 shape pilot | RTX 4090 验收通过；FP16 GEMM 2048³、RMSNorm 4096×4096，两个搜索 seed | [Pilot 运行](https://github.com/jasonjiang8866/flashattentionanycard/actions/runs/46254063829)、[独立清理](https://github.com/jasonjiang8866/flashattentionanycard/actions/runs/46256159141) |
| 证据入库与 CPU 诊断 | 验收、来源和预算记录已入库；从固定哈希归档重建确定性诊断 | [验收与复现](runpod/PILOT_ACCEPTANCE.md)、[诊断报告](runpod/evidence/pilot-20261129-diagnostics.md) |
| 跨卡准备与验证 | 源端准备及 16-study cold/warm 验证层已随 #19 合并；诊断随 #18 合并 | [跨卡实验约定](runpod/CROSS_GPU.md) |
| 跨卡执行与验收 | RTX 5090 验收通过；288 次尝试全部完成，独立清理及本地凭证重算通过；单次授权关闭 | [跨卡验收记录](runpod/TRANSFER_ACCEPTANCE.md) |
| RTX 5090 初始化对照 | 两个算子各用六个新种子比较冷启动、源端前三与随机三点，单次授权已关闭 | [结果与搜索覆盖](runpod/INITIALIZATION_RESULTS.md) |

此前 **RTX 4090 源端 pilot** 中，相对 PyTorch，RMSNorm 配对加速比中位数为 **1.270–1.278×**，GEMM 为 **0.889–1.012×**，
其中 Random seed 0 和 Grid seed 1 退步。216 次尝试均完成，**23 次属于重复配置的独立重测**，
符合原有协议。报告保留所有方法、seed 和未达目标项，并分开呈现搜索最优值与新输入上的独立复测。
两个 seed、单设备单会话的结果仍不能证明 TPE 优势、跨卡迁移收益或生产性能。

Pilot 临时 Pod 已删除，并经独立流程确认不存在。GPU 与临时磁盘增量费用保守估算为
**$0.380590**；计入此前 $0.41 预留后累计 **$0.790590**，向上预留 **$0.80**。
创建意图至独立确认不存在共 **25.49 分钟**，向上计入 **1,530 秒**，占用本次 US$10 / 500 分钟额度。
上述费用是估算，非供应商账单。**已完成的单次 pilot 已关闭付费启动入口**，账面余量不会自动开启下一轮；
旧 smoke 窗口同样保持过期。详见[证据与费用口径](runpod/PILOT_ACCEPTANCE.md)。

[首轮 5090 实验](runpod/TRANSFER_ACCEPTANCE.md)中，GEMM seed 1 热启动延迟比冷启动高 9.41%。
[CPU 回放](runpod/TRANSFER_ACCEPTANCE.md#search-coverage)显示，GEMM 种子 1 的冷、热启动各尝试 24 次，分别覆盖 22 和 19 个配置。热启动没有测到冷启动种子 1 和网格搜索种子 0 的最优配置。
[后续对照实验](runpod/INITIALIZATION_RESULTS.md)分别检查了搜索覆盖和独立复测延迟。
原流程清理失败。恢复流程已删除实例，独立流程确认实例不存在。本轮未获得正式付费验收回执，单次授权已用完。

冻结赢家、新输入 seed、交替顺序、原始样本与统计边界见 [M1 测量协议](runpod/MEASUREMENT.md)。

## RunPod 一键实验

已提供 [RunPod 脚本、固定依赖 Dockerfile 和完整操作说明](runpod/README.md)。
在 RunPod GPU Pod 中检出 `main` 后执行：

```bash
bash runpod/bootstrap.sh smoke --output /workspace/bo-kernel-tuner/results/smoke-01
```

现有 smoke 套件验证原有 GPU 用例，完成 GEMM、RMSNorm、MoE 的 FP16/BF16 小规模对照、出图和打包。注意力前向使用[独立的四组 Grid 扫描与三方复测](examples/FLASH_ATTN.md#fa1-grid-and-independent-confirmation)。
`performance`、跨 GPU warm-start 及经过产物校验的 study 级恢复见上述文档。

## 安装

使用独立 Python 3.10+ 环境。安装与驱动兼容、包含目标 GPU 架构的 PyTorch CUDA wheel，再安装本项目。
建议两台机器使用相同 Python、PyTorch、Triton、Optuna 版本，并保存完整环境。

```bash
git clone https://github.com/jasonjiang8866/flashattentionanycard.git
cd flashattentionanycard
git switch main
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
python -m pip freeze > environment-lock.txt
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'
```

开发依赖范围见 `pyproject.toml`。初始离线代码生成测试固定 Triton 3.5.0；CPU CI 覆盖 Optuna 4.5.0/4.9.0。
这些是验证基线，不代表任意驱动/软件组合已通过 GPU 验证。

## 目录

```text
bo_kernel_tuner/
├── configs/search_spaces.py
├── kernels/
│   ├── __init__.py
│   ├── gemm.py
│   ├── flash_attn_fwd.py
│   ├── rmsnorm.py
│   └── moe_grouped_gemm.py
├── tuner/
│   ├── __init__.py
│   ├── hardware.py
│   ├── engine.py
│   ├── transfer.py
│   └── worker.py
├── analysis/plot_metrics.py
├── tests/
│   ├── test_correctness.py
│   ├── test_compile.py
│   ├── test_engine.py
│   └── test_analysis.py
└── run_benchmark.py
```

`worker.py` 隔离 CUDA context。单个候选的编译错误、OOM、精度失败、进程崩溃或超时不会作为成功测量写入数据库，也不会污染后续 trial。

## 快速验证

```bash
# 不加载 CUDA，不生成性能数据：
python -m bo_kernel_tuner.run_benchmark --dry-run --kernel gemm

# CPU 回归；不安装 GPU 依赖也可单独执行：
python -m pytest -q -m 'not gpu and not compile'

# Triton 离线编译到 sm80/sm86/sm120，注意力额外覆盖 sm89。
python -m pytest -q bo_kernel_tuner/tests/test_compile.py

# 在 GPU 机器上执行真实数值/计时检查：
python -m pytest -q -m gpu

# 小型端到端冒烟：三个搜索器、同一空间、同一 attempt 预算。
python -m bo_kernel_tuner.run_benchmark \
  --kernel gemm --device 0 --profile smoke --mode compare \
  --m 127 --n 193 --k 257 --seeds 0 --trials 4 --startup-trials 2 \
  --output results/smoke-gemm
```

GPU correctness 测试覆盖 FP16/BF16、非 tile 整数倍、单元素、空 expert、不均匀 expert 和多种 launch 配置。
每个正式 trial 也必须先通过默认两组输入 seed 的 FP32 reference 校验，才允许进入计时。

## 同一 GPU 上比较搜索器

```bash
python -m bo_kernel_tuner.run_benchmark \
  --kernel gemm --mode compare --dtype bf16 --device 0 \
  --m 2048 --n 2048 --k 2048 --trials 100 \
  --seeds 0,1,2,3,4 --output results/ampere-gemm

python -m bo_kernel_tuner.run_benchmark \
  --kernel rmsnorm --mode compare --m 4096 --n 4096 \
  --trials 12 --startup-trials 3 --seeds 0,1,2,3,4 \
  --output results/ampere-rmsnorm

python -m bo_kernel_tuner.run_benchmark \
  --kernel moe_grouped_gemm --mode compare --n 2048 --k 1024 \
  --expert-tokens 0,16,64,256,1024,32,8,128 --trials 100 \
  --seeds 0,1,2,3,4 --output results/ampere-moe
```

`--mode tune --method grid|random|tpe` 运行单个搜索器。
`--time-budget 600` 增加每个 study 的端到端秒数预算；`--trial-timeout 180` 限制每个子进程。
数据库提交与终止清理可能使实际总耗时略超预算，实际耗时会完整记录。

每个 study 使用单个 GPU、`n_jobs=1`。每个 seed 内搜索器顺序随机化，以减轻固定执行顺序引起的温度漂移；
同时运行其他 GPU 工作仍会干扰测量，应在独占、稳定的环境下实验。

### 搜索空间和公平性

| 算子 | 可调参数 | full 空间 |
|---|---|---:|
| GEMM | BLOCK_M/N/K、GROUP_M、num_warps、num_stages | 432 |
| RMSNorm | ROWS_PER_CTA、num_warps | 12 |
| 因果注意力前向（FP16） | BLOCK_M/N、num_warps、num_stages | 每个形状 54 点，静态检查后剩 30 或 36 点 |
| MoE grouped GEMM | BLOCK_M/N/K、CTA_MULTIPLIER、num_warps、num_stages | 432 |

三种方法使用**完全相同的 categorical domain**。GridSampler 以 seed 随机排列笛卡尔积，避免词典序偏差；
随机搜索有放回采样，TPE 也允许重复，重复配置会重新测量并标记。
有效 attempt 预算统一为 `min(--trials, grid_size)`，避免 Grid 已穷尽后让其他方法继续使用更多预算。
失败和静态剪枝同样消耗 attempt。小于完整空间的 Grid 实验属于预算受限的网格前缀；不能称为穷尽基准。

TPE 显式启用 `multivariate=True`。`--startup-trials` 是开始拟合前的随机探索数量；
小空间使用较小 startup 数。RMSNorm 的 12 点空间是有意保留的负对照：网格搜索可能更合适，不能预设 BO 胜出。

硬件感知来自设备属性读取、合法性检查、资源估算与以 SM 数量决定 MoE CTA 数量。
它不是以架构特征为输入的跨设备 surrogate model。TPE 仍为每个 GPU 独立建立模型。

### 资源约束

- 自动读取 GPU 名称、UUID、compute capability、SM 数、显存、每 block shared memory 和线程限制。
- 默认检查线程数、RMSNorm 实现上限和注意力分块约束（N 不能超过 D 或 M）。
- shared-memory 公式是 pipeline 的**近似值**，不会默认作为硬约束误删合法配置。
  `--heuristic-smem` 显式开启启发式剪枝，需独立做消融实验。
- 真正的资源可行性由 Triton 编译器和 CUDA launch 判断；成功配置记录编译后的 shared memory、registers 和 spills。
- 没有可靠静态公式能完全预测寄存器占用、编译器布局与 occupancy，代码不会伪造这些上界。

## 3090 → 5090 的 warm-start

两台设备无需在同一主机。复制源端 `result.json` 即可，目标端必须使用相同代码、搜索空间和 workload（含 dtype、shape、expert 分布及 data seed）。
GPU 编号是当前进程中、经过 `CUDA_VISIBLE_DEVICES` 映射后的逻辑编号。

```bash
# 在 3090 上运行前面的 bf16 GEMM 比较，得到 ampere-gemm/tpe-seed-0/result.json。
# 在 5090 上，使用同一代码版本并复制该文件：
python -m bo_kernel_tuner.run_benchmark \
  --kernel gemm --dtype bf16 --device 0 --mode compare \
  --m 2048 --n 2048 --k 2048 --trials 100 --seeds 0,1,2,3,4 \
  --warm-start results/ampere-gemm/tpe-seed-0/result.json --top-k 5 \
  --output results/blackwell-gemm-transfer
```

目标端会比较 Grid、Random、冷启动 TPE、warm-start TPE。
迁移模块对源 GPU 完成且数值合法的 trial 按 latency 排序，去重并检查目标 GPU 的静态约束，再 `enqueue_trial`。
**不通过 `add_trial` 导入源 GPU 的目标值。** 排队参数在目标 GPU 上重新编译、校验和计时，并计入目标预算。
源文件 SHA-256、源/目标硬件和候选数量会写入 provenance。

这是参数排名先验/初始化迁移，并不是把源端 TPE posterior 原样搬到目标 GPU。
初始 warm trial 也参与目标端 TPE 的后续训练。若 warm 数少于 startup 数，会继续随机探索直到达到 startup 阈值。

为避免只挑一个幸运源 seed，正式实验应预先固定源 study，或对源 seed 分别重复整组迁移。
warm-start 曲线默认只统计目标端开销；源 GPU 搜索成本需要单列，计算 amortized savings 时也要计入。
反向 5090 → 3090 迁移应独立执行，以检验迁移的不对称性。

## 结果、图表和统计

```bash
python -m bo_kernel_tuner.analysis.plot_metrics \
  results/ampere-gemm results/blackwell-gemm-transfer \
  --output results/figures --target-factor 1.05
```

每个 study 输出：

| 文件 | 内容 |
|---|---|
| `study.sqlite3` | Optuna trial 状态、参数、measurement 和实验 metadata |
| `result.json` | 原子替换的实验快照、最佳有效配置和全部 attempted trials |
| `trials.csv` | 便于 pandas/R 读取的逐 trial 表 |
| `logs/trial-N.log` | 隔离 worker 的编译、CUDA 或精度失败日志 |

结果目录拒绝覆盖。每个 trial 后保存快照；被中断的实验标记 `interrupted`，当前版本不提供自动 resume。
全部候选失败时没有 best，CLI 返回非零状态，不会生成“成功”的调优结果。

分析模块按硬件、workload、代码、依赖版本、测量协议、预算和剪枝选项划分 cohort。
不同 GPU 的收敛曲线不会混合聚合。相同 cohort 内要求各方法 seed 集一致且不重复。

- `convergence.pdf/png`：按 attempt 和端到端时间绘制 best-so-far，中位数及跨 seed IQR。
  使用共同观测区间；在所有 seed 都有有效 incumbent 前不画聚合值，避免只保留成功 seed 的偏差。
- `tuning_time.pdf/png`：总调优时间与每个 seed 的观测点。
- `summary.csv`：成功/失败/剪枝/唯一配置计数、最佳耗时、到达目标的 attempt 与秒数。
- `paired_comparisons.csv`：配对 seed 的 baseline/candidate 比值，大于 1 表示 candidate 更快；
  至少 3 对时输出固定随机种子的 5,000 次 bootstrap percentile 95% CI。
  任一配对未达到目标则不计算该指标的比值，保留 hit rate 与缺失值，避免删掉失败样本后夸大加速。
- `parameter_shift.pdf/png`：不同硬件/seed 的最佳参数热力图，颜色表示候选序号归一化值，数字表示真实参数。
  它是参数偏移的描述图，不把离散候选间距离解释成物理距离。

目标阈值默认是 cohort 中**已观察到的最优 latency × 1.05**，不是已知全局最优。
未到达目标的 run 作为右删失样本保留。以上 CI 与阈值比较用于探索性分析；论文中的确认性结论应使用预先定义的目标与独立重复实验。

### 测量协议

1. 每个候选在独立进程与空 Triton/CUDA 磁盘缓存中编译，重复候选也遵守相同规则。
2. FP32 reference 禁用 TF32。FP16 使用 `rtol=0.01, atol=0.02`；BF16 使用 `rtol=0.02, atol=0.15`。
   两组随机输入、NaN 填充输出可检测漏写和非有限值，日志记录最大绝对误差。容差需结合真实 workload 再评估。
3. 在 side stream 预热后捕获默认 32 次 launch 的 CUDA Graph；30 次 replay 分别用 CUDA events 计时并除以 batch。
   objective 为中位数，保留全部 sample、MAD、最小/最大值。
4. 计时排除 Python dispatch、输入生成、reference 和编译；端到端 search wall time 则包括这些成本、进程启动、Optuna 和检查点开销。
5. 同一输入/输出 buffer 重用，属于 hot-buffer/cache 协议。小 RMSNorm 可能主要受 cache/launch 限制，不能把结果直接称为 DRAM 带宽。

最佳配置的搜索统计量存在 winner's curse。使用 [M1 独立复测](runpod/MEASUREMENT.md)冻结该配置后与 PyTorch 基线配对测量，
分别报告搜索 best 和新输入上的复测值。重放样本不当作独立重复；论文仍应增加独立会话和真实 shape 验证。

## 建议实验矩阵

| 维度 | 初始设置 |
|---|---|
| 架构 | RTX 3090 / Ampere，RTX 5090 / Blackwell，记录真实硬件 metadata |
| dtype | FP16、BF16 分开分析 |
| GEMM | `(1024,1024,1024)`、`(2048,2048,2048)`、`(127,193,257)`、瘦长矩阵 |
| RMSNorm | rows 4096，hidden 1024/4096/8192，另测非 2 次幂 hidden |
| MoE | balanced、skewed、包含空 expert 的相同总 token 数 workload |
| search seed | 至少 5 个，正式结论建议增加独立重复 |
| 预算 | GEMM/MoE 25/50/100；RMSNorm 最多 12；另做同 wall-time 预算实验 |
| transfer | cold、top-1/5/10 warm，两个方向分别测试 |
| 消融 | 默认硬约束 vs 启发式 shared-memory 剪枝 |

不应预设 TPE 更快。报告失败率、负迁移和无显著收益的 workload；只在完整网格全部测量后，才能讨论该离散空间内的经验最优值。

注意力前向当前只支持连续 FP16 因果自注意力，要求 Q 和 KV 头数相等，D 为 64 或 128。
当前内核未覆盖 backward、FP8、AMD/Intel、非 contiguous layout、MoE routing/scatter 和 Blackwell 专用 TMA/warp-specialization。
这里只比较搜索方法找到此实现最佳配置的效率，不宣称超过 cuBLAS 或厂商最优算子。

## 参考

- [Optuna TPESampler](https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.TPESampler.html)
- [Optuna GridSampler](https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.GridSampler.html)
- [Optuna enqueue_trial](https://optuna.readthedocs.io/en/stable/reference/generated/optuna.study.Study.html#optuna.study.Study.enqueue_trial)
- [Triton matrix multiplication tutorial](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html)
- [Triton grouped GEMM tutorial](https://triton-lang.org/main/getting-started/tutorials/08-grouped-gemm.html)
- [PyTorch CUDA Graphs](https://pytorch.org/docs/stable/notes/cuda.html#cuda-graphs)
