# RTX 3090 / RTX 5090 探索性 pilot

`configs/pilot.json` 填补 smoke 与 performance 之间的预算空档，复用同一 engine、
测量协议、三种 sampler、结果验证和 study 级恢复；默认入口仍为 smoke。
本文件保留跨卡实验方案，**3090/5090 cold/warm 尚未运行**。

2026-11-30 SGT 更新：单卡 cold 先在 **RTX 4090** 完成验收，25 项 GPU 测试、
12 项 study、216 次搜索、72 个配对 worker 均通过，并独立确认清理。
[RMSNorm 的约 1.27× 收益与两项 GEMM 退步](PILOT_ACCEPTANCE.md)均保留；
这不代表 3090/5090 或迁移已验收。累计预留 $0.80、本次计时 1,530 秒，
已完成的 US$10 / 500 分钟单次授权关闭；以下手动命令是未来实验方案，不构成新的付费启动。
此前 MIG 小型 smoke 见 [M1 验收记录](M1_ACCEPTANCE.md)。

2026-12-02 SGT：新增 [跨架构准备与证据验证层](CROSS_GPU.md)，可复用已验收的
4090 源归档、冻结 seed=0/top-3，并验证目标 16-study cold/warm 归档。
当前先覆盖 Ada 源端的可复用路线；3090/Ampere 源端需另有验收证据。
付费控制器接入和真实目标 GPU 运行仍待开展。

## 固定协议与候选预算

| Workload | Shape / dtype | 搜索空间 | 每方法、每 seed 的 attempts | TPE startup |
|---|---|---:|---:|---:|
| GEMM | M=N=K=2048 / FP16 | full，432 组 | 24 | 6 |
| RMSNorm | M=4096, N=4096 / FP16 | full，12 组 | 12 | 3 |

GEMM 用于观察矩阵乘法 tile、warp、pipeline 参数；RMSNorm 用于观察归一化的行并行与内存访问参数。
这些是代表性工作负载选择，不是对两张卡实际瓶颈的测量结论。缩减 shape/dtype/case 数量，
保留 full 搜索域：GEMM 是截断的 seeded Grid Search，RMSNorm 的 Grid 可以遍历整个小搜索域。
RMSNorm 不足以代表大空间中的 BO 收敛，仅作小空间对照。

- 搜索 seeds 固定为 `[0, 1]`；输入 data_seed 使用 Workload 默认值 17，两个验证输入为 17、18。
- 每次候选 warmup=10、repeats=15、batch=16、validation_seeds=2。
- Grid、Random、multivariate TPE 使用同一搜索空间及相同 **attempt** 上限。
  失败、剪枝、超时、重复候选均消耗一次；Random/TPE 不保证相同 unique 配置数。
  不补跑失败候选以凑齐成功次数。方法顺序按 seed 打乱。
- 每个 worker timeout=60 秒；不设置 study `time_budget`，避免不同算法因时间截止而得到不同候选数。
  这是候选预算控制，不是收费上限，也不是保证完成时间。出现 timeout 时保留失败证据；
  若要调整 timeout，应对两卡所有方法统一协议并使用新目录，不能仅给失败方法额外预算。
- 所有候选仍为独立进程、冷编译，测量为 CUDA graph / 重用热 buffer；
  收敛速度包含失败成本，不能将 kernel latency 与调优总时间混为一谈。

| 阶段 | Studies | 最大 attempts |
|---|---:|---:|
| 一张卡 cold pilot | 12 | 216 |
| 两张卡分别 cold pilot | 24 | 432 |
| 目标卡 cold + warm pilot | 16 | 288 |
| 3090 cold + 5090 cold/warm（推荐迁移路线） | 28 | 504 |

启用六次独立配对复测后，单卡 cold 另需 72 个 paired worker，目标 cold+warm 另需 96 个；
上述推荐迁移路线共需 168 个。每个 paired worker 的 timeout 同为 60 秒；
需在搜索之外另计复测、GPU 测试、启动、传输和清理的总预算。跨卡控制器尚待实现，不能直接沿用 smoke 时限或已关闭的单卡授权。

单卡 cold 的 worker timeout 之和为 12,960 秒（3.6 小时），目标 cold/warm 为 17,280 秒（4.8 小时）。
这只是极端情况下的 worker 时间额度，**不是预期时长或整套运行上限**；GPU 测试、数据库、
报告与归档有额外开销。下方普通 runner 不会停租，使用者需负责清理；已验收的付费单卡工作流另有自动清理与独立恢复。
中断后的 study 可能从头重跑，因此恢复会增加实际累计计算量；上表不包含被归档的旧尝试。

## 先 dry-run，再由操作者启动

在两台独立 Linux 主机上使用相同的当前 M1 镜像 digest：

```text
ghcr.io/jasonjiang8866/flashattentionanycard-runpod@sha256:972e5e3fbfbc80fde96cbfadfd117e5501fa81d6ce4899295dc8122af632f37d
```

镜像源码和 revision label 均为 `f979f1af25b5e9e4a3254ec2e195cf681c61e84d`；
[发布证据](https://github.com/jasonjiang8866/flashattentionanycard/actions/runs/43898896512) 与完整离线验证说明见 [README.md](README.md#当前-m1-实验镜像)。
本镜像包含 GPU-test device-selection 修复、PyTorch 基线与独立复测，已通过 MIG smoke 及 RTX 4090 单卡 pilot。
旧 2026-10-30 和 2026-10-28 digest 仅供历史复现；后者不含 pilot。
镜像内工作目录为 `/opt/bo-kernel-tuner`，配置为 `runpod/configs/pilot.json`。
Docker 无 GPU dry-run 命令见 README；必须覆盖默认 CMD，避免自动启动真实实验。

如无法访问 GHCR，或后续镜像发布失败，保留源码 bootstrap 路径：

```bash
git clone https://github.com/jasonjiang8866/flashattentionanycard.git
cd flashattentionanycard
git checkout --detach f979f1af25b5e9e4a3254ec2e195cf681c61e84d
python -m runpod.launch pilot --confirm-repetitions 6 --dry-run --output /workspace/results/3090-pilot
# 以下安装及真实 smoke 仅供后续由操作者在 GPU 主机上执行，本次未执行：
# bash runpod/bootstrap.sh smoke --output /workspace/results/smoke-01
```

GPU preflight 继续要求
torch 2.9.0+cu128、CUDA runtime 12.8、Triton 3.5.0，实际兼容性仍待两卡 smoke 验证。

以下命令从仓库根目录运行。dry-run 不导入 torch/triton，不创建实验目录，也不检查真实 CUDA。

```bash
python -m runpod.launch pilot --confirm-repetitions 6 --dry-run --output /workspace/results/3090-pilot
python -m runpod.launch runpod/configs/pilot.json --confirm-repetitions 6 --dry-run --output /workspace/results/5090-pilot

# 仅规划后续迁移；源结果内容、精度及目标 GPU 合法性会在真实执行 preflight 验证。
python -m runpod.launch pilot --confirm-repetitions 6 --dry-run \
  --source-run /workspace/imported/3090-pilot --source-seed 0 --top-k 3 \
  --output /workspace/results/5090-pilot-transfer
```

输出包括 studies、max_attempts、各方法总预算、每个 study 的候选上限/搜索空间大小、
绝对输出目录、归档及计时文件路径。拒绝无效参数、超过目标预算的 top-k、占用的输出路径、
文件型父路径以及 source/output 的相等或嵌套关系。dry-run 不证明目录最终可写、磁盘足够或 GPU 可用。

通过镜像环境变量启动时，cold 设 `BO_SUITE=pilot`；迁移另设 `BO_SOURCE_DIR` 和
`BO_TOP_K=3`（source seed 默认 0），使用新的 `BO_OUTPUT_DIR`。默认 top-k=5 不用于此协议。
这些环境变量本身不开启复测；执行本 M1 pilot 协议应使用下列显式传入
`--confirm-repetitions 6` 的命令。

以下是**后续真实运行命令，本次未执行**。先单独通过两卡的 smoke，再运行 pilot；
当前 M1 镜像中的 pilot 自身也保留完整 25 项 GPU 测试门禁，不会跳过精度验证。

```bash
# RTX 3090 主机，已安装同版本环境后
bash runpod/run.sh pilot --confirm-repetitions 6 --device 0 --output /workspace/results/3090-pilot

# RTX 5090 主机：独立 cold pilot，可选路线
bash runpod/run.sh pilot --confirm-repetitions 6 --device 0 --output /workspace/results/5090-pilot

# 或：将 3090 的完整结果包复制并解压到另一台主机后，一次运行 cold + warm
bash runpod/run.sh pilot --confirm-repetitions 6 --device 0 \
  --source-run /workspace/imported/3090-pilot --source-seed 0 --top-k 3 \
  --output /workspace/results/5090-pilot-transfer

# 同一环境/设备/配置恢复时，原样保留上述参数并添加 --resume
```

迁移只从预先固定的 source seed=0 选取最多 3 个不同的合法参数组，不按目标结果挑 source seed。
它们计入目标 24/12 次预算，并在 5090 重新验证、重新测量；源 latency 不进入目标 study。
少于 3 个合法成功候选时实际入队数写入 `metadata.transfer.enqueued`；一个都没有则失败。
固定一个源 seed、两个目标 seed 的 pilot 只能探索迁移方向，完整实验需要更多源/目标种子。

`--source-run` 模式会重跑目标三种 cold 方法；不能向已有 cold 输出追加 warm study。
如果已经做了独立 5090 cold pilot，再运行 cold/warm，会额外增加 288 次尝试（总计 720）。
分析时只使用匹配的 cold/warm 运行，避免重复 method/seed；迁移比较应在 5090 内部进行，
不要拿 3090 与 5090 的原始毫秒值直接推断搜索算法优势。

## 证据与读数

| 需要记录的信息 | 现有或新增产物 |
|---|---|
| GPU UUID、型号、compute capability、显存 | `manifest.json.hardware`、各 study `metadata.hardware` |
| 实际软件/驱动、Python、代码版本 | `manifest.json`、`environment.json`（含 nvidia-smi）、`pip-freeze.txt` |
| 精度与执行状态 | `gpu-tests.xml/log`；逐 trial `attrs.measurement.validation` 的误差、rtol/atol；失败日志 |
| 候选尝试、成功、失败、剪枝、重复 | `result.json`、`trials.csv`、`summary.csv`；对照预算，不能只看 best |
| 收敛曲线 | `figures/<case>/<cohort>/convergence.pdf/png`，同时按 attempts 和调优 wall time |
| 每 study 总时间、到目标时间 | `result.json.elapsed_s`、`summary.csv.total_s/seconds_to_target` |
| **整套运行总时间（含归档）** | 输出目录旁的 `<run>.timing.json`；每次运行状态/UTC 时间/elapsed，以及累计 `total_active_wall_s` |
| 源参数及迁移来源 | `metadata.transfer`、manifest 的 source hash、trial `warm_start_rank` |

计时 sidecar 在归档完成后写出，避免修改已封存的 archive/checksums。复制结果时同时保留
`<run>.tar.gz` 和 `<run>.timing.json`。累计时间包括失败与恢复的执行时间，不含两次恢复之间的闲置时间、
安装环境时间或最后一次 timing 写盘；突然 SIGKILL/断电可能缺少该次总耗时，应标记不完整，不能填零。
它不是云计费时长。所有产物保留实际测量值，不预填 GPU 性能数据。

两个 seed 的 median/IQR 仅为描述性读数，paired 表的 bootstrap CI 应为空。
RMSNorm 的 12 点 Grid 最优仅代表当前固定搜索域与测量协议；GEMM 的 best observed 不是全局最优。
目标阈值为该设备 cohort 内 observed best 的 1.05 倍，存在选择偏差；未命中目标的数据保留为删失结果。
先检查失败率、精度、噪声与两种子的方向是否一致，再决定是否扩大预算。

正式研究使用 performance 的更多 seeds、dtype 和 workloads，并事先确定比较指标、预算及排除规则。
五个 seeds 是扩展实验起点，不自动保证统计说服力；需按 pilot 方差、重复测量稳定性和预期效应
决定样本量，确认结论对输入 shape、候选预算、source seed 及 GPU 状态的稳健性。

## CPU 验证

```bash
python -m pytest -q -m 'not gpu and not compile'
python -m ruff check .
python -m ruff format --check .
```

回归覆盖两卡静态合法域、计划规模、无 CUDA 的 dry-run、路径冲突、非法数值、真实 sampler
在 CPU 合成目标上的公平计数，以及成功/失败/恢复/归档的计时。合成目标不进入用户实验目录。
