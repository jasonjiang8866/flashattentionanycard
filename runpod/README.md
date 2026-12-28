# RunPod 实验入口

提供现成 Pod 的 bootstrap 和可构建的 Docker 环境。默认只运行 smoke。
受预算约束的 M1 手动 Actions 创建/清理与验收入口见 [M1_ACCEPTANCE.md](M1_ACCEPTANCE.md)，
历史 M0 记录见 [GPU_SMOKE.md](GPU_SMOKE.md)，测量协议见 [MEASUREMENT.md](MEASUREMENT.md)。

**最新进度（2026-12-05 SGT）：RTX 4090 → RTX 5090 跨卡执行与独立验收已通过。**
目标卡 25 项 GPU 测试、16 项 study、288 次尝试、96 对独立复测全部完成；原始归档与独立
验收凭证已本地重算，Pod 已两条流程分别确认不存在。增量保守估算 $0.580383，含旧预留累计
**$1.380383 / 50.45 分钟**，均在 $10 / 500 分钟上限内；费用为估算，非供应商账单。

此次未显示 warm-start 收益：GEMM seed 1 的 warm 延迟高 9.41%，其他三组差异小于 0.04%。
[完整跨卡结果、证据和复现](TRANSFER_ACCEPTANCE.md)保留所有方法与 seed；下一步为 CPU 端诊断。
单次跨卡授权现已关闭，任何未来授权至少携带 $1.39 / 3027 秒累计预留。旧 smoke 和已验收
4090 pilot 同样保持关闭；源端记录见 [PILOT_ACCEPTANCE.md](PILOT_ACCEPTANCE.md)，
执行协议见 [CROSS_GPU.md](CROSS_GPU.md)。

## 租卡前的账户预算检查

Smoke、pilot、跨卡实验和 MiniMind 共用这一检查。控制器以 `billing:read` 权限
读取[余额](https://docs.runpod.io/api-reference-v2/billing/get-the-account-balance)和
[每日账单](https://docs.runpod.io/api-reference-v2/billing/get-aggregated-billing-history)，
以 `account:read` 权限读取[账户每小时支出](https://docs.runpod.io/api-reference-v2/account/get-account-limits)。
`spendRate.current` 包含存储费用，数值 0 有效。仅有 `limit`、缺字段、读取失败或账单不一致时拒绝租卡。

余额必须覆盖预留额。月预算仍为 US$500，计算时加总 UTC 当月逐日费用的绝对值、
按任务和清理时长估算的全账户支出（smoke 按 1 小时）和实验预留额。账单可能延迟，
所有项目上限仍然生效。

合并后可在 `main` 手动运行[账户检查](../.github/workflows/runpod-budget-check.yml)，
全程不租卡。GraphQL 仍可用时勾选 `compare_legacy`，流程会用同一密钥比对余额、
每小时支出和保守月累计额。任一项不相等，对照就会失败。付费运行前应先核实原因。

月累计不一致时，手动检查复用同一份已校验的 REST 账单，只输出布尔值。
`rest_covers_legacy` 表示 REST 预算计入额是否至少覆盖旧接口合计。另行核对逐日
绝对值之和、服务端汇总以及当天和已结束日期的差异。逐日差额取绝对值后相加，避免抵消。
`within_roundoff` 仅标记差额是否在 0.000000001 美元内，不改变通过条件。
GraphQL 的 `updatedAt` 只用来推断 UTC 日期。时间戳缺失、无效或超出当月范围时，
保留所有费用，只跳过按日核对。分次读取可能跨越账单更新，单次吻合无法证明所有资源的计费口径都一致。

如能读取 REST 分项，额外将每天的 Pod 计算费、计算费加磁盘费分别与旧接口比较，
并检查差异是否仅在月初第一天、REST 是否逐日覆盖。所有输出仍只有布尔值。
手动对账遇到月累计差异时，还会执行以下只读复核。

- 核对 REST 逐日、分项和服务端汇总。逐时账单按 UTC 日及费用类别重算，
  [Pod 明细](https://docs.runpod.io/api-reference-v2/billing/get-pod-billing-history)
  按日重算 GPU、CPU 和磁盘费用。分别查看 `rest_hourly_matches_daily` 和
  `rest_pod_details_match_daily`。缺字段、重复、分页或范围不符时，不能当作已核实。
- 超过七天时，在一次额外的 GraphQL 查询中按七天分段。用更新时间和带符号金额
  逐条比较，保留重复次数。`legacy_windows_recover_rows` 表示分段结果包含原查询的
  全部行且有新增行。`legacy_windows_match_rest_daily` 表示分段合计与 REST 逐日吻合。
  更新时间落在分段之外时不作推断。结果不能单独证明旧接口存在条数限制。

FA1 的预算和三项对照共用同一份 REST 快照，不重复取数，也不执行这些扩展查询。
即使额外复核吻合，原始月累计不一致仍会阻止付费运行。

## FA1 单卡验证

先在本地执行 `python -S -m runpod.paid_smoke plan --suite attention` 查看配置和预算。
[FA1 工作流](../.github/workflows/runpod-gpu-attention.yml)默认只读预检。镜像发布、预检和付费运行
必须指向同一份已审核的 main 提交。预检通过不代表获得本次付费授权。
完整步骤和验收要求见[实验说明](../examples/FLASH_ATTN.md#single-4090-validation)。

## 1. 最快入口：在现有 RunPod GPU Pod 中执行

选择 Linux x86_64、NVIDIA Ampere 或更新 GPU，使用能够打开终端的 RunPod PyTorch 模板。
驱动必须支持所选 GPU 与 CUDA 12.8 wheel。建议容器磁盘 30 GB、可写 `/workspace` 至少 20 GB；
bootstrap 的独立 Python 环境也默认保存在 `/workspace`。

```bash
cd /workspace
git clone --branch main \
  https://github.com/jasonjiang8866/flashattentionanycard.git
cd flashattentionanycard
bash runpod/bootstrap.sh smoke \
  --output /workspace/bo-kernel-tuner/results/smoke-01
```

这条命令会：

1. 创建受脚本管理的独立 venv，安装 PyTorch **2.9.0+cu128**、Triton **3.5.0** 及固定版本的实验依赖。
2. 检查 CUDA、设备属性与环境版本；当前源码在所选 GPU 上运行全部 25 项真实 GPU 测试（M0 镜像为 19 项），任何 skip/failure/error 都阻止继续。
3. 对三个算子的 FP16/BF16 运行 Grid、Random、TPE 调优。
4. 校验结果完整性，生成统计图、CSV、校验和及 `.tar.gz` 结果包。

bootstrap 不修改模板的系统 Python，不会覆盖已有的非本项目 venv。
依赖安装完成后的重复运行使用 `run.sh`，无需再安装：

```bash
bash runpod/run.sh smoke --device 0 \
  --output /workspace/bo-kernel-tuner/results/smoke-02

# 只查看实验计划：无 CUDA 访问、无实验目录写入。
bash runpod/run.sh performance --dry-run

# 明确选择完整实验：
bash runpod/run.sh performance --device 0 \
  --output /workspace/bo-kernel-tuner/results/ampere-full
```

| 配置 | 算子与 dtype | seeds | studies | 最大候选评估次数 |
|---|---|---:|---:|---:|
| `smoke` | 3 算子 × FP16/BF16 | 1 | 18 | 36 |
| `pilot` | GEMM + RMSNorm，FP16 | 2 | 12 | 216 |
| `pilot` 加迁移 | 上述配置 + warm TPE | 2 | 16 | 288 |
| `performance` | 3 算子 × FP16/BF16 | 5 | 90 | 3,360 |
| `performance` 加迁移 | 上述配置 + warm TPE | 5 | 120 | 4,480 |

预算受控的 RTX 3090/5090 探索方案、dry-run、独立主机运行与迁移步骤见 [PILOT.md](PILOT.md)。
当前镜像包含 M1 基线、独立复测及原有 pilot，固定引用见下文。默认入口仍为 smoke，
普通入口只有显式传入 `--confirm-repetitions 6` 才执行复测；付费验收入口固定开启。

smoke 验证执行链路，不能证明 TPE 的收敛优势。performance 包含每个 GEMM/MoE study 50 attempts、RMSNorm 12 attempts；
每次都独立启动进程并冷编译，完整实验可能耗时数小时，具体以 GPU、编译和测量时间为准。
自定义预算、shape、seed 或测量次数时，复制 `configs/performance.json` 为自己的 JSON，作为第一个参数传入。

长时间运行可使用模板已有的 tmux，或：

```bash
nohup bash runpod/run.sh performance \
  --output /workspace/bo-kernel-tuner/results/ampere-full \
  > /workspace/bo-kernel-tuner/ampere-full-console.log 2>&1 &
```

## 2. 跨 GPU 迁移

源 Pod 运行 `performance` 后，保留整个结果目录或解压结果包，复制到目标 Pod 的 `/workspace`。
使用同一代码版本、同一配置和同一环境；两个 GPU 不需要在同一主机。

```bash
# 在 Blackwell Pod 上，先用 bootstrap 安装相同环境并通过 smoke。
# 此处源目录必须含 cases/<case-id>/tpe-seed-0/{result.json,receipt.json,...}。
bash runpod/run.sh performance --device 0 \
  --source-run /workspace/bo-kernel-tuner/results/ampere-full \
  --source-seed 0 --top-k 5 \
  --output /workspace/bo-kernel-tuner/results/blackwell-transfer
```

每个 case 都必须有匹配、完整、通过校验和检查的源 TPE study。缺失来源或测量协议不匹配时直接失败，不静默退回冷启动。
目标端同时运行三种冷启动方法及 warm TPE；候选只迁移参数，全部在目标 GPU 重测。
测试 smoke 的迁移链路时须用 `--top-k 1`，因为 smoke 的单 study 预算只有 2。

## 3. 恢复与结果完整性

```bash
bash runpod/run.sh performance \
  --output /workspace/bo-kernel-tuner/results/ampere-full --resume
```

`--resume` 会核对配置、代码指纹、Python/依赖版本、硬件身份与来源文件哈希。
完整 study 必须同时具备正确的 metadata、有效测量样本、精度验证记录、best trial、CSV、SQLite 及 receipt 校验和才会跳过。
完成标记不能替代文件检查。

恢复粒度为 **study**：中断/失败 study 的旧数据移动到 `incomplete/`，该 study 从头重新运行。
当前不恢复 Optuna sampler 的随机数状态，所以不会把新采样接在旧 trial 后伪装成连续实验。
正式论文分析应保留重跑记录，并避免通过反复重试筛掉失败 run。
若已有完成结果被修改或缺少文件，恢复会报错；请检查原因或使用新目录。

SIGTERM/Ctrl-C 会尽可能保存状态与压缩包；突然断电或 SIGKILL 可能只留下逐 trial 的检查点。
没有 manifest 的失败目录须使用新输出目录重试。

| 产物 | 用途 |
|---|---|
| `status.json` | phase、总体状态、GPU 测试与完整实验验证状态 |
| `manifest.json` / `environment.json` / `pip-freeze.txt` | 配置、代码、设备和实际依赖环境 |
| `gpu-tests.xml` / `gpu-tests.log` | 真实 GPU 测试的机器可读结果及日志 |
| `cases/<case>/<method>-seed-N/` | Optuna SQLite、JSON、CSV、worker 日志与 receipt |
| `figures/<case>/` | 收敛曲线、耗时图、参数热力图、统计表 |
| `checksums.json` | 输出文件 SHA-256 索引 |
| 同级 `<run-name>.tar.gz` | 完整结果包；失败时也尽可能生成 |
| 同级 `<run-name>.timing.json` | 整套运行耗时（含归档）；累计失败/恢复会话，复制结果时一起保留 |

只有 GPU 测试无跳过、每个计划 study 通过完整性检查、图表和统计表齐全时，
`status=complete` 且 `gpu_validation_passed=true`。恢复过程中该标记保持 false。

`/workspace` 是否在终止 Pod 后保留取决于挂载的存储类型：需要跨 Pod 保留时使用 Network Volume，或先下载结果包。
普通 Pod volume 可随 Pod 终止被删除。脚本不自动停租；完成后请在 RunPod 控制台停止/终止 Pod，并先确认结果已保留。

## 4. Docker 环境

`runpod/Dockerfile` 使用 Python 3.12 和同一套固定直接依赖。CUDA 用户态库和 ptxas 来自 PyTorch/Triton wheels；
GPU 驱动由宿主机提供。镜像不安装宿主驱动，不包含模型下载，不需要 Hugging Face token。

在支持 Docker 的机器上构建并推送到自己的 registry：

```bash
docker build --platform linux/amd64 -f runpod/Dockerfile \
  --build-arg SOURCE_REVISION="$(git rev-parse HEAD)" \
  -t YOUR_REGISTRY/bo-kernel-tuner:YOUR_TAG .
docker push YOUR_REGISTRY/bo-kernel-tuner:YOUR_TAG
```

RunPod 自定义模板：

- Container Image：上面已推送的镜像，正式实验优先使用 registry 返回的 digest。
- Volume Mount Path：`/workspace`。
- Start Command：留空使用镜像 CMD，或设为 `bash /opt/bo-kernel-tuner/runpod/entrypoint.sh`。
- 默认环境：`BO_SUITE=smoke`、`BO_DEVICE=0`；输出为 `/workspace/bo-kernel-tuner/results/current`。
- 此镜像为批处理环境，未配置 SSH/Jupyter 服务或公开端口。需要交互式开发时优先使用第 1 节的现成 RunPod 模板。

Pod 启动后自动跑一次实验，随后保持容器运行以便取回文件。发现已有 `status.json` 或 manifest 时不会自动再跑；
使用新 `BO_OUTPUT_DIR` 启动新实验，或通过终端显式执行 `run.sh ... --resume`。
保持容器运行不代表停止 GPU 计费。

| 环境变量 | 默认值/用途 |
|---|---|
| `BO_SUITE` | `smoke`；也可为 `pilot`、`performance` 或 JSON 路径 |
| `BO_DEVICE` | `0`，当前可见设备中的逻辑编号 |
| `BO_WORKSPACE` | `/workspace/bo-kernel-tuner` |
| `BO_OUTPUT_DIR` | 手动运行自动生成唯一目录；镜像启动固定为 `results/current` |
| `BO_SOURCE_DIR` / `BO_TOP_K` | 可选迁移来源完整目录 / 默认 5 |
| `BO_VENV_DIR` | bootstrap 的自定义 venv 位置 |
| `BO_PYTHON` | 运行脚本使用的 Python；Docker 中为 `/opt/venv/bin/python` |

### 通过 GitHub Actions 显式发布 GHCR

必须先将本工作流及 Docker 环境经 PR 检查、审核和正常合并进入默认分支 `main`，
GitHub 才提供 `workflow_dispatch` 入口。不要为解决入口问题启用 PR 自动发布。
普通 PR 和 `publish=false` 仅有 `contents: read`；仅显式发布 job 具有 `packages: write`。
GitHub 要求操作者有仓库写权限；本流程不绕过分支保护、review 或 GHCR package 权限。
发布只接受默认分支及操作者确认的完整 SHA；若分支在确认后发生变化，校验失败，应重新审核新 SHA。

在已登录、具有仓库写权限的 GitHub CLI 中执行（只发布镜像，不创建或启动 Pod）：

```bash
REPO=jasonjiang8866/flashattentionanycard
SHA="$(gh api "repos/$REPO/commits/main" --jq .sha)"
printf 'Review this revision before publication: %s\n' "$SHA"
gh workflow run runpod.yml --repo "$REPO" --ref main \
  -f publish=true -f expected_sha="$SHA"
gh run list --repo "$REPO" --workflow runpod.yml --event workflow_dispatch --limit 5
```

也可在 Actions → **RunPod image and offline validation** → Run workflow 中选择 `main`，
勾选 `publish`，在 `expected_sha` 填入审核过的完整 SHA。默认 `publish=false`。
PR 验证和手动发布都会执行 `pip check`、smoke dry-run、离线测试和
[FA1 镜像验收](../examples/FLASH_ATTN.md#image-validation-before-gpu-use)。
FA1 在断网容器中核对版本、执行 29 项 CPU 解释器测试，并逐条检查 sm89 的 216 条配置记录。
验证产物 `fa1-offline-<SHA>` 中的 `fa1-offline.json` 包含编译结果和共享内存用量。
只有手动请求发布并通过验证后才登录 GHCR、推送镜像、核对 digest 和镜像 revision label。
运行 Summary 与 `runpod-publication-<SHA>` artifact 保存实际标签、digest 和验证证据。

### 当前 M1 实验镜像

[发布与核验记录](https://github.com/jasonjiang8866/flashattentionanycard/actions/runs/43898896512)
在推送前完成 `pip check`、smoke dry-run 和 **156 项完整离线测试（25 项 GPU 测试未选中，无跳过）**，
随后核对远端 digest、按 digest 拉取并检查 OCI revision label。
后续 [真实 CUDA 验收](https://github.com/jasonjiang8866/flashattentionanycard/actions/runs/43917307722)
已通过，范围为上述单卡 smoke；完整证据见 [M1_ACCEPTANCE.md](M1_ACCEPTANCE.md)。

- 源码 SHA / `org.opencontainers.image.revision`：`f979f1af25b5e9e4a3254ec2e195cf681c61e84d`。
- SHA 标签：`ghcr.io/jasonjiang8866/flashattentionanycard-runpod:sha-f979f1af25b5e9e4a3254ec2e195cf681c61e84d`。
- 不可变 digest：`sha256:972e5e3fbfbc80fde96cbfadfd117e5501fa81d6ce4899295dc8122af632f37d`。
- 发布证据：该次 Actions 的 `runpod-publication-f979f1af25b5e9e4a3254ec2e195cf681c61e84d` artifact。

RunPod **Container Image** 固定为：

```text
ghcr.io/jasonjiang8866/flashattentionanycard-runpod@sha256:972e5e3fbfbc80fde96cbfadfd117e5501fa81d6ce4899295dc8122af632f37d
```

M0 的旧镜像、19 项 GPU 测试及清理记录保留在 [GPU_SMOKE.md](GPU_SMOKE.md)。
本版包含 PyTorch 基线、独立复测及 pilot；已通过 MIG 小型 smoke 和 RTX 4090 大 shape pilot。
[验收与诊断](PILOT_ACCEPTANCE.md)使用同一固定镜像；依赖版本不变。
镜像内配置位于 `/opt/bo-kernel-tuner/runpod/configs/pilot.json`。

仅验证计划时，显式覆盖默认 CMD，不传 `--gpus`，不挂载真实结果目录：

```bash
IMAGE='ghcr.io/jasonjiang8866/flashattentionanycard-runpod@sha256:972e5e3fbfbc80fde96cbfadfd117e5501fa81d6ce4899295dc8122af632f37d'
docker run --rm --network none --entrypoint /bin/bash "$IMAGE" \
  runpod/run.sh pilot --dry-run --output /tmp/3090-pilot
docker run --rm --network none --entrypoint /bin/bash "$IMAGE" \
  runpod/run.sh runpod/configs/pilot.json --dry-run \
  --source-run /tmp/imported/3090-pilot --source-seed 0 --top-k 3 \
  --output /tmp/5090-pilot-transfer
```

预期 cold 输出 `studies=12`、`max_attempts=216`；cold + warm 输出 `16`、`288`。
两者每种方法的总预算均为 72。dry-run 不要求源结果已存在，不验证真实迁移数据或 GPU。
后续经操作者启动真实 pilot 时设置 `BO_SUITE=pilot`；迁移同时设置
`BO_SOURCE_DIR` 与 **`BO_TOP_K=3`**（默认 5 不属于本 pilot 协议），source seed 默认 0。
保留 `/workspace` 挂载和唯一 `BO_OUTPUT_DIR`，具体步骤见 [PILOT.md](PILOT.md)。
默认 CMD 会启动实验，因此不要用省略 `--entrypoint` 的 `docker run` 替代上述 dry-run。

### 历史 pilot 镜像（2026-10-30）

[原发布记录](https://github.com/jasonjiang8866/flashattentionanycard/actions/runs/41028932034)
对应源码 `14118cbec5aba88654232b1a2f232be4ca35d1db`、digest `sha256:079df18c23caee6769ee0b70570c5c12863d7e5d0f847e7fb7cec1fb4d1136c3`，离线测试 106 项通过。
该镜像包含 pilot，但不含 PR #9 的设备选择修复；保留它复现旧失败记录，新的实验使用上方镜像。

### 历史镜像（2026-10-28；不含 pilot）

保留该镜像用于旧版复现；**新实验请使用上面的当前 M1 digest**。
不要将旧镜像的 `BO_SUITE` 改成 pilot。

[手动发布与核验记录](https://github.com/jasonjiang8866/flashattentionanycard/actions/runs/40636599094)
已成功完成镜像构建、`pip check`、smoke dry-run、**75 项离线测试（19 项 GPU 测试未选中）**、
GHCR 推送、远端 SHA 标签到 digest 的匹配检查，以及按 digest 拉取后的 revision label 检查。
这不是 CUDA 推理或算子性能验证，尚无真实 GPU 实验结果。

- 源码 SHA：`93e5e2a410ad10b50cecb4d40d5a3ed91318fe96`。
- SHA 标签：`ghcr.io/jasonjiang8866/flashattentionanycard-runpod:sha-93e5e2a410ad10b50cecb4d40d5a3ed91318fe96`。
- 不可变 digest：`sha256:7898bfaf4b1a736ad6216d4f4306bd401598eb7c9e118a72359414b0d03e981d`。
- 发布证据：该次运行保存的 `runpod-publication-93e5e2a410ad10b50cecb4d40d5a3ed91318fe96` artifact。

旧版不可变引用（仅用于旧版复现）：

```text
ghcr.io/jasonjiang8866/flashattentionanycard-runpod@sha256:7898bfaf4b1a736ad6216d4f4306bd401598eb7c9e118a72359414b0d03e981d
```

如需复现旧版本，可在有 Docker 的机器上拉取（不启动容器或 GPU）：

```bash
docker pull ghcr.io/jasonjiang8866/flashattentionanycard-runpod@sha256:7898bfaf4b1a736ad6216d4f4306bd401598eb7c9e118a72359414b0d03e981d
```

模板其余配置沿用本节的 `/workspace` 挂载、默认 CMD 和 `BO_SUITE=smoke`。
2026-10-28 核对 [GHCR package](https://github.com/jasonjiang8866/flashattentionanycard/pkgs/container/flashattentionanycard-runpod) 为 **Public**，可匿名拉取；
若未来改为私有，则需配置具有此 package 读取权限的 registry 凭据。
无 GHCR 访问权限或后续发布失败时，继续使用第 1 节的 bootstrap 路径；它不依赖预发布镜像。
bootstrap 已通过离线脚本/编排测试，真实 CUDA smoke 仍需在目标 GPU 上执行。

发布成功后，从该次 Summary 复制 `Immutable reference` 到 RunPod 的 **Container Image**。
SHA 标签为 `ghcr.io/jasonjiang8866/flashattentionanycard-runpod:sha-<完整 SHA>`；
标签本身可被重推覆盖，正式实验应固定 `ghcr.io/jasonjiang8866/flashattentionanycard-runpod@sha256:<digest>`。
GHCR package 若为私有，需配置具有读取权限的 registry 凭据；不要假定仓库公开就代表镜像公开。
CI 的 Docker 构建/离线编译通过仍不等于真实 GPU 实验已通过。

## 官方参考

- [RunPod storage types](https://docs.runpod.io/pods/storage/types)
- [RunPod custom templates](https://docs.runpod.io/pods/templates/create-custom-template)
- [PyTorch previous-version CUDA wheels](https://pytorch.org/get-started/previous-versions/)

## Budget-controlled Actions GPU smoke

See [M1_ACCEPTANCE.md](M1_ACCEPTANCE.md) for the accepted M1 run and reconciled
ledger, and [GPU_SMOKE.md](GPU_SMOKE.md) for historical M0 evidence. The manual
workflow uses the existing `RUNPOD_API_KEY` secret, pinned image and independent
cleanup. Its authorization window has expired; this documentation update does
not reopen paid execution.
