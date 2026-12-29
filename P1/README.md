# INTACT 本机补充实验

先看目录顶层的 `INTACT-P1.pdf`。离线报告 `INTACT-P1.html` 包含逐种子数据、交换前后对照、冻结重训、整组重采样区间以及可逐步浏览的真实仿真画面。权重、统计记录、画面和方法代码都留在本地。无需在线服务即可查阅。

## 最短复核路径

如只想确认表中的数字，运行 `python p1/check_tables.py`。只用 Python 3.10 或更新版本的标准库即可。它从逐回合 CSV 重新计算成功数、成败转换、交换后原回合恢复与七项因子效应，还会核对两个 RoboTwin 任务的配对场景。传入轻量压缩包路径即可直接核对压缩包。区间和物理状态的完整校验见下方。

在完整实验目录运行。校验文件只需 Python 标准库。重算使用 Python 3.10 或更新版本、NumPy 和支持 WebP 的 Pillow。使用正常的断言模式。所有原始轨迹都包含在包内，重算不需要下载训练集或启动 GPU。

```bash
python p1/integrity.py . --exact
bash p1/audit.sh --tables-only
```

第二行在上一级目录创建独立临时目录，重算并比较表格，保留复核网页。直接运行 `bash p1/audit.sh` 会先检查文件清单。程序核对权重、配对种子、冻结前后模块指纹、BatchNorm 状态、逐次观测历史、预测分支调用、首次成功和物理复验记录。它还从原始成对 Z 重新求解映射，从训练集特征矩重建读出器。计算库不同可能引入极小的浮点差异。无需在原包上直接重跑训练。

### 3073 A 的中断记录

首次训练 3073 A 在最后一次记录 1,100 步后遇到进程段错误，原因未确认。旧目录保留在台式机并排除出正式统计。为保持首批次记录和训练步数口径一致，使用相同设置从头训练，只使用完整一次的权重。两次运行的初始化、数据顺序、首批次与第一步损失相同。训练未启用确定性模式，后续损失不完全相同。复核时可单独运行 `python p1/restart_check.py`，它用 `results/p1/runtime/restart-3073A.json` 对照完整训练记录。该文件只保留前次中断的检查点摘要、输入指纹与中断前的配对测量。

## 单独跑一次闭环

在 Linux x86-64 或 WSL2 上安装 uv。首次安装需要网络。固定上游版本及来源见目录 `results/p1/runtime`。从原始测试画面和权重重组控制器，以下命令不会读取未来动作。只加载自己保管并已核验的权重。

```bash
bash p0/prepare.sh --inference
source p0/env.sh
python p1/revisit.py 3072 BD novel --limit 2
python p1/revisit.py 3072 BD_lin novel --limit 2
python p1/revisit.py 3072 frozen_D elbow --limit 2
```

在同一显卡、运行环境和批次上可按原批量严检，例如 `python p1/revisit.py 3073 DB_lin novel --device cuda --limit 100 --check-exact`。每回合最多 50 步。指定 `--offset` 可从另一个起点开始，`--limit 0` 会跑完剩余起点。CPU、不同显卡或改变批量会使微小动作差异逐步累积。报告中三个种子都以台式机复评为准。3072 为此前训练的一套权重，3073 和 3074 是本轮本机训练。

| 参数 | 含义 |
| --- | --- |
| `B`、`D`、`E` | 原配。三者都开启 Goal、Local、SIGReg。D 比 B 多 Forward，E 比 D 多 SADL |
| `BB`、`DD` | 原配 B/B、D/D 的简写 |
| `BD`、`DB` | 左侧出 ViT、视觉 Projector 及完整 BatchNorm，右侧出其余控制部分 |
| `BD_lin`、`DB_lin` | 对当前图与目标图的 Z 都应用同一个训练集线性映射 |
| `frozen_B`、`frozen_D` | 分别冻结 B、D 的 ViT 和 Projector，丢弃原 Actor 后等预算重训 |
| `frozen_h_B`、`frozen_h_D` | 仅冻结 ViT，重训投影层和控制器的定位对照 |
| `novel`、`cold`、`far` | 留出起点、初始历史清零、目标延至 50 步 |
| `standard`、`short`、`elbow` | 标准 T、短 T、L 形，各 600 个同起点场景，三者均无起始历史 |

## 怎么找数据

- `results/a8/protocol/` 是本轮沿用的不可变 PushT 测试场景、目标图、训练分组、动作归一化和读出输入。3072 原权重在 `results/a8/组名/model/`，同机重跑的原配轨迹在 `results/p1/baseline/3072/`。不要把原来的异机结果与本轮复评分数当成两次独立训练。
- `results/p1/3073/` 和 `3074/` 中，每组有模型、损失配置、训练曲线、部署输出、逐动作轨迹和仿真复验结果。每个模型取一次完整训练结束的权重。八组都只执行第一个 5 步动作块，推理中不存在 Forward 决策，第二次决策开始使用自己的动作历史。
- `results/p1/transfer/种子/` 下的 `BB.json` 和 `DD.json` 保存原配指纹。交叉组合的 `policy.json` 保存供体、Actor、模块、缓冲区和映射的摘要。训练帧配对、分割和系数分别在 `alignment/paired_z.npz`、上一级的 `split.npz` 与 `alignment/maps.npz`。额外的 BB_self 和 DD_self 仅用留出起点检查同源岭映射。它们不计入正式 6 × 6 交换与线性对齐结果。
- `results/p1/frozen/` 是冻结主试验，`frozen_h/` 是只冻结 ViT 的定位对照。每组的 `train/frozen.json` 记录初始化、最终参数和训练窗口指纹。用于训练的中间缓存仅包括训练图像的 CLS，重新运行训练时会重建。闭环推理一律重新对画面编码。
- `results/p1/sanity/precision` 是三个训练种子的额外敏感性检查，训练图像改用 GPU FP32 提取特征，缓存路径和输出与主实验完全分开。只测留出起点，见 `p1/PRECISION.md` 和 `summary/precision_pair.json`，不计作新的独立种子。
- `results/p1/summary/` 保存独立统计结果。优先阅读 `counts.csv`、`paired.csv`、`training.csv` 和 `statistics.json`。CSV 中绝对成功率与配对差分别是 % 与百分点。 `episodes.csv` 中 case 是条件，condition 是模型，index 从 0 起算，first_success 从 1 起算，0 表示没有达标。条件之间会重复初态，每个种子的起点也相同，不能把它们当独立场景。
- `summary/速查/07_固定其他开关.csv` 将七项主效应与交互拆成 12 次单开关比较和 6 次条件交互。`summary/速查/08_同回合恢复.csv` 区分成功率缺口恢复与同一回合重新成功。成败三位编码由原配、交换、对齐组成，1 表示成功。
- `summary/timing.csv` 中 5 至 50 表示截至该步已达标的比例，after5 表示首次达标发生在第 6 至 50 步的回合占全部回合的比例。 `summary/p0_anchor.json` 是独立的先前复现实验，仅用于说明反馈频率和计算冗余。未混入 P1。
- `summary/readout.json`、`mapped_readout.csv`、`response.csv` 分别记录离线表征读出、固定读出器下的特征交换和首块指令对目标及历史改变的反应。读出器均未参与控制。 `repeat_recomposition.csv` 是从原图和权重独立重组并逐值复验的批次。 `ridge_control.csv` 记录同源线性映射的影响。
- `results/p1/robotwin/任务名/clean/训练种子/组别/` 保存直接策略原始权重 `weights.pt`、去预测器的 `actor.pt` 和各条件的输入输出。以 `runs/test` 为正式终点。开发数据 `pilot` 与 `pilotabs` 不并入。 `runs/held`、`runs/approach`、`runs/pinch` 是另 10 条留出示范场景的零前缀、接近和预抓取对照。 `robotwin/guided` 为另行训练的残差模型与平均轨迹。 `summary/robotwin` 存放完整任务、接触、抬升和离线误差表，逐轨迹文件为 `*_raw.csv`。
- `results/p1/robotwin/still/` 是独立的首帧对照。它复用已训练的直接控制器及正式场景，仿真器照常录下当前画面，只将首帧传给模型。详见 `p1/RT_STILL.md`。每五步实时读图仍为所有主结果的推理协议。`summary/速查/06_实时视觉反馈.csv` 按相同种子和场景计算实时减首帧的变化。
- `robot/expert/` 保存从官方动作和重放环境得到的 100 条示范，含 1 条未复现成功的训练候选。训练只取前 40 条中的成功轨迹。另有两条用于逐帧渲染核验的记录。原始第三方资源请通过下文固定来源获取。

## 重新训练和修改

最方便的入口依次为 `p1/paired.py`、`p1/exchange.py`、`p1/align_math.py`、`p1/frozen.py`。B 和 D 的权重只按同一种子配对。线性对齐用训练图像做无截距岭回归。模型推理参数从不更新，当前图与目标图使用同一视觉编码器。修改策略定义前先看 `p1/DESIGN.md`、`p1/TRANSFER.md`。改变模型代码后请在新目录建立独立的版本记录，避免把新结果写回本次证据。

以下命令创建干净目录，复用先前的 3072 权重、场景、分割和锁定的开发决策，重新训练 3073、3074 以及三对冻结控制器。RoboTwin 两个任务的正式策略和辅助控制器也在该目录重新训练。两条重复试验脚本可分别运行。它们是串行复现配方，实际采集使用一条主训练流与受显存约束的辅助流，模型设置和终点一致。

```bash
bash p1/fresh.sh ../p1-repeat
cd ../p1-repeat
bash p1/repeat_push.sh
bash p1/repeat_rt.sh
source p0/env.sh
bash p1/recount.sh all
```

需有支持 BF16 的 NVIDIA 显卡、Linux 依赖、Python 3.10 和 uv。PushT 官方 HDF5 体积约 46.3 GB，可预先放在 `hf/datasets/pusht_expert_train.h5`。另预留依赖、训练缓存、中间检查点和输出空间。CPU 特征缓存的亲和性示例针对测试机，在其他 CPU 拓扑上请按核数调整 `p1/cache.sh` 中的 taskset。配对训练与同一模型重跑是不同实验。重新训练受数值精度及 GPU 非确定性影响，分数不保证逐位复现。

## RoboTwin 独立复验

训练代码用 `p1/rt_joint.py`，单块控制在 `p1/rt_roll.py`，任务适配在 `p1/rt_adapter.py`。详见 `p1/ROBOTWIN.md` 与 `p1/RT_EXTRA.md`。安装脚本会按固定版本从 [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin/tree/11702113eb0ef07d57222e2de88770d020b925c5) 和 [demo_clean 资源](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/tree/3dc3b798668feb99ac61cc9086d84cbcc3d79186) 下载所需文件，核验环境和资源哈希。运行前确认系统提供 Mesa Vulkan 的 Lavapipe、EGL、curl、Git 与构建 Python 扩展的工具。不同驱动和渲染器可能导致像素不一致。

只想复验保存的动作时，可以在完整实验目录的独立副本里运行下列命令。最后一条会重写相应的审计结果，因此建议使用副本。处理器执行 SAPIEN 和模型计算，无需调用 GPU。

```bash
bash p1/setup_rt.sh
source p1/rt_env.sh
python -m rt_audit adjust_bottle clean 3072B,3072D test
```

选定版本的机器人、MPLib TOPP 和物理判定沿用原实现。为在桌面环境运行，使用 SAPIEN 3.0.3、关闭阴影、只在策略需要观察时渲染，禁用点云和专家路径规划。先从原关节指令重放生成配套画面，训练和测试共用这一套渲染。目标图通过起始画面从训练示范中检索。任务间使用相同学习方法，各自从头训练。没有测试真实机械臂或闭源 INTACT-Zero。
