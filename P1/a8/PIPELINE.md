# 复现说明

## 用现有数据复核

在解压的 INTACT-A8 目录中运行。离线验证只需要 Python 3.10 或更新版本和 NumPy。保留 Python 的默认断言检查。

```bash
python a8/verify.py
python a8/views.py
python a8/contrasts.py
python a8/analyze.py --out ../checked-summary
python a8/check_tables.py ../checked-summary
python a8report/build.py . ../checked-report.html
python a8report/brief.py . ../checked-brief.html
```

第一条会核对 SHA-256 清单、八组训练预算与损失、梯度检查、划分、统计量和每一条动作轨迹。它从状态重新计算首次命中，逐块比对真实执行动作与下一次规划看到的历史，验证规划时刻及禁用分支计数，核对独立仿真复验记录，再用训练集的一、二阶矩重新求解冻结特征读出。第二条会解压并校验全部测试画面。第三条用已知效应的测试表检查全部因子符号和差分方向。第四条重新生成表格及区间。第五条只用标准库复算 CSV 里的点估计。最后两条用随包结果和原始回放重建长版与单页摘要。不同 NumPy 或数值库可能造成浮点数末位差异。将 `INTACT-brief.html` 用浏览器按 A4 原尺寸、包含背景、无页眉页脚打印，可得到同款 PDF。有 Playwright 与 Chromium 时也可以用 `node a8report/print.cjs INTACT-brief.html ../checked.pdf`。

## 闭环试跑

若要另外逐张检查回放图像，在已安装 Pillow 的环境运行 `python a8/views.py --decode`。它核对每段回放的首次达标时间、帧数、起点与目标图像，并解码全部 WebP 帧。常规的 `python a8/views.py` 不依赖 Pillow。

在有 uv 的 Linux x86-64 或 WSL2 环境运行。初次安装依赖需要网络。准备好后，包中的样例和八组模型支持离线 CPU 闭环，演示不需要下载训练集。

```bash
bash p0/prepare.sh --inference
source p0/env.sh
python a8/demo.py --list
python a8/demo.py --group E --example 0
python a8/demo.py --group G --example 0
python a8/recheck.py --group E --test novel --limit 100 --device cuda
python a8/recheck.py --group G --test elbow --offset 10 --limit 5 --device cpu
python a8/physics_audit.py E novel --repeat
```

安装最后的自测属于 P0，检查单块与完整规划的首块一致性。八组演示读取 `results/a8/组名/model/`，载入后立即移除 Forward Predictor 及其投影，禁用递推与搜索。单回合和 100 个环境批量评测的计算顺序不同，轨迹可能有细微偏差。用 `--device cuda` 可改用 GPU，`--save trial.npz` 可保存新轨迹。最后一条从初始状态在 CPU 上重新执行 E 组主测试保存的每一条指令，核对每一步状态与首次达标时间。去掉 `novel` 即可重放该模型全部条件。报告中的回放使用原始评测实际发出的指令重新模拟，逐步核对状态，未用单回合重跑替代评测记录。

`a8/recheck.py` 读取随包的 `protocol/views.npz`。它包含评测所需的全部起始画面和目标图，八类来源共 9,372 对。清除历史的两个条件各自复用原图。省略 `--limit` 即跑完整条件，默认批量为 100，可用 `--batch-size` 减小开销。用 `--offset` 指定 `episodes.csv` 里从零开始的行号 `row`。只有在硬件和批次划分完全一致时才建议加 `--check-exact`。CPU 可用时把上面的 `--device cuda` 改为 `--device cpu`。未来专家动作不进入控制程序。

## 全部重新训练

建议使用单张 48 GiB 以上的 NVIDIA GPU，支持 BF16 与 Flash Attention。实测训练显存峰值约 36 GiB，显存和磁盘需留额外空间。固定依赖和训练集约需 75 GB，另给模型、临时评测缓存预留约 12 GB。训练集本身 46,300,921,856 字节。建议在空间充足的独立目录按下面步骤运行。训练会消耗实际算力。

```bash
bash a8/reproduce.sh ../pusht-a8-fresh
cd ../pusht-a8-fresh
bash a8/full.sh
```

可预先放入已校验的 `hf/datasets/pusht_expert_train.h5`。若需走压缩文件下载，在运行前设置 `P0_PACKED_CACHE` 指向至少有 13.2 GB 可用空间的独立缓存目录。训练和数据读取用相同的官方 HDF5。原实验把临时图像缓存在内存文件系统里，重跑脚本默认放进新实验的 `.cache/a8-experiment/`，也可提前用 `A8_CACHE` 指定目录。

`a8/full.sh` 分阶段执行，便于在一台机器上复现。原实验为节约租用时间，在后续模型训练过程中并行评估已完成的模型。每组只有最后一次权重用于打分。已有数据和代码时可单独执行 `bash a8/run.sh E` 和 `bash a8/score.sh E`。每千步保存一次训练状态，重新运行训练器会读取同组存档。若在首个存档前中断，先把未完成的那次训练目录移动到独立备份目录，再从头运行该组。优化器和 GPU 算子的非确定性会导致重新训练的模型和分数变化。原始软件、算子和评测验证按本次硬件实测固定，换平台时要注意数值差异。

## 对照设计和文件

- `a8/PLAN.md` 说明分组、终点与补充诊断。`a8/design.py` 固定三因素组合，`a8/fit.py` 在受校验的上游训练代码中切换相应损失及日志，原始源码保持不变。
- `a8/memory_mode.py` 使用上游保留中间激活的选项，在反向传播时避免重算。八组配置完全相同。小规模吞吐测试单独存于 `results/a8/protocol/speed.json`。
- `a8/cases.py` 固定轨迹与目标。`a8/overlap.py` 用真实训练窗口检查两端位姿相近的监督对。`a8/shapes.py` 生成新形状案例，`--verify` 只用预存动作在物理引擎中重新验证全部目标。
- `a8/policy.py` 与 `a8/roll.py` 控制仿真。策略没有接触用于计分的真实状态，没有读取当前或未来专家指令。新形状的可达性验证动作只在生成与重验时使用。
- `a8/probe_input.py`、`a8/response_data.py` 和 `a8/probe.py` 分别准备离线读出数据、固定动作干预标签和冻结表征。`a8/intent_probe.py` 另做两张图预测专家动作的离线读出。`moments.npz`、`intent.npz` 含训练特征的均值、协方差和留出样本的特征，可不加载神经网络重算线性读出。
- `results/a8/组名/traces/` 存放每个条件的原始动作、状态和规划记录。数组下标从 0 开始。动作后第一次达标的步数从 1 起算，0 表示 50 步内未达标。成功后的状态与动作用 NaN 填充，未规划的历史也用 NaN。
- `summary/cells.csv` 汇总成功数。`effects.csv` 给出以百分点计的配对效应。`episodes.csv` 提供逐回合索引与首次达标步数。`frozen.csv` 和 `frozen_effects.csv` 记录读出分数及其对照。`training.csv` 保留每次训练的预算、时长、权重与索引摘要。
- `summary/clusters.csv` 按初始姿态组或生成场景列出成功次数和七个效应。`progress.csv` 统计原轨迹每五步累计达标次数和对应效应。两份表的 A 至 H 成功数均为计数，F、L、S、FL、FS、LS、FLS 均为百分点。累计达标数只能定位成功出现的时刻，不能代替改变反馈间隔的干预。
- `summary/components.csv` 按推杆、物块和联合条件拆解成功率，查看单个必要条件曾达标的比例。对应的因素效应和区间见 `summary/component_effects.csv`。其余字段见 `a8/PLAN.md` 的探索性说明。
- `model/pusht/` 是用于校准评测器的 P0 自训模型。八组权重都在各自的 `results/a8/组名/model/`。P0 训练与消融分别统计。上游代码和许可保留在各自产生的目录中。
