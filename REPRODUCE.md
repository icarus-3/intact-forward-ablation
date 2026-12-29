# 复现指南 / Reproduction guide

在仓库根目录操作。主表复核只需要 Python 3.10+。运行时请保留 Python 断言。训练和仿真使用单独的干净克隆，避免误用已完成的检查点。
Start at the repository root with Python 3.10 or later and assertions enabled. Use a fresh clone for new training runs. The trainers reuse completed runs when found.

## 1. 快速核对 / Check the numbers

```bash
python3 check.py
```

不需要下载大文件。核对 PushT 逐回合记录、三维任务成功数、配对胜负、定时夹爪和重试分母。程序以 PASS 结束。
No large download. Recounts PushT, RoboTwin success and sustained grasp, paired wins/losses, gripper controls and matched retries. Look for PASS.

| 命令 / Command | 下载量约 / Download | 内容 / Contents |
|---|---:|---|
| `python3 fetch.py reports` | 101 MB | 4 个离线交互报告 / 4 HTML reports |
| `python3 fetch.py demo` | 0.82 GB | PushT 种子 3072 与测试图像 / seed 3072 and inputs |
| `python3 fetch.py push` | 2.89 GB | PushT 全部种子、交换与重训 / all PushT seeds, swaps, refits |
| `python3 fetch.py p1` | 6.36 GB | 完整 P1 / all P1 evidence including early 3D tests |
| `python3 fetch.py p2` | 5.39 GB | 三维权重、训练输入与轨迹 / 3D models, inputs, traces |
| `python3 fetch.py source` | 577 MB | 自采 1,000 条原始示范 / raw IK demonstrations |
| `python3 fetch.py train` | 482 MB | 仅准备官方 40 条实验 / inputs for new 40-demo runs |
| `python3 fetch.py scale` | 1.25 GB | 仅准备 40 和 1,000 条端点重训 / inputs for new scaling runs |

下载用 curl，文件保存在 `downloads/` 并按 [SHA-256](downloads.sha256) 校验。完整 P1 和 P2 加原始示范请预留约 30 GB，不含重新训练环境与上游数据。断线可重跑同一命令。
Downloads use curl and verify [SHA-256](downloads.sha256) before extraction. Rerun to resume. Reserve about 30 GB for both audits including archives, excluding retraining environments and upstream datasets. For manual downloads, put the original release files in a folder and add `--cache /path/to/files --offline`. No need to unpack files yourself.

## 2. 深度复核 / Offline audits

使用 Linux 或 macOS，建议 Python 3.12 和 Bash。每一节的命令从仓库根目录开始。
Use Linux or macOS with Bash and preferably Python 3.12. Start each block at the repository root. Neither audit runs a neural network or requires a GPU.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.2.6 pillow==11.3.0
```

**P1** 复算冻结重训、交叉交换、统计区间与早期 RoboTwin 结果。
**P1** verifies files and recomputes frozen-actor fits' scores, swaps, intervals and early RoboTwin results in a separate temporary directory.

```bash
python fetch.py p1
(cd P1 && python p1/integrity.py . --exact && bash p1/audit.sh --tables-only)
```

**P2** 从策略记录复核三维结果。可省略 `source` 以及第二行的两个选项，跳过原始示范比对。
**P2** checks 5,103 archived files and recomputes the 3D results into `P2/verification/tables/`. Omit `source` and both options on the second line to skip the raw-demo comparison.

```bash
python fetch.py p2 source
python P2/recount.py --with-source --archive downloads/P2-teacher-source.tar.gz
```

## 3. PushT 闭环与训练 / Replay and train

Linux x86-64 或 WSL2，需 uv、Git、curl。CPU 闭环示例只运行两回合。
Linux x86-64 or WSL2 with uv, Git and curl. This CPU demo runs two episodes per policy. Exact GPU trajectories can differ.

```bash
python3 fetch.py demo
(
  cd P1
  bash p0/prepare.sh --inference
  source p0/env.sh
  python p1/revisit.py 3072 B novel --limit 2
  python p1/revisit.py 3072 D novel --limit 2
)
```

完整重训流程沿用 3072 权重，重新训练 3073、3074 和三个种子的冻结组。需支持 BF16 的 NVIDIA GPU，另下载约 46.3 GB 的 PushT 原始数据。
The paired training recipe reuses the 3072 archive and trains 3073/3074 plus the frozen controls. Requires a BF16-capable NVIDIA GPU and a 46.3 GB PushT download. See [P1 design](P1/p1/DESIGN.md) and [run notes](P1/README.md).

```bash
python3 fetch.py p1
(cd P1 && bash p1/fresh.sh ../P1-new)
(cd P1-new && bash p1/repeat_push.sh)
```

## 4. RoboTwin 重训 / New 3D runs

请另用干净克隆。以下适用于 Linux x86-64、Bash、uv、Git、curl、单张兼容 CUDA 12.8 的 BF16 GPU。公开包按原实验锁定的版本重新安装依赖。
Use a **separate clean clone** with Linux x86-64, Bash, uv, Git, curl and a BF16 GPU compatible with CUDA 12.8. The public release fetches third-party packages separately. The reference used PyTorch 2.9.1, Python 3.12 for training and 3.10 for CPU simulation. New machines may differ in driver, rendering or numerical behavior.

```bash
python3 fetch.py train
bash P2/setup.sh train
(
  cd P2
  source p2/env.sh train
  python -m budget fit 3072
  python -m match long 3072
)
```

前者训练 B、D 和从头训练的 ACT，后者训练预训练 ACT 和 Diffusion Policy。只比较 B/D 可跳过最后一行并使用 `python -m budget fit 3072 --only equal64_B` 及对应的 `equal64_D`。
These commands train B, D, ACT from scratch, pretrained ACT and Diffusion Policy for 6,400 updates each. To train one method, use `python -m budget fit 3072 --only equal64_D` or its B counterpart.

仿真另需 Mesa Lavapipe、EGL 和系统编译工具。示例运行 D 的 50 个起点，并在额外 0.5 秒内复查抓稳情况。
For simulation install Mesa Lavapipe, EGL and build tools. This example evaluates D on the 50 test starts and separately checks sustained grasp over another 0.5 s. Replace `equal64_D` with `equal64_B`, `equal64_ACT`, `act_img_rel64` or `dp_rel64` for the other methods.

```bash
bash P2/setup.sh sim
(
  cd P2
  bash p2/play.sh equal64_D 3072 test 2
  source p2/env.sh train
  python -m retained equal64_D 3072 --workers 2
)
```

数据规模对照请用另一份克隆，复用通过基线检查的 ACT 记录。
For the separate 40 vs. 1,000 IK demonstration comparison use another clean clone. This path reuses the recorded ACT baseline to verify the scaling criterion.

```bash
python3 fetch.py scale
bash P2/setup.sh train
(
  cd P2
  source p2/env.sh train
  python -m scale fit 3072 --n 1000 40
)
```

训练、仿真和下载均可分开执行。P2 目录里原始本地实验的 START 和 RESULTS 文档仅用于追溯，公开版以本页命令为准。
The original workstation notes under P2 refer to private environment bundles. Use this page for the public release. The retained checkpoints and traces support independent reanalysis. No exact retraining match is promised.
