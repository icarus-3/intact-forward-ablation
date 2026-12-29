> **公开版请先看 [复现指南](../REPRODUCE.md)。** 本文保留本地实验记录。公开版按阶段拆包，第三方运行环境和上游仿真资源由安装脚本获取。旧版大包名称和启动方式仅供追溯。
>
> **For the public release use [REPRODUCE.md](../REPRODUCE.md).** The local archive names and runtime instructions below describe the original workstation bundle.

# 抓滚筒本机验证与云端运行说明

这是 RoboTwin 2.0 的双臂抓滚筒实验，基于公开的 SADL、ACT、Diffusion Policy 和自建示范采集器。它检验一个仿真任务的控制与扰动恢复能力。没有使用 INTACT-Zero 的私有代码、权重或训练数据。

## 开始前

- 请在 Linux x86-64 上解压。主包保留 Linux 环境的软链接和可执行权限。原始训练图片和接触日志留在试验资料包内。
- 训练使用供应商镜像中的 Python 3.12 与 PyTorch 2.9.1 cu128。其余 Python 依赖在包内。每个任务使用一张卡，四张卡独立运行四个实验，不改变每次更新的批量 16。
- 仿真另带 Python 3.10、CPU PyTorch 2.9.1、SAPIEN 3.0.3、MPLib 0.2.1 和 Mesa 软件渲染库。启动器只给仿真进程加载这些库。训练和仿真不需要登录模型网站。
- 本机的单卡核验不能替代目标主机的驱动、硬件和渲染一致性检查。应保留足够的工作盘空间，使用干净目录，勿将新结果直接覆盖旧实验。
- 脚本不租机、不联网提交任务、不上传文件、不自动关机。算力与存储是否继续计费以租用平台显示为准。

## 1. 选包与预检

| 文件 | 解压后工作目录 | 适合的操作 |
|---|---|---|
| P2-train.tar.gz | P2-train | 在租用的 GPU 主机做训练，把权重带回本地跑仿真。可缩短上传和占卡时间 |
| P2-offline.tar.gz | P2 | 训练与闭环均在同一环境运行，或作为本地接收回传权重的参考环境 |
| P2-teacher-source.tar.gz | 在上述任一目录内解压 | 原始采集记录，选做中间档时使用。两个主包均已能直接训练两个端点 |

两个主包选一个放到新主机即可。请在空目录中解压，解压前将文件指纹与随附的 SHA256SUMS.txt 逐项核对。例如只做训练时使用下面一组命令。

~~~bash
sha256sum P2-train.tar.gz
tar -xzf P2-train.tar.gz
cd P2-train
bash p2/preflight.sh 4 train
~~~

只做训练的包不带仿真器。预检末尾应出现 “P2 train preflight passed”。通过后执行第 2 节的训练命令和第 3 节的回传，评测需在另一份完整包里进行。

若选择完整包，在另一个空目录中操作。

~~~bash
sha256sum P2-offline.tar.gz
tar -xzf P2-offline.tar.gz
cd P2
~~~

进入解压目录，先做一次完整检查。参数 4 是要求验证的可见显卡数，本机单卡可换成 1。首次运行会核验包内文件，检查每张卡的 BF16 运算和模型初始值，再用一张卡各训练 5 步，完成 B、D、ACT、DP 四个模型的跨进程加载和每个模型 15 条原始动作。参考抓取要求逐帧、逐状态复现。

~~~bash
bash p2/preflight.sh 4
~~~

末尾出现 “P2 all preflight passed” 后再开始完整评测。多次对同一目录执行预检时，已完成且指纹一致的启动模型会复用。要验证全新安装，请在另一个目录重新解压。

若新 CPU 上出现图像或物理轨迹不一致，保留日志，可以单独验证训练。把模型带回已通过完整预检的参考环境评测，不合并不同渲染或物理版本的分数。

~~~bash
bash p2/preflight.sh 4 train
~~~

## 2. 选择需要投入的实验

默认只列计划，加上 “--run train” 才实际训练。两个主包均已有本机首个种子 3072 的长训 ACT、固定场景、数据、参数和选择规则。两个新的配对种子为 3073、3074。

| 命令中的实验名 | 内容 |
|---|---|
| official | 官方 40 条，6,400 步。B、D、从头训练 ACT、ImageNet ACT、DP |
| short | 官方 40 条，1,600 步。开发集选定的 ACT、ImageNet ACT、DP。原 B、D 的三种子记录已经保留 |
| endpoints | 同一采集器的 40 和 1,000 条，B 与 D 各 6,400 步 |
| middle | 同一采集器的 100、250、500 条。需要先准备中间档，仅在端点收益值得继续时使用 |

以端点为例，先核对计划，再独立执行训练与评测。每台机器首次运行前请把上述预检做完。终端退出会影响前台运行的子进程，长任务可在自己的持久终端会话中执行。

~~~bash
bash p2/run.sh endpoints --seeds 3073 3074
bash p2/run.sh endpoints --seeds 3073 3074 --run train --cards 4
bash p2/run.sh endpoints --seeds 3073 3074 --run evaluate --workers 8 --concurrent 2
~~~

每轮按逻辑设备顺序分配，不覆盖外部指定的可见设备集合。训练日志在 results/p2/dispatch，权重、场景记录和动作回算证明在 results/p2/fit。每个完整单元都有 fit.json，完整 50 回合的闭环评测另有 audit_test.json。评测还会重放每次原生成功，在 results/p2/hold 保存接触和保持证据。全部通过后，在 results/p2/tables 下导出模型汇总、逐场结果和配对比较表。进程退出后重跑相同命令会检查已完成的单元。未写完的训练单元从头重训。任何指纹不符都会报错。

评测完全在 CPU 上运行。示例会并发 2 个模型，每个模型 8 个场景进程，适合目标机器的 CPU 与内存配置。若主要希望节省 GPU 租用时间，可只在云端训练，将下面的回传包带回本地评测。

## 3. 回传与核验

在训练机上，运行下列命令只打包选中单元的训练记录和权重。已完成闭环与保持评测时可在最后一行追加 --evaluated，连同全部轨迹及保持记录一并保存。运行结束会输出文件大小和 SHA-256 指纹。

~~~bash
export P2_PORTABLE=1
source p2/env.sh train
python -m handoff pack endpoints ../roller-weights.tar.gz --seeds 3073 3074
~~~

传回已通过完整预检的另一份解压目录，先保存训练机给出的指纹。下列命令读入该值，核验包、锁定的训练数据、权重和日志。相同文件可以再次导入，已有同名但内容不同的文件将被拒绝。只回传权重时，在参考环境运行最后一行。先完成回传和本地核验再结束租用。

~~~bash
export P2_PORTABLE=1
source p2/env.sh train
read -r -p 'SHA-256 ' SUM
python -m handoff unpack endpoints ../roller-weights.tar.gz --sha256 "$SUM" --seeds 3073 3074
bash p2/run.sh endpoints --seeds 3073 3074 --run evaluate --workers 3 --concurrent 1
~~~

## 4. 可选的中间档与恢复实验

全部五档使用同一批按场景编号排序的成功示范，取前 N 条。前 40 条决定固定图像检索库，不随训练规模改变。主包已经包含两个端点。若需要中间档，在主目录解压另附的 P2-teacher-source.tar.gz，再执行以下命令。输出目录名分别是 ik_s2、ik_s3 和 ik_s4。

~~~bash
export P2_PORTABLE=1
source p2/env.sh train
python -m pack_clean 100 250 500
bash p2/run.sh middle --seeds 3073 3074
~~~

恢复实验使用单独的训练场景与测试场景。主包内已保留现场接管数据。下面的流程从同一个 ACT 父模型出发，分别续训干净数据对照组和混合纠正数据组，再从头自主运行三组。混合组的批次中有一半样本和对照组完全相同，另一半来自接管之后的专家指令。恢复训练不会把策略受扰前的动作当成专家标签。

~~~bash
bash p2/intervene.sh fit
for model in act_img_rel64 extra_clean extra_recovery; do
  bash p2/intervene.sh test "$model"
  (
    export P2_PORTABLE=1
    source p2/env.sh sim
    for kind in clean move bump slip; do
      python -m rec_audit "$model" "$kind"
    done
  )
done
~~~

如要重采，可在另一份新解压的完整包中保留场景规范并将已有纠正记录和训练集移到旁边备份，再按顺序执行 scenes、collect、fit 与 test。已有相同场景的记录会优先做指纹校验并复用。不要把专家接管的成功率当作机器人的自主成功率。

完成上述自由运行后，可从完全相同的扰动后状态做配对测试。以下命令还会在原始示范中复查动作限幅对专家接管的影响。分支测试只衡量受扰后接手的表现。

~~~bash
(
  export P2_PORTABLE=1
  source p2/env.sh sim
  python -m clip_check
  for model in extra_clean extra_recovery; do
    for kind in move bump slip; do
      python -m branch "$model" "$kind"
    done
  done
)
~~~

如需复查两个探索性对照，用同一完整包执行下列命令。第一项只放宽混合续训 ACT 的输出限幅，范围取自正常与纠正训练指令的并集。若原轨迹没有碰到发生变化的限幅，输出按定义完全不变，直接复用其已核验记录。第二项让原 ACT 看到相同起点无扰动时的图像，录像耗尽后保持其最后一帧输入。汇总会重新检查主评测与接手评测，输出 results/p2/tables/recovery。

~~~bash
(
  export P2_PORTABLE=1
  source p2/env.sh sim
  for kind in clean move bump slip; do
    python -m limit_probe "$kind"
  done
  for kind in move bump slip; do
    python -m visual_control "$kind"
  done
  python -m recovery_stats
  python -m probes
)
~~~

## 5. 额外的显式重试验证

原 ACT 不改权重。附加控制器有两种选择。视觉版从当前画面提取木色区域和手指外观的相对位置，再用训练场景中的脱手与正常图片拟合一个线性分类器。计时版在双爪连续闭合 6 个动作块后重试。两版最多触发一次，由 10 条张爪、60 条平滑退回和 10 条保持指令组成，之后继续使用同一个 ACT。返回起始关节指令期间仍运行仿真，不把滚筒复位。这项验证单独使用 16 个新的起点，不参与前面几组的选择。

以下在完整包内执行。先验证和复用训练图像及检测器，再做新的仿真。用于验证的视频由传感器轨迹重放得到，保存在 results/p2/witness 内。重试测试的逐场结果在 results/p2/tables/retry。

~~~bash
(
  export P2_PORTABLE=1
  source p2/env.sh sim
  python -m retry_collect 0 12
  python -m retry_filter
  python -m retry plan
  for arm in unchanged timer visual; do
    for kind in clean slip; do
      for start in 0 6 12; do
        python -m retry test "$arm" "$kind" --start "$start" --stop "$((start+6))"
      done
    done
  done
  python -m retry_results --physics
  python -m retry_examples
  python -m retry_more
)
~~~

该检测器依赖当前桌面、颜色和相机。只适用于本次仿真验证，不可直接连接实物。计时器也能利用任务完成后仿真立即停止这一性质。该对照用于检验视觉检测在相同重试动作之外是否有额外作用。

## 6. 可选的诊断

完整包内可做两项不改权重的核对。下面的命令中，第一项重放两种滚筒各一次，比较关节计算的位置与仿真器直接读数。第二项依赖第 5 节的对照轨迹。它在原 ACT 的每个有效落桌起点上，分别模拟保持握持和强制松爪。然后两边都恢复成同一份闭爪指令，检查画面是否足以区分物体位置。这一项不计入自主抓取和主动重试的成功率。

~~~bash
(
  export P2_PORTABLE=1
  source p2/env.sh sim
  python -m geo_check
  for start in 0 5 10 15; do
    python -m sensor_pair collect --start "$start" --stop "$((start+5))"
  done
  python -m sensor_pair report
)
~~~

如需独立复算本机正式结果，可在另一份全新的 P2-offline.tar.gz 上加解 P2-local-results.tar.gz，按 P2/research/RESULTS.md 操作。该附包不用于在新机器启动训练。

## 核心约定

1. 当前头部 RGB 图、首次检索后固定的一张目标 RGB 图和上一块自身指令。所有学习方法每 5 条原始动作重新观测，最多 400 条。平均轨迹按首次选中的模板运动，没有视觉纠偏。B、D 的部署模型不带 Forward Predictor。
2. 原生成功要求滚筒高度超过 0.8 米且双爪闭合。另在终止后保持最终位置目标、腕部速度置零并继续仿真 0.5 秒。要求首尾及新增 125 个物理步中的至少 113 步均有双侧接触，滚筒相对初始高度至少抬升 4 厘米。后者是附加诊断，不修改官方判据。
3. 抓取前冲击、滑落只在达成对应前置条件时触发。分别保留全部尝试、触发数、有效扰动数、自主完成数和严格保持数。滑落要求滚筒确实脱手落桌。人工松爪与真实世界中的随机滑落机制不同。
4. 物体真值仅供构造专家轨迹、施加扰动及事后核验。闭环控制不能查询物体坐标、真实关节读数、未来状态、专家或成功信号来选动作。原生终止规则仍由环境执行。

## 实现来源

- [RoboTwin 快照](https://github.com/RoboTwin-Platform/RoboTwin/tree/11702113eb0ef07d57222e2de88770d020b925c5) 与 [抓滚筒演示](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/tree/3dc3b798668feb99ac61cc9086d84cbcc3d79186/dataset/grab_roller)
- [公开 SADL 快照](https://github.com/zju3dv/SADL/tree/193a50621ddfc47a5a5f07c5a93c700b2b22fefc)
- [LeRobot 0.4.3](https://pypi.org/project/lerobot/0.4.3/) 的 [ACT](https://arxiv.org/abs/2304.13705) 与 [Diffusion Policy](https://arxiv.org/abs/2303.04137) 模型类。训练器、动作表示、数据接口与评测由本实验提供，DP 使用较小的条件一维 U-Net。上游文件和模型权重的摘要在 p2/upstream.py。
- 该包面向当前实验的私人复现。相关源代码、资源、模型与二进制依赖保留各自的许可证及使用条件。
