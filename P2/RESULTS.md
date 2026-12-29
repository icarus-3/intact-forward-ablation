> **公开版请先看 [复现指南](../REPRODUCE.md)。** 本文保留本地实验记录。公开版按阶段拆包，第三方运行环境和上游仿真资源由安装脚本获取。旧版大包名称和启动方式仅供追溯。
>
> **For the public release use [REPRODUCE.md](../REPRODUCE.md).** The local archive names and runtime instructions below describe the original workstation bundle.

# 在另一台机器上复算本机结果

本包只提供实验数据、训练产物、相机记录和复核脚本。无需把它上传到付费机器。下述核验需要 Linux x86-64。请从一个全新的空目录开始，使用下载时随附的 SHA256SUMS.txt 确认文件指纹后再解压。避免把本机验证结果和后续新运行的结果混在一起。

将 P2-offline.tar.gz 和 P2-local-results.tar.gz 放在同一目录。第二个包只增加完整版中没有的文件。运行下列命令，默认既不训练也不启动仿真。

~~~bash
sha256sum P2-offline.tar.gz P2-local-results.tar.gz
tar -xzf P2-offline.tar.gz
tar -xzkf P2-local-results.tar.gz
cd P2
export P2_PORTABLE=1
source p2/env.sh train
python research/recheck.py
~~~

若要逐条检查自采的 1,000 条示范，把另外一份 P2-teacher-source.tar.gz 放在 P2 外面的同一层目录中。无需解压。在上面的目录执行以下命令。

~~~bash
python research/recheck.py --with-source
~~~

复算脚本需要正常模式的 Python 与 NumPy。请保持断言启用。它只读实验原件，在 verification/tables 写出新的汇总。research/tables 保留首次本机核验的参考表。主包的说明文件给出了重新训练、物理重放和新场景评测的入口。

本次复算核对两个清单、模型及训练记录的指纹、固定起点、动作块和历史、目标库、原生终止、额外半秒的接触和高度、同起点接手、事件有效性、真实重试、相机记录和原有汇总。指定 --with-source 后，还逐条核对原始采集记录、图像与训练数组。它复用已核验的物理记录，不会把已经保存的日志算成一次新实验。

## 复核额外的离线诊断

默认复算还会用保存的特征与动作记录核对读出误差、动作顺序、预测值和对照。所有读出头仅在训练集内选择正则强度。额外采集的 16 条专家轨迹位于结果附包的 results/p2/diagnostic/ik，不会用于训练策略。模型从未接收用于计算误差的物体坐标。事后分出的成功、超时和前 10 个预测窗口仅用于查明少数长轨迹的影响。

如果还想从权重重新提取特征，可在已核验的完整包加结果附包目录 P2 中执行下述可选操作。原始轨迹需要再解压一份。重新提取只使用 CPU，使用一个未创建过的输出目录。仿真环境脚本会改变工作目录，下段的子进程已处理此事。

~~~bash
tar -xzkf ../P2-teacher-source.tar.gz
export P2_PORTABLE=1
source p2/env.sh train
CUDA_VISIBLE_DEVICES="" python research/probe_extract.py --out verification/recomputed_features
(
  source p2/env.sh sim
  python "$BASE2/research/action_probe.py" --out "$BASE2/verification/recomputed_commands"
)
python research/compare_predictions.py
~~~

位置读出使用训练示范前 40 或 1,000 张首图和仿真坐标，评估使用固定 50 个留出场景。未来预测以实际日志为条件，动作置换按时刻在可用场景中循环，比较预测下一个五步间隔后的 192 维 Z。命令回放固定专家录像，所有模型按首帧自行检索目标，分别输入专家历史或自己的历史。静帧对照只替换当前画面。回放不会更新物理世界，不得算入自主控制成功数。

## 单独复核夹爪时序

接管诊断使用上述专家轨迹的前 8 个起点，每个条件最多 120 条指令。全专家、只替换手臂、只替换夹爪都用到了这些起点的专家指令。专家轨迹结束后保持其最后目标。每个块都把实际发送的指令作为下一块历史。这部分仅用于定位误差。

之后用 1,000 条训练示范按时刻逐维计算夹爪开度中位数，较短轨迹以末条指令延长。在另一批新起点上测试原 B、原 D、预训练 ACT、两种只替换夹爪的策略和同样夹爪曲线下的平均轨迹。平均轨迹按初始图检索的滚筒类别逐时刻求手臂关节均值。这 6 组都没有测试时专家，最多运行 400 条指令。它们是事后设计、单独锁定的验证集，和原定 50 个测试起点分开列出。

复算时会重新从训练数组构建定时指令并校验 96 份重放记录。可选的整轮物理复测需要在完整包加结果附包目录启动仿真。建议先结束其他占用较大的仿真。在参考环境中，两项全部重跑的预计时间长于一般的报表复算。

~~~bash
(
  export P2_PORTABLE=1
  source p2/env.sh sim
  for part in 0 1; do
    for pair in 0 1 2 3; do
      python "$BASE2/research/finger_audit.py" --part "$part" --pair "$pair" --audit "$BASE2/verification/branch_${part}_${pair}.json"
    done
  done
  for part in 0 1 2 3; do
    for arm in B D B_timed D_timed mean_timed ACT; do
      python "$BASE2/research/grip_sim.py" --arm "$arm" --part "$part" --audit
    done
  done
)
~~~

第一组复测在 verification 新建记录。第二组会将程序输出与存档逐项比较。两组都需要原有的存档。任何数值不一致均会触发断言。

本机预试验只包含一个新增训练种子。早期 B、D 的三个训练种子和平均轨迹保留在完整版中。没有将专家接管与自主成功合并，训练场景的小样本调试也不计入正式结果。各项方法和不确定性见主报告。
