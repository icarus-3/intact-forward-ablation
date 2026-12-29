# INTACT · Forward ablation

[中文](#中文) · [English](#english) · [PushT PDF](P1/INTACT-P1.pdf) · [RoboTwin PDF](P2/P2-brief.pdf) · [复现步骤 / Reproduction](REPRODUCE.md) · [Downloads / 下载](https://github.com/icarus-3/intact-forward-ablation/releases/tag/v1.0.0)

```bash
git clone https://github.com/icarus-3/intact-forward-ablation.git
cd intact-forward-ablation
python3 check.py
```

## 中文

**关闭推理时的未来预测，训练 Forward 还有用吗？** 在 PushT 上有。B 和 D 都使用 Goal、Local 和 SIGReg，D 额外学习动作条件下的下一帧表征。两组每执行 5 个原始动作重新观测，预测器不参与动作决策。

| 实验 / Experiment | B | D | D − B |
|---|---:|---:|---:|
| PushT 留出起点 / held-out starts | 38.30% | 69.47% | +31.17 pp |
| 冻结编码器，重训控制器 / frozen encoder, fresh actor | 42.89% | 74.83% | +31.94 pp |
| RoboTwin 滚筒抓稳 / sustained grasp | 13/50 | 16/50 | +6 pp |

PushT 使用三个配对训练种子，每个种子 1,818 个留出起点。加入 SADL 后，E 相对 D 平均下降 2.90 个百分点，95% 场景区间为 [−5.87, +0.02]。三维抓取使用 40 条官方示范和 6,400 步训练，新增对照只有一个种子。D 相对 B 的配对区间为 [−10, +22] 个百分点。预训练 ACT 抓稳 42/50。另采 1,000 条示范后 B、D 均为 0/50。滑落后的主动抓回来自外加重试规则，匹配场景中视觉版和定时版各 5/10，原 ACT 为 0/10。

**复核**　上方命令需要 Python 3.10+，无需 GPU、第三方包或训练数据。脚本从逐回合记录复算主要数字。完整方法见[八组消融](P1/results/p1/summary/速查/03_八组留出起点.csv)、[配对结果](P1/results/p1/summary/速查/02_配对差.csv)和[三维实验](P2/tables/cells.csv)。

运行 `python3 fetch.py reports` 即可将全部交互报告下载到 `downloads/`，浏览器打开即可查看。需要重跑闭环、核对权重或从头训练时，请看[分步复现指南](REPRODUCE.md)。

## English

**Does Forward training help when the predictor is removed at inference?** On PushT, the gain persists after freezing the ViT and projector and training fresh, identically initialized actors. B and D share Goal, Local and SIGReg. Only D learns action-conditioned forward prediction. Both use fresh RGB every five primitive actions. The experiment isolates the training effect. It does not measure the marginal value of online planning.

PushT uses three paired seeds and 1,818 held-out starts per seed. Adding SADL to D gave −2.90 pp (95% scene interval −5.87 to +0.02). On RoboTwin, the 40-demo comparison used one seed and 6,400 updates. The paired interval for D minus B spans −10 to +22 pp. Pretrained ACT held 42/50. With 1,000 newly collected demonstrations, B and D each held 0/50. On ten matched drops, explicit visual and timer retry rules each recovered five, versus zero for unmodified ACT.

**Verify** with Python 3.10+ using the commands above. No GPU or dependencies are needed to recount the exported episodes. This check does not retrain policies. Intervals describe test scenes, not training-seed variability.

Run `python3 fetch.py reports` for offline HTML reports in `downloads/`. See the [reproduction guide](REPRODUCE.md) for checkpoints, replay, raw audits and training.

## Sources / 来源

Independent study using [INTACT](https://arxiv.org/abs/2607.26056), [SADL](https://github.com/zju3dv/SADL), [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin) and [LeRobot](https://github.com/huggingface/lerobot). No private INTACT-Zero code or weights were used. See [attribution](NOTICE.md).
