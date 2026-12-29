# INTACT 在 PushT 与 RoboTwin 上的 Forward 消融实验

[English](README.md) · **简体中文** &nbsp; | &nbsp; [复现指南](REPRODUCE.md) · [下载复现包](https://github.com/icarus-3/intact-forward-ablation/releases/tag/v1.0.0)

**推理时移除预测器，训练阶段学习预测未来状态还能改善控制吗？** 在 PushT 上，加入 Forward 训练使成功率提高了 **31.17 个百分点**。冻结视觉编码器并重新训练控制器后，优势仍然保留。RoboTwin 三维抓取暂未观察到稳定收益。

本项目独立复现公开的 [INTACT](https://arxiv.org/abs/2607.26056) 和 [SADL](https://github.com/zju3dv/SADL) 方法，未使用 INTACT-Zero 的私有代码、权重或数据。

## 快速复核

使用 Python 3.10 或更高版本。脚本仅依赖标准库，从逐回合记录复算主要结果，无需 GPU、训练数据或模型权重。

```bash
git clone https://github.com/icarus-3/intact-forward-ablation.git
cd intact-forward-ablation
python3 check.py
```

运行 `python3 fetch.py reports` 下载四份离线 HTML 报告，浏览器打开 `downloads/` 下的文件即可查看。闭环重放、权重核验和重新训练的步骤见[复现指南](REPRODUCE.md)。

## 实验设计

B 和 D 均使用 Goal、Local 和 SIGReg。D 额外学习根据动作预测下一时刻的视觉表征。同一种子内使用相同初始化和训练数据顺序。推理时均每执行 5 个原始动作重新观测一次 RGB 图像，每次只执行一个动作块，关闭 Forward Predictor。

| 评测条件 | B | D | D − B | 95% 场景区间 |
|---|---:|---:|---:|---:|
| PushT 留出起点 | 38.30% | 69.47% | +31.17 | +26.51 至 +35.85 |
| PushT 冻结编码器，重训控制器 | 42.89% | 74.83% | +31.94 | +25.93 至 +38.61 |
| RoboTwin 双侧抓稳滚筒 | 13/50 | 16/50 | +6 | −10 至 +22 |

差值与区间单位为百分点。区间反映测试场景的波动，不包含训练种子间的不确定性。该设计分离了 Forward 的训练贡献。固定观测频率时，在线预测还能带来多少额外收益，仍待验证。

### PushT

三个配对训练种子共用 18 个留出姿态组的 1,818 个起点。冻结实验保留 ViT、Projector 及 BatchNorm 状态，重新初始化控制器，两侧从相同初始参数出发，关闭 Forward 训练。D 再加入 SADL 后，平均变化为 **−2.90 个百分点**，95% 场景区间为 −5.87 至 +0.02 个百分点。

[八组消融](P1/results/p1/summary/速查/03_八组留出起点.csv) · [配对对照](P1/results/p1/summary/速查/02_配对差.csv) · [PushT 报告](P1/INTACT-P1.pdf)

### RoboTwin

使用 40 条官方示范、训练 6,400 步时，预训练 ACT 抓稳 42/50 次。该预算下 B 和 D 的配对对照使用一个训练种子。改用新采集的 1,000 条示范并保持更新步数相同，B 和 D 均为 0/50。

在物理过程相同的 10 个滑落场景中，原始 ACT 主动抓回 0 次，视觉和定时两种重试规则各抓回 5 次。两种规则均在部署阶段额外加入。

[基线结果](P2/tables/cells.csv) · [重试明细](P2/tables/retry_matched.csv) · [三维实验简报](P2/P2-brief.pdf) · [来源与致谢](NOTICE.md)
