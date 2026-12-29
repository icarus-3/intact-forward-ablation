# INTACT Forward Ablation on PushT and RoboTwin

**English** · [简体中文](README.zh-CN.md) &nbsp; | &nbsp; [Reproduction guide](REPRODUCE.md) · [Release files](https://github.com/icarus-3/intact-forward-ablation/releases/tag/v1.0.0)

**Does learning to predict future states improve control when the predictor is removed at inference?** On PushT, training with forward prediction improved success by **31.17 percentage points**. The gain persisted when we froze the visual encoder and trained a new actor. On RoboTwin, the grasping results remain inconclusive.

This independent reproduction uses the public [INTACT](https://arxiv.org/abs/2607.26056) and [SADL](https://github.com/zju3dv/SADL) methods. It uses no private INTACT-Zero code, weights or data.

## Check the results

Run with Python 3.10 or newer. The checker recomputes the main comparisons from episode records using only the standard library. No GPU, training data or model downloads are required.

```bash
git clone https://github.com/icarus-3/intact-forward-ablation.git
cd intact-forward-ablation
python3 check.py
```

To view the four offline HTML reports, run `python3 fetch.py reports` and open the files in `downloads/`. For closed-loop replay, checkpoint verification and retraining, follow the [reproduction guide](REPRODUCE.md).

## Experimental design

B and D share the Goal and Local losses and SIGReg. D also learns to predict the next visual representation given the action. We paired initialization and training data order within each seed. Both policies receive fresh RGB every five primitive actions and execute one action block per observation. Neither calls the forward predictor at inference.

| Evaluation | B | D | D − B | 95% scene interval |
|---|---:|---:|---:|---:|
| PushT, held-out starts | 38.30% | 69.47% | +31.17 pp | +26.51 to +35.85 |
| PushT, frozen encoder and fresh actor | 42.89% | 74.83% | +31.94 pp | +25.93 to +38.61 |
| RoboTwin, sustained roller grasp | 13/50 | 16/50 | +6 pp | −10 to +22 |

Intervals are in percentage points and reflect variation across test scenes. They do not capture uncertainty across training seeds. This design isolates the training effect. The benefit of online prediction at a fixed observation rate remains open.

### PushT

We evaluated three paired seeds on the same 1,818 starts from 18 held-out pose groups. In the frozen experiment, we kept the ViT, projector and BatchNorm state, then trained identically initialized actors with forward prediction disabled. Adding SADL to D yielded **−2.90 pp** on average, with a 95% scene interval of −5.87 to +0.02 pp.

[Eight-way ablation](P1/results/p1/summary/速查/03_八组留出起点.csv) · [Paired comparisons](P1/results/p1/summary/paired.csv) · [PushT report, Chinese PDF](P1/INTACT-P1.pdf)

### RoboTwin

With 40 official demonstrations and 6,400 updates, pretrained ACT sustained 42/50 grasps. The matched B/D comparison at this budget used one training seed. With 1,000 newly collected demonstrations at the same update budget, both B and D scored 0/50.

On ten matched drops, unmodified ACT achieved 0/10 active recoveries. Explicit visual and timer-based retry rules each achieved 5/10. The rules were added at deployment.

[Baseline results](P2/tables/cells.csv) · [Recovery trials](P2/tables/retry_matched.csv) · [RoboTwin brief, Chinese PDF](P2/P2-brief.pdf) · [Sources and credits](NOTICE.md)
