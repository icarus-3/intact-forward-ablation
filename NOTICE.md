# Sources and attribution

This independent reproduction uses the public SADL implementation. The article and public training recipe differ. The main comparisons use the same release recipe within each seed. The archived configurations are authoritative for these runs.

- [SADL](https://github.com/zju3dv/SADL/tree/193a50621ddfc47a5a5f07c5a93c700b2b22fefc) by Junhan Sun et al. See [MIT license](P1/SADL/LICENSE), [NOTICE](P1/SADL/NOTICE.md) and [LeWM license](P1/SADL/third_party/LeWM-MIT-LICENSE.txt). An older evaluation snapshot retains its own notices in P1/SADL-dc19e23.
- [INTACT](https://arxiv.org/html/2607.26056v2) and [SADL paper](https://arxiv.org/html/2611.21596v2). The A–H labels are local experiment IDs.
- [PushT data and reference checkpoint](https://huggingface.co/DavidSunok/SADL) and [RoboTwin 2.0 data](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0) are provided by their respective authors. The training scripts use pinned revisions.
- [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin/tree/11702113eb0ef07d57222e2de88770d020b925c5) by Tianxing Chen et al. See [MIT license](P2/robot/RoboTwin/LICENSE). The simulations, rendered observations and policies in these experiments use RoboTwin.
- [LeRobot](https://github.com/huggingface/lerobot), [Diffusers](https://github.com/huggingface/diffusers) and [PyTorch](https://pytorch.org/) supply the ACT and Diffusion Policy components. See P2/p2/upstream.py for the exact files and hashes.

Third-party software, datasets, assets and weights retain their original terms. This repository grants no additional license to upstream material.

The public P2 audit uses only numeric joint origins, axes and contact transforms extracted from the ALOHA AgileX description and roller models 0 and 2 in RoboTwin. Files in P2/calibration are for offline calculations only. Full simulation loads the original assets separately.
