"""One self-contained PushT policy call. No environment or HDF5 file is opened."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import stable_pretraining as spt
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torchvision import tv_tensors
from torchvision.transforms import v2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "SADL/src/model"))
sys.path.insert(0, str(ROOT))
from p0.first_block import first_block  # noqa: E402


class PushTPolicy:
    """Predict one physical block of five 2-D PushT commands from the latest images and history."""

    def __init__(self, checkpoint=ROOT / "model/pusht", device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = instantiate(OmegaConf.load(checkpoint / "config.yaml"))
        weights = torch.load(checkpoint / "weights_epoch_1.pt", map_location="cpu", weights_only=True)
        self.model.load_state_dict(weights, strict=True)
        self.model.eval().requires_grad_(False).to(self.device)
        self.model.interpolate_pos_encoding = True
        scaler = json.loads((checkpoint / "eval_scaler.json").read_text())
        self.mean = np.asarray(scaler["mean"])
        self.std = np.asarray(scaler["std"])
        self.transform = v2.Compose(
            [
                v2.ToImage(),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(**spt.data.dataset_stats.ImageNet),
                v2.Resize(224),
            ]
        )

    def _image(self, pixels):
        if pixels.shape != (224, 224, 3) or pixels.dtype != np.uint8:
            raise ValueError("Expected a single 224 x 224 x 3 RGB uint8 image.")
        chw = tv_tensors.Image(pixels.transpose(2, 0, 1))
        return self.transform(chw)[None, None].to(self.device)

    @torch.inference_mode()
    def __call__(self, pixels, goal, history=None, *, check_full=False):
        # Oldest to newest. Missing actions are raw zeros, left-padded before standardization.
        h = np.zeros((5, 2), np.float32)
        if history is not None:
            history = np.asarray(history, dtype=np.float32)
            if not (
                history.ndim == 2
                and history.shape[1] == 2
                and len(history) <= 5
                and np.isfinite(history).all()
            ):
                raise ValueError("Expected at most five finite pairs of PushT actions.")
            if len(history):
                h[-len(history) :] = history
        h -= self.mean
        h /= self.std
        obs = {
            "pixels": self._image(pixels),
            "goal": self._image(goal),
            "action": torch.from_numpy(h.reshape(1, 1, 10)).to(self.device),
        }
        block = first_block(self.model, obs)
        if check_full:
            full = self.model.get_action(obs, horizon=5)[:, :1]
            torch.testing.assert_close(block, full, rtol=0, atol=1e-6)
        result = block.reshape(5, 2).cpu().numpy().copy()
        result *= self.std
        result += self.mean
        if not np.isfinite(result).all():
            raise FloatingPointError("Non-finite simulated action")
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "model/pusht")
    parser.add_argument("--input", type=Path, default=ROOT / "evidence/example.npz")
    parser.add_argument("--device", choices=("cuda", "cpu"))
    args = parser.parse_args()
    policy = PushTPolicy(args.checkpoint, args.device)
    with np.load(args.input) as d:
        actual = policy(d["pixels"], d["goal"], d.get("history"), check_full=True)
        output = {
            "device": str(policy.device),
            "same_device_full_plan_check": True,
            "actions": actual.tolist(),
        }
        if "expected" in d:
            output["max_abs_error_vs_rollout"] = float(np.max(np.abs(actual - d["expected"])))
            # The stored solver output is from a different batch size (100), always on CUDA.
            # Precision and convolution algorithms can differ for CPU or batch 1. Print the raw difference.
        print(json.dumps(output))
