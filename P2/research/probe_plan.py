"""Freeze an exploratory offline assay before extracting its representations."""

from common import aliases, read, sha, OUT, data_path, P1, TASK
from lock import immutable
from pathlib import Path

OUTP = OUT / "diagnostic"
ENCODERS = ["untrained", "ik_s1_B", "ik_s1_D", "ik_s5_B", "ik_s5_D"]
FUTURE = ["ik_s1_D", "ik_s5_D"]
SOURCE = "act_img_rel64"


def rule():
    weights = {t: read(aliases(t) / "3072/fit.json")["weights"] for t in ENCODERS[1:] + [SOURCE]}
    return dict(
        labels="Offline only. No change to any controller. Initial roller x,y in world metres. Compare Euclidean errors on the same 50 held-out reset images. Equal probe labels across checkpoints; 40 and 1000 nested teacher reset images. Mean position control, downsampled 28x28 RGB, and projected ViT features.",
        ridge="Single ridge coefficient for both coordinates. Center training features by dimension and normalize by rms vector norm using only the train fold. Intercept unpenalized. Five shuffled inner folds, select lowest squared Euclidean error, then refit on all available training labels. No held-out scores in tuning.",
        grid=[1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100],
        cv_seed=816280,
        seed=3072,
        forwards="Teacher forced offline only. For a three-frame context spaced five controls apart, predict the last token's next 192-D projected embedding, never issue a prediction or action. Record predictor MSE, persistence (copy current Z), and sensitivity to swapping all three action chunks with the next trajectory at that same step. Do not pool latent scales across checkpoints.",
        sensitivity="Cycle donors in scene-ID order within each time, require >=2 trajectories. Report ratios of sum squared errors and scene-level wins. Predictions use the three logged 5-command blocks. Exclude the partial terminal block and require the next image to be available.",
        splits="First 16 fresh IK seeds, keeping successful demonstrations. Also use the 50 official previously logged trajectories of the unchanged pretrained ACT. All frames after reset are excluded from location readout. Both analyses post hoc, no new policy training or selection.",
        test_initial_sha=sha(P1 / TASK / "scenes/test.json"),
        sensor="head RGB 112x112",
        fit=weights,
        actors=ENCODERS,
        futures=FUTURE,
        train_sha=read(data_path("ik_s5") / "data.json")["data_sha256"],
        holdout=list(range(475000, 475016)),
        code=sha(Path(__file__)),
    )


def check():
    plan = rule()
    assert read(OUTP / "plan.json") == plan
    return plan


if __name__ == "__main__":
    d = rule()
    immutable(OUTP / "plan.json", d)
    print("DIAGNOSTIC PLAN", sha(OUTP / "plan.json"))
