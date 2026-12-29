"""One replication. Keep previous held-out poses fixed and change the training RNG only."""

import argparse
import hashlib
import io
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "a8"))
import design
import fit


def main():
    import torch
    import numpy as np

    ap = argparse.ArgumentParser()
    ap.add_argument("seed", type=int, choices=[3073, 3074])
    ap.add_argument("group", choices=tuple(design.GROUPS))
    a = ap.parse_args()
    seed, label = a.seed, a.group
    assert (
        design.digest(ROOT / "grouped/episodes.json")
        == "1a5d499b81ad461390530f4243e0307a1c886a91492536dbfab6e779eed6cfdb"
    )
    assert (
        design.digest(ROOT / "grouped/episode_groups.npy")
        == "958a14f79aa2d97c5443f2343a55563675aade0d2cff9b7fe65b7426ee0829fc"
    )
    assert (
        design.digest(ROOT / "a8/fit.py")
        == "796a8846dcb14eb9e5e9114886b5284c728de43d684a8445fc45b3000a4dd981"
    )
    cells = design.read(ROOT / "SADL/src/matrix.json")
    name = f"INTACT_PUSHT_S{seed}"
    assert cells[name] == {**cells[design.BASE], "seed": seed, "id": name}
    fit.BASE = name
    fit.TRAIN = ROOT / "runs" / "p1" / str(seed)
    fit.HELD = fit.TRAIN / "expected"

    def npy_hash(a):
        b = io.BytesIO()
        np.save(b, a)
        return hashlib.sha256(b.getvalue()).hexdigest()

    expected = {
        "seed": seed,
        "order_sha256": npy_hash(np.random.default_rng(seed).permutation(design.N)),
        "train_sha256": npy_hash(
            torch.randperm(design.N, generator=torch.Generator().manual_seed(seed)).numpy()
        ),
    }
    ref = fit.HELD / "training.json"
    if ref.exists():
        assert design.read(ref) == expected
    else:
        design.write(ref, expected)

    def config(label, workers):
        return {**design.conf(label, workers), "seed": seed, "id": name}

    fit.conf = config
    print("seed", seed, "label", label, "fixed grouped split", expected, flush=True)
    fit.launch(argparse.Namespace(group=label, workers=5, mode="original", check=False))
    path = fit.TRAIN / label
    assert design.read(path / "COMPLETE.json")["optimizer_steps"] == design.STEPS
    init = design.read(path / "audit_1.json")["parameters_sha256"]
    for d in fit.TRAIN.glob("*/audit_1.json"):
        assert design.read(d)["parameters_sha256"] == init
    print("Complete and matched", seed, label, init)


if __name__ == "__main__":
    main()
