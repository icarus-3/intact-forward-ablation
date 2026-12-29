"""Additional positive control. Fixed public ACT recipe on fresh IK data, never used to choose checkpoints."""

import argparse, sys, subprocess
from common import P1, TASK, sha, read, data_path, aliases
from lock import immutable
from gate import validate


def run(n):
    d = "ik_s1" if n == 40 else "ik_s5"
    spec = validate()
    seed = spec["seed"]
    src = read(aliases(spec["tag"]) / "protocol.json")
    s = read(data_path(d) / "data.json")
    tag = d + "_ACT"
    assert src["recipe"]["pretrained"] and src["recipe"]["kind"] == "relative" and src["steps"] == 6400
    cfg = dict(
        tag=tag,
        steps=6400,
        batch=16,
        source=d,
        seeds=[seed],
        data_sha256=s["data_sha256"],
        goal_sha256=s["goal_sha256"],
        episodes=n,
        scenes=sha(P1 / TASK / "scenes/test.json"),
        parent=sha(aliases(spec["tag"]) / "protocol.json"),
        purpose="Check learnability of the new demonstration source with the independently fixed ACT recipe",
    )
    immutable(aliases(tag) / "protocol.json", cfg)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "train_base",
            tag,
            "act",
            "relative",
            str(seed),
            "--pretrained",
            "--dataset",
            d,
            "--steps",
            "6400",
        ],
        check=True,
    )
    fit = read(aliases(tag) / str(seed) / "fit.json")
    public = read(aliases(spec["tag"]) / str(seed) / "fit.json")
    for k in ("family", "kind", "steps", "batch", "parameters", "learning_rate", "actor_horizon"):
        assert fit[k] == public[k]
    for g in "BD":
        ref = read(aliases(d + "_" + g) / str(seed) / "fit.json")
        assert (
            fit["order"] == ref["order"]
            and fit["data_sha256"] == ref["data_sha256"]
            and fit["goal_sha256"] == ref["goal_sha256"]
        )
    print("CHECKED TEACHER CONTROL", tag)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("n", type=int, choices=[40, 1000])
    run(p.parse_args().n)
