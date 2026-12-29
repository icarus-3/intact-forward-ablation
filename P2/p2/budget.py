"""Secondary budget-matched controls. All use relative chunks from the same 40 official demos."""

import argparse, subprocess, sys
from common import aliases, SEEDS, read, sha, S1, P1, TASK
from lock import immutable
from gate import records, paired

CELLS = dict(equal64_B="B", equal64_D="D", equal64_ACT="ACT")


def lock(tag):
    cond = CELLS[tag]
    ref = read(aliases("act_img_rel64") / "protocol.json")
    assert ref["recipe"]["kind"] == "relative" and ref["steps"] == 6400
    spec = dict(
        tag=tag,
        label=cond,
        seeds=SEEDS,
        steps=6400,
        batch=16,
        kind="relative",
        source="s1",
        pretrained=False,
        data_sha256=sha(S1 / "train.npz"),
        goal_sha256=sha(S1 / "goals.npz"),
        scenes=sha(P1 / TASK / "scenes/test.json"),
        purpose="secondary controls for training duration and initialization, excluded from the maturity decision",
        reference=sha(aliases("act_img_rel64") / "protocol.json"),
    )
    immutable(aliases(tag) / "protocol.json", spec)
    return spec


def fit(tag, seed):
    c = lock(tag)
    args = (
        ["train_base", tag, "act", "relative"] if c["label"] == "ACT" else ["train_bd", tag, "s1", c["label"]]
    )
    subprocess.run([sys.executable, "-m", *args, str(seed), "--steps", "6400"], check=True)
    s = read(aliases(tag) / str(seed) / "fit.json")
    assert all(c[k] == s[k] for k in ["steps", "batch", "data_sha256", "goal_sha256", "kind"])
    ref = aliases("act_img_rel64") / str(seed) / "fit.json"
    if ref.exists():
        assert read(ref)["order"] == s["order"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["lock", "fit", "compare"])
    p.add_argument("seed", type=int, choices=SEEDS)
    p.add_argument("--only", choices=list(CELLS))
    a = p.parse_args()
    if a.mode == "compare":
        q = {k: records(aliases(k) / str(a.seed)) for k in list(CELLS) + ["act_img_rel64"]}
        print("D vs B", paired(q["equal64_D"], q["equal64_B"]))
        print("ACT warm vs cold", paired(q["act_img_rel64"], q["equal64_ACT"]))
    else:
        for tag in CELLS:
            if not a.only or tag == a.only:
                if a.mode == "lock":
                    lock(tag)
                else:
                    fit(tag, a.seed)
