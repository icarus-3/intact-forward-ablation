"""After freezing all maps: which variables are readable through the original probe weights?
These auxiliary analyses never determine an actor, a map, or a development choice.
"""

import argparse
import numpy as np
from check_push import SEEDS, CROSS, A8, verify, read, write, digest, original, matched_split
from metrics import table, OUT
from analyze_z import Source
from probe_math import Z, score
import responses
import intent_probe as ip
import align_math


def fit_quality(test, target):
    err = np.sum((test - target) ** 2)
    return float(1 - err / np.sum((target - target.mean(0)) ** 2))


def inspect(seed, data, split, legacy):
    base = A8 if legacy else Source(seed)
    m = {g: verify.arrays(base / g / "moments.npz") for g in "BD"}
    ia = {g: verify.arrays(base / g / "intent.npz") for g in "BD"}
    maps = CROSS / str(seed) / "alignment"
    info = read(maps / "fit.json")
    assert info["map_sha256"] == digest(maps / "maps.npz") and info["z_sha256"] == digest(
        maps / "paired_z.npz"
    )
    for g in "BD":
        assert info["models"][g] == read(original(seed, g) / "train/training.json")["model_sha256"]
        assert info["models"][g] == read(base / g / "probe.json")["model_sha256"]
        assert digest(base / g / "moments.npz") == read(base / g / "probe.json")["moments_sha256"]
        assert digest(base / g / "intent.npz") == read(base / g / "intent.json")["intent_sha256"]
    fixed = verify.arrays(maps / "maps.npz")
    train = verify.arrays(maps / "paired_z.npz")
    result = []
    for src, dst in ("BD", "DB"):
        x = m[src]["held"][:, Z].astype(float)
        y = m[dst]["held"][:, Z].astype(float)
        goal = ia[src]["goal_held"].astype(float)
        goal_target = ia[dst]["goal_held"].astype(float)
        v = train[dst][~split["val"]]
        self_map, _ = align_math.fit(v, v)
        for mode, a, b in [
            ("native", y, goal_target),
            ("self_ridge", y @ self_map, goal_target @ self_map),
            ("direct", x, goal),
            ("mapped", x @ fixed[src + dst], goal @ fixed[src + dst]),
        ]:
            test = m[dst]["held"].copy()
            test[:, Z] = a
            side = {**m[dst], "held": test}
            readout = score(side, data)
            action = ip.measure(
                side, dict(**{k: v for k, v in ia[dst].items() if k != "goal_held"}, goal_held=b), data
            )[0]
            counter = responses.measure(side, data, A8 / "protocol")
            row = dict(
                seed=seed,
                source=src,
                reference=dst,
                transform=mode,
                now_fit=fit_quality(a, y),
                goal_fit=fit_quality(b, goal_target),
                intent_skill=float(
                    1 - np.sum(((b - a) - (goal_target - y)) ** 2) / np.sum((goal_target - y) ** 2)
                ),
                now=readout["z_now"],
                five=readout["hist_z_5"],
                twenty_five=readout["hist_z_25"],
                response=counter["z"],
                response_history=counter["hist_z"],
                visual_commands=action["expert_visual_only"],
                commands=action["expert_pair"],
            )
            if mode == "native":
                np.testing.assert_allclose([row["now_fit"], row["goal_fit"], row["intent_skill"]], 1.0)
                np.testing.assert_allclose(
                    row["now"], read(base / dst / "probe.json")["scores"]["z_now"], atol=1e-7
                )
            if mode == "mapped" or mode == "native":
                print(
                    seed,
                    src + dst,
                    mode,
                    "intent, now, response, actions",
                    np.round([row[k] for k in ("intent_skill", "now", "response", "commands")], 3),
                )
            result.append(row)
    return result


def run(seeds, legacy=False):
    assert not legacy or seeds == [3072]
    _, pd = verify.protocol(A8)
    split = matched_split()
    rows = []
    for s in seeds:
        rows.extend(inspect(s, pd, split, legacy))
    if not legacy:
        table("mapped_readout.csv", rows)
        write(OUT / "mapped_readout.json", rows)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--legacy", action="store_true")
    a = p.parse_args()
    run(a.seeds, a.legacy)
