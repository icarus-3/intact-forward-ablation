"""Auxiliary control only. Make a shared, goal-conditional reference from training trajectories.
The direct B/D results are not overwritten. No time warping, test trajectories or oracle goals.
"""

from pathlib import Path
import json, hashlib, argparse
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RT = ROOT / "results/p1/robotwin"
GUIDE = RT / "guided"


def hs(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(task):
    data = RT / task / "data"
    meta = json.loads((data / "data.json").read_text())
    assert hs(data / "train.npz") == meta["data_sha256"] and hs(data / "goals.npz") == meta["goal_sha256"]
    assert meta["available"] == 40 and set(meta["train_ids"]) <= set(range(40))
    train = dict(np.load(data / "train.npz"))
    bank = dict(np.load(data / "goals.npz"))
    obs = train["commands"]
    sums = []
    keys = []
    pos = 0
    sizes = []
    for g, i in enumerate(meta["train_ids"]):
        ep = meta["episodes"][i]
        assert ep["success"] and ep["index"] == i
        t = ep["steps"]
        ids = train["index"][train["group"] == g]
        np.testing.assert_array_equal(ids, np.arange(pos, pos + t + 1 - 35))
        # q[t] is the first of the next five commands in the t-th training record.
        q = obs[pos : pos + t, 5]
        stacked = np.concatenate(
            (np.tile(np.asarray(meta["home"], np.float32), (5, 1)), q, np.tile(q[-1], (5, 1)))
        )
        np.testing.assert_array_equal(
            np.stack([stacked[j : j + 10] for j in range(t + 1)]), obs[pos : pos + t + 1]
        )
        sums.append(np.pad(q, ((0, 400 - len(q)), (0, 0)), mode="edge"))
        keys.append(int(bank["prototype"][g]))
        sizes.append(t)
        pos += t + 1
    sums = np.array(sums)
    assert pos == meta["rows"]
    classes = np.array(sorted(set(keys)), dtype=np.int32)
    prior = np.stack([sums[np.array(keys) == key].astype(float).mean(0) for key in classes]).astype("float32")
    assert prior.shape == (len(classes), 400, 14)
    assert set(bank["train_ids"][classes]) == set(meta["goals"])
    assert np.all(prior >= np.array(meta["low"]) - 1e-6) and np.all(prior <= np.array(meta["high"]) + 1e-6)
    # The same reference is subtracted from 1) prior command histories,
    # 2) policy regression targets and 3) training-only predictor commands.
    commands = []
    target = []
    for i, h in enumerate(keys):
        a = prior[np.flatnonzero(classes == h)[0]]
        n = sizes[i]
        y = sums[i, :n] - a[:n]
        target.append(y)
        pad = np.concatenate([np.zeros((5, 14), dtype=np.float32), y, np.tile(y[-1], (5, 1))])
        commands.extend([pad[j : j + 10] for j in range(n + 1)])
        np.testing.assert_allclose(y + a[:n], sums[i, :n], atol=3e-7, rtol=0)
    commands = np.array(commands)
    v = np.vstack(target)
    window = np.unique(train["index"][:, None] + 5 * np.arange(7))
    delta = commands[window, 5:] - commands[window, 4:5]
    assert np.isfinite(v).all()
    payload = dict(
        commands=commands,
        mean=v.astype(float).mean(0).astype("float32"),
        std=v.astype(float).std(0).astype("float32").clip(0.01),
        delta_std=delta.astype(float).std((0, 1)).astype("float32").clip(0.005),
        low=v.min(0),
        high=v.max(0),
        home=np.zeros(14, dtype=np.float32),
    )
    desc = dict(
        method="template mean by raw time, terminal hold, unwarped",
        original=meta["data_sha256"],
        goals=meta["goal_sha256"],
        counts=[keys.count(k) for k in classes],
        size=400,
        step=5,
        demos=meta["train_ids"],
        task=task,
    )
    return (
        meta,
        dict(**{k: v for k, v in train.items() if k not in payload}, **payload),
        dict(classes=classes, prior=prior),
        desc,
    )


def build(task, check=False):
    import shutil

    dest = GUIDE / task / "data"
    m, z, anchor, record = load(task)
    if not check and not (dest / "data.json").exists():
        dest.mkdir(exist_ok=True, parents=True)
        for name, item in [("train", z), ("prior", anchor)]:
            np.savez_compressed(dest / (name + ".npz"), **item)
        shutil.copyfile(RT / task / "data/goals.npz", dest / "goals.npz")
        (dest / "prior.json").write_text(
            json.dumps(dict(**record, sha=hs(dest / "prior.npz")), indent=2) + "\n"
        )
        cfg = m.copy()
        cfg.update({k: z[k].tolist() for k in ["mean", "std", "delta_std", "low", "high", "home"]})
        cfg.update(data_sha256=hs(dest / "train.npz"), guide=hs(dest / "prior.json"))
        (dest / "data.json").write_text(json.dumps(cfg, indent=2) + "\n")
    cfg = json.loads((dest / "data.json").read_text())
    assert cfg["guide"] == hs(dest / "prior.json")
    assert json.loads((dest / "prior.json").read_text()) == dict(**record, sha=hs(dest / "prior.npz"))
    assert cfg["data_sha256"] == hs(dest / "train.npz")
    assert cfg["goal_sha256"] == hs(dest / "goals.npz") == m["goal_sha256"]
    for k in ["mean", "std", "delta_std", "low", "high", "home"]:
        np.testing.assert_array_equal(cfg[k], z[k])
    for name, item in [("train", z), ("prior", anchor)]:
        with np.load(dest / (name + ".npz")) as src:
            assert set(item) == set(src.files)
            for k, array in item.items():
                np.testing.assert_array_equal(array, src[k])
    print("Verified training-only guide", task, record["counts"], cfg["guide"], flush=True)
    return cfg


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task")
    p.add_argument("--check", action="store_true")
    opt = p.parse_args()
    build(opt.task, opt.check)
