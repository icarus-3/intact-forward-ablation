"""Prepare nested teacher-only S1..S5. Keep the same 40-image lookup for all sizes."""

from pathlib import Path
import argparse, json, tempfile
import numpy as np
from common import P1, TASK, sha, harray, write, read, data_path, S1
from population import SIZES, SOURCE, prefix
from rt_data import scene_key, resize


def save_npz(path, **kwargs):
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as fp:
        np.savez_compressed(fp, **kwargs)
    tmp.replace(path)


def validate_record(r, d):
    assert int(d["seed"]) == r["seed"] and int(d["model"]) == r["model"]
    n = r["steps"]
    states, actual, c, a = d["states"], d["actual"], d["commands"], d["actions"]
    assert len(states) == len(actual) == len(c) == len(a) + 1 == n + 1
    assert states.shape == (n + 1, 12) and a.shape == (n, 14)
    assert (
        np.isfinite([*states]).all()
        and np.isfinite(a).all()
        and np.isfinite(c).all()
        and np.isfinite(actual).all()
    )
    native = (states[:, 2] > 0.8) & (c[:, 6] < 0.2) & (c[:, 13] < 0.2)
    np.testing.assert_array_equal(native, states[:, -1].astype(bool))
    assert native[-1] and not native[:-1].any() and states[-1, 10] > 0
    links = json.loads(d["links"].item())
    assert len(links) == n + 1 and all(any(k.startswith(side) for k in links[-1]) for side in ("fl_", "fr_"))
    assert np.abs(a[:-1] - c[1:-1]).max() <= 0.0002
    assert harray(d["first"]) == r["rgb0_sha"]
    assert n > 35 and r["phase"]["pre"] < r["phase"]["close"] < r["phase"]["lift"] < n
    return a


def command_windows(a, hist):
    assert hist.shape == (5, 14) and a.shape[1] == 14
    u = np.concatenate((hist, a))
    return np.lib.stride_tricks.sliding_window_view(np.pad(u, ((0, 5), (0, 0)), mode="edge"), (10, 14))[:, 0]


def statistics(acts, cmd, idx):
    mean = acts.mean(0, dtype=np.float64).astype("f4")
    std = acts.std(0, dtype=np.float64).astype("f4").clip(0.01)
    ix = np.unique((idx[:, None] + np.arange(7) * 5).ravel())
    r = cmd[ix, 5:] - cmd[ix, 4:5]
    return dict(
        mean=mean,
        std=std,
        low=acts.min(0),
        high=acts.max(0),
        delta_std=r.std((0, 1), dtype=np.float64).astype("f4").clip(0.005),
    )


def pack(n):
    rows, attempts = prefix(n)
    ids = [r["seed"] for r in rows]
    name = "ik_s" + str(1 + SIZES.index(n))
    dest = data_path(name)
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "data.json").exists():
        meta = read(dest / "data.json")
        assert ids == meta["train_ids"] and [r["sha256"] for r in rows] == meta["digests"]
        assert (
            sha(dest / "train.npz") == meta["data_sha256"] and sha(dest / "goals.npz") == meta["goal_sha256"]
        )
        print("Already prepared", name)
        return
    assert len(set(ids)) == n and ids == sorted(ids)
    forbidden = set()
    for split in ["test", "dev"]:
        plan = read(P1 / TASK / "scenes" / f"{split}.json")
        forbidden |= {x["seed"] for x in plan["accepted"] + plan["rejected"]}
    forbidden |= {x["seed"] for x in read(S1 / "data.json")["episodes"]}
    assert not forbidden.intersection(ids)
    labels = [str(r["model"]) + "_-1" for r in rows]
    proto = np.array([labels.index(label) for label in labels], np.int32)
    assert len(set(labels[:40])) == 2 and max(proto) < 40
    t = np.array([r["steps"] for r in rows], np.int64)
    end = np.cumsum(t + 1) - 1
    start = end - t
    index = np.concatenate([np.arange(s, e - 34) for s, e in zip(start, end, strict=True)])
    group = np.repeat(np.arange(n), t - 34)
    goal = end[proto[group]]
    home = np.array(read(S1 / "data.json")["home"], "f4")
    cmd = np.empty((end[-1] + 1, 10, 14), "f4")
    actions = []
    keys = []
    with tempfile.TemporaryDirectory(prefix="build-", dir=dest) as tmp:
        rgb = np.memmap(Path(tmp) / "raw", np.uint8, "w+", shape=(end[-1] + 1, 112, 112, 3))
        for j, r in enumerate(rows):
            with np.load(SOURCE / f"{r['seed']:06d}.npz") as d:
                a = validate_record(r, d)
                actions.append(a)
                np.testing.assert_array_equal(d["commands"][0], home)
                frames = d["rgb"]
                assert frames.shape == (len(a) + 1, 112, 112, 3) and frames.dtype == np.uint8
                np.testing.assert_array_equal(frames[0], resize(d["first"]))
                rg = slice(start[j], end[j] + 1)
                cmd[rg] = command_windows(a, np.tile(home, (5, 1)))
                rgb[rg] = frames
                if j < 40:
                    keys.append(scene_key(d["first"]))
            if j % 100 == 99:
                print("PACK", j + 1, n, flush=True)
        rgb.flush()
        bank = dict(
            keys=np.array(keys, np.float32),
            prototype=proto[:40],
            train_ids=np.array(ids[:40], np.int32),
            goals=np.asarray(rgb[end[:40]]),
        )
        save_npz(dest / "goals.npz", **bank)
        X = bank["keys"] @ bank["keys"].T
        np.fill_diagonal(X, -np.inf)
        matches = proto[:40] == proto[X.argmax(1)]
        stats = statistics(np.concatenate(actions), cmd, index)
        goal_hash = sha(dest / "goals.npz")
        if n > 40 and (data_path("ik_s1") / "data.json").is_file():
            s = read(data_path("ik_s1") / "data.json")
            assert s["train_ids"] == ids[:40] and s["goal_sha256"] == goal_hash
        save_npz(
            dest / "train.npz", rgb=rgb, index=index, group=group, goal=goal, commands=cmd, home=home, **stats
        )
        meta = dict(
            task=TASK,
            source="dual-arm IK, RoboTwin demo_clean, fresh training seeds",
            available=n,
            success=n,
            attempts=len(attempts),
            train_ids=ids,
            digests=[r["sha256"] for r in rows],
            classes=labels,
            prototype=proto.tolist(),
            template_train_ids=ids[:40],
            loo_template_matches=int(matches.sum()),
            goals=[ids[i] for i in np.unique(proto)],
            goal_sha256=goal_hash,
            data_sha256=sha(dest / "train.npz"),
            rows=len(rgb),
            windows=len(index),
            size=112,
            step=5,
            frames=8,
            home=home.tolist(),
            rejected=[dict(seed=r["seed"], reason=r["exclude"]) for r in attempts if r["exclude"]],
            **{k: v.tolist() for k, v in stats.items()},
        )
        write(dest / "data.json", meta)
        del rgb
    print("PACKED", name, n, len(index), goal_hash, meta["data_sha256"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("n", type=int, nargs="+", choices=SIZES)
    for n in p.parse_args().n:
        pack(n)
