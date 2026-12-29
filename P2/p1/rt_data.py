"""RoboTwin training data. All estimates and target templates use clean demonstrations 0..39."""

from pathlib import Path
import json
import hashlib
import numpy as np
import cv2

BASE = Path(__file__).resolve().parents[1]
ROBOT = BASE / "robot"
RESULTS = BASE / "results/p1/robotwin"
SIZE = 112
DIM = 14
SKIP = 5
NOBS = 8
TRAIN_IDS = range(40)
HOLD_IDS = range(40, 50)
TASKS = ("adjust_bottle", "grab_roller")
cv2.setNumThreads(1)


def digest(file):
    h = hashlib.sha256()
    with file.open("rb") as f:
        for a in iter(lambda: f.read(4 << 20), b""):
            h.update(a)
    return h.hexdigest()


def sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def write(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def resize(x):
    assert x.shape == (240, 320, 3) and x.dtype == np.uint8
    return cv2.resize(x, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def scene_key(x):
    """Translation normalized head-camera thumbnail for retrieving a train-only example goal.
    Used once at reset. The controller never sees the lookup or its identity labels.
    """
    assert x.shape == (240, 320, 3) and x.dtype == np.uint8
    # Remove static edges of the table and robot. Center the remaining foreground.
    color = x.astype(np.float32)
    diff = (235 - color).clip(0, 255)
    diff[:22] = 0
    diff[:, :32] = 0
    diff[:, 288:] = 0
    fg = diff.max(-1) > 65
    p = np.argwhere(fg)
    if len(p):
        y, x = p.mean(0)
        # Align the long principal axis, retaining left/right orientation.
        _, vectors = np.linalg.eigh(np.cov(p[:, ::-1].T))
        axis = vectors[:, -1]
        if axis[0] < 0:
            axis = -axis
        angle = np.rad2deg(np.arctan2(axis[1], axis[0]))
        mat = cv2.getRotationMatrix2D((float(x), float(y)), float(angle), 1.0)
        mat[:, 2] += np.array([160 - x, 120 - y])
        diff = cv2.warpAffine(diff, mat, (320, 240), flags=cv2.INTER_NEAREST)
    vec = cv2.resize(diff, (80, 60), interpolation=cv2.INTER_AREA).ravel()
    return vec / max(np.linalg.norm(vec), 1e-6)


def get_example(bank, rgb0):
    k = scene_key(rgb0)
    hits = bank["keys"] @ k
    i = int(hits.argmax())
    return int(bank["prototype"][i]), int(bank["train_ids"][i]), float(hits[i])


def expert_path(task, i):
    return ROBOT / "expert" / task / f"{i:03}.npz"


def load_expert(task, i):
    with np.load(expert_path(task, i), allow_pickle=False) as d:
        result = dict(d)
    meta = json.loads(result["meta"].item())
    assert meta["index"] == i and meta["task"] == task and meta["steps"] == len(result["actions"])
    assert np.array_equal(result["ticks"], np.arange(meta["steps"] + 1))
    assert bool(result["states"][-1, -1]) == meta["success"] and not result["states"][:-1, -1].any()
    return result, meta


def make(task, limit=40):
    assert task in TASKS and 1 <= limit <= 40
    dest = RESULTS / task / ("data" if limit == 40 else "small")
    dest.mkdir(exist_ok=True, parents=True)
    frames, commands, all_actions, labels, keys, ids = [], [], [], [], [], []
    episodes = []
    n = 0
    # A training window consists of positions t, t+5,...,t+35. Targets use all
    # seven complete chunks. Bootstrap history is the actual home command.
    indices = []
    goal_indices = []
    group_ids = []
    home = None
    for i in range(limit):
        d, m = load_expert(task, i)
        entry = dict(**m, file_sha256=digest(expert_path(task, i)))
        episodes.append(entry)
        if not m["success"]:
            continue
        if home is None:
            home = d["commands"][0]
        np.testing.assert_array_equal(d["commands"][0], home)
        a = d["actions"].astype("float32")
        assert a.shape == (m["steps"], DIM)
        u = np.concatenate((np.repeat(home[None], 5, 0), a), axis=0)
        assert np.isfinite(u).all()
        t = len(a)
        label = f"{m['model']}_{m['side']}"
        labels.append(label)
        ids.append(i)
        keys.append(scene_key(d["rgb"][0]))
        frames.extend([resize(img) for img in d["rgb"]])
        # entries indexed by chunk start, padded at the end only for the unused final forward target
        commands.extend(
            np.lib.stride_tricks.sliding_window_view(np.pad(u, ((0, 5), (0, 0)), mode="edge"), (10, DIM))[
                :, 0
            ]
        )
        all_actions.append(a)
        for j in range(t + 1 - 35):
            indices.append(j + n)
            group_ids.append(len(ids) - 1)
        goal_indices.append(n + t)
        assert t > 35
        n += t + 1
        assert n == len(commands) == len(frames)
    episodes_ok = len(ids)
    assert episodes_ok > 1
    prototype = np.array([labels.index(label) for label in labels], np.int32)
    bank = dict(
        keys=np.asarray(keys, np.float32),
        prototype=prototype,
        train_ids=np.array(ids, np.int32),
        goals=np.asarray(frames, np.uint8)[goal_indices],
    )
    X = bank["keys"] @ bank["keys"].T
    np.fill_diagonal(X, -np.inf)
    matches = prototype == prototype[X.argmax(-1)]
    np.savez_compressed(dest / "goals.npz", **bank)
    cmd = np.asarray(commands, np.float32)
    rgb = np.asarray(frames, np.uint8)
    idx = np.asarray(indices, dtype=np.int64)
    group_ids = np.asarray(group_ids, dtype=np.int64)
    acts = np.concatenate(all_actions)
    mean = acts.mean(0, dtype=np.float64).astype(np.float32)
    std = acts.std(0, dtype=np.float64).astype(np.float32).clip(0.01)
    # Residual target scales estimated over valid t..t+4 chunks only.
    all_idx = np.unique((idx[:, None] + 5 * np.arange(7)).ravel())
    residual = cmd[all_idx, 5:] - cmd[all_idx, 4:5]
    delta_std = residual.std((0, 1), dtype=np.float64).astype(np.float32).clip(0.005)
    y = cmd[:, 5:] - cmd[:, 4:5]
    goal = np.asarray(goal_indices, dtype=np.int64)[prototype[group_ids]]
    assert np.isfinite(y).all() and cmd.shape == (len(rgb), 10, 14)
    payload = dict(mean=mean, std=std, delta_std=delta_std, low=acts.min(0), high=acts.max(0), home=home)
    np.savez_compressed(
        dest / "train.npz", rgb=rgb, index=idx, group=group_ids, goal=goal, commands=cmd, **payload
    )
    stats = dict(
        task=task,
        rows=len(rgb),
        windows=len(idx),
        train_ids=ids,
        available=limit,
        success=episodes_ok,
        classes=labels,
        prototype=prototype.tolist(),
        loo_template_matches=int(matches.sum()),
        goals=[ids[k] for k in np.unique(prototype)],
        goal_sha256=digest(dest / "goals.npz"),
        data_sha256=digest(dest / "train.npz"),
        episodes=episodes,
        step=SKIP,
        frames=NOBS,
        size=SIZE,
        **{k: v.tolist() for k, v in payload.items()},
    )
    write(dest / "data.json", stats)
    print(
        task,
        dict(
            rows=len(rgb),
            examples=len(ids),
            windows=len(idx),
            goal_ids=stats["goals"],
            correct_templates=stats["loo_template_matches"],
        ),
        flush=True,
    )
    return stats


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("task", choices=TASKS)
    p.add_argument("--limit", type=int, default=40)
    a = p.parse_args()
    make(a.task, a.limit)
