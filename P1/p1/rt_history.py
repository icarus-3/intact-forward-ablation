"""Reconstruct all demonstration labels, data membership, and windowed commands without RoboTwin."""

import json
import numpy as np
from rt_tables import RT, check_scene, validate_data
from check_push import read, write, digest, ROOT
from metrics import OUT, table


def overlap(src, dst):
    x = np.arange(dst) * src / dst
    y = np.arange(src)
    return (
        np.maximum(np.minimum(x[:, None] + src / dst, y[None, :] + 1) - np.maximum(x[:, None], y[None, :]), 0)
        * dst
        / src
    )


def resize(raw):
    u = overlap(240, 112)
    v = overlap(320, 112)
    rgb = (u @ raw.astype(float).transpose(0, 3, 1, 2) @ v.T).transpose(0, 2, 3, 1)
    return rgb


def check_demo(task, parent):
    meta, goals = validate_data(task)
    keys = goals["keys"].copy()
    scores = keys @ keys.T
    np.fill_diagonal(scores, -np.inf)
    matches = (goals["prototype"][scores.argmax(-1)] == goals["prototype"]).sum()
    assert matches == meta["loo_template_matches"]
    data = dict(np.load(RT / task / "data/train.npz"))
    j = 0
    rows = []
    all_actions = []
    maxdiff = 0
    for i in range(50):
        path = parent / task / f"{i:03}.npz"
        d = dict(np.load(path))
        rec = json.loads(d["meta"].item())
        assert rec["index"] == i and rec["task"] == task
        n = rec["steps"]
        assert len(d["states"]) == len(d["commands"]) == len(d["actual"]) == len(d["rgb"]) == n + 1
        assert len(d["actions"]) == n and np.isfinite(d["states"]).all()
        np.testing.assert_array_equal(d["ticks"], np.arange(n + 1))
        # In successful scenes env.take_action can stop partway through the final command.
        # Official TOPP interpolation can leave a nonzero final-joint error. Verify the
        # recorded diagnostic and treat it separately from exact command membership.
        gap = np.abs(d["actions"][:-1] - d["commands"][1:-1])
        assert np.isfinite(gap).all()
        np.testing.assert_allclose(gap.mean(), rec["action_mae"], rtol=1e-5, atol=1e-8)
        np.testing.assert_allclose(gap[:, [6, 13]], 0, atol=1e-6)
        outcome = check_scene(task, rec["side"], d["states"], d["commands"])
        assert rec["success"] == outcome["success"]
        assert abs(rec["lift"] - outcome["max_lift"]) < 0.000002
        used = i in meta["train_ids"]
        assert used == (i < 40 and rec["success"])
        row = dict(
            task=task,
            index=i,
            seed=rec["seed"],
            split="train" if used else ("unsuccessful" if i < 40 else "diagnostic"),
            model=rec["model"],
            side=rec["side"],
            steps=n,
            original=rec["original"],
            replay=digest(path),
            topp_max=float(gap.max()),
            topp_mae=float(gap.mean()),
            **outcome,
        )
        rows.append(row)
        if i < 40:
            assert meta["episodes"][i] == dict(**rec, file_sha256=row["replay"])
        if not used:
            continue
        rgb = resize(d["rgb"])
        ref = data["rgb"][j : j + n + 1]
        error = np.abs(rgb - ref).max()
        assert error < 1.001, (i, error)
        maxdiff = max(maxdiff, error)
        k = meta["train_ids"].index(i)
        np.testing.assert_array_equal(goals["goals"][k], ref[-1])
        np.testing.assert_array_equal(d["commands"][0], meta["home"])
        cat = np.vstack([np.tile(d["commands"][0], (5, 1)), d["actions"], np.tile(d["actions"][-1], (5, 1))])
        reference = np.stack([cat[t : t + 10] for t in range(n + 1)])
        np.testing.assert_array_equal(reference, data["commands"][j : j + n + 1])
        assert (data["group"][(data["index"] >= j) & (data["index"] <= j + n)] == k).all()
        all_actions.append(d["actions"])
        j += n + 1
    assert len(set(r["seed"] for r in rows)) == 50
    assert not any(100000 <= r["seed"] < 100050 or 200000 <= r["seed"] < 200008 for r in rows)
    assert meta["rows"] == j == len(data["rgb"])
    a = np.vstack(all_actions)

    def match(k, x):
        np.testing.assert_allclose(x, meta[k], atol=1e-7, rtol=1e-6)
        np.testing.assert_allclose(x, data[k], atol=1e-7, rtol=1e-6)

    match("mean", a.astype(float).mean(0))
    match("std", a.astype(float).std(0).clip(0.01))
    match("low", a.min(0))
    match("high", a.max(0))
    c = data["commands"][np.unique(data["index"][:, None] + 5 * np.arange(7))]
    delta = c[:, 5:] - c[:, 4:5]
    match("delta_std", delta.astype(float).std((0, 1)).clip(0.005))
    summary = dict(
        task=task,
        available=50,
        used=len(all_actions),
        successful=sum(r["success"] for r in rows),
        diagnostic_success=sum(r["success"] for r in rows[40:]),
        windows=len(data["index"]),
        frames=j,
        loo_goal_matches=int(matches),
        max_area_resize_error=float(maxdiff),
        distinct_seeds=50,
        max_topp_error=max(r["topp_max"] for r in rows),
        successful_train_with_grasp=sum(r["grasp"] and r["split"] == "train" for r in rows),
    )
    print(summary, flush=True)
    return rows, summary


def run():
    path = ROOT / "robot/expert"
    if not path.is_dir():
        path = ROOT / "from-p1/robot/expert"
    a, adj = check_demo("adjust_bottle", path)
    b, roll = check_demo("grab_roller", path)
    check = read(RT / "renderer_check.json")
    assert [x["index"] for x in check] == [0, 6]
    for x in check:
        assert x["maximum_error"] == 0 and x["n_actions"] == a[x["index"]]["steps"]
        assert x["identical_rgb"] == 1 + (x["n_actions"] + 4) // 5
    table("robotwin/demonstration.csv", a + b)
    write(OUT / "robotwin/demonstration.json", dict(controls=check, adjust_bottle=adj, grab_roller=roll))


if __name__ == "__main__":
    run()
