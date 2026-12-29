"""Numerical RoboTwin checks independent of Torch, SAPIEN and the rendering adapter."""

from __future__ import annotations
import argparse
from scene_ids import scene_ids
import hashlib
import json
import math
import numpy as np
from metrics import stats, flat, table, OUT
from check_push import P1, SEEDS, read, write, digest

RT = P1 / "robotwin"
FIELDS = ["success", "contact", "grip", "contact_closed", "grasp", "sustained", "max_lift", "max_grasp_lift"]
FIXED = {
    "test": (100000, 50),
    "dev": (200000, 8),
    "held": (0, 10),
    "approach": (0, 10),
    "pinch": (0, 10),
    "fixture": (300000, 1),
}


def sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def check_scene(task, side, state, command):
    # Second implementation of the original check_success predicate and intermediate criteria.
    height = state[:, 2]
    touch = state[:, 10] > 0
    shut = command[:, [6, 13]] < 0.2
    if task == "adjust_bottle":
        assert side in [0, 1]
        signed = state[:, 7] * (1 if side else -1)
        solved = (signed > 0.15) & (state[:, 9] > 0.9)
        closed = shut[:, side]
    else:
        assert task == "grab_roller" and side == -1
        closed = shut.all(1)
        solved = closed & (height > 0.8)
    assert not solved[:-1].any()
    np.testing.assert_array_equal(state[:, 11], solved)
    dh = height - height[0]
    lifted = closed & touch & (dh >= 0.02)
    length = 0
    for hit in lifted:
        length = length + 1 if hit else 0
        if length >= 3:
            break
    return dict(
        success=bool(solved[-1]),
        contact=bool(touch.any()),
        grip=bool(closed.any()),
        contact_closed=bool((touch & closed).any()),
        grasp=bool(lifted.any()),
        sustained=length >= 3,
        grasp_steps=int(lifted.sum()),
        max_lift=float(dh.max()),
        max_grasp_lift=float(dh[touch & closed].max(initial=0.0)),
    )


def validate_data(task):
    b = RT / task / "data"
    data = read(b / "data.json")
    assert data["available"] == 40 and data["step"] == 5 and data["frames"] == 8
    assert digest(b / "train.npz") == data["data_sha256"] and digest(b / "goals.npz") == data["goal_sha256"]
    good = [x["index"] for x in data["episodes"] if x["success"]]
    assert good == data["train_ids"] and data["success"] == len(good)
    assert set(good) <= set(range(40)) and set(data["goals"]) <= set(good)
    bank = dict(np.load(b / "goals.npz"))
    np.testing.assert_array_equal(bank["train_ids"], good)
    with np.load(b / "train.npz") as z:
        windows = z["index"]
        cmd = z["commands"]
        assert np.isfinite(cmd).all()
        n = 0
        references = []
        ids = []
        for i in good:
            e = data["episodes"][i]
            t = e["steps"]
            np.testing.assert_array_equal(cmd[n, :5], np.tile(data["home"], (5, 1)))
            np.testing.assert_array_equal(cmd[n : n + t, 1:10], cmd[n + 1 : n + t + 1, :9])
            ids.extend(range(n, n + t + 1 - 35))
            references.append(n + t)
            n += t + 1
        np.testing.assert_array_equal(windows, ids)
        np.testing.assert_array_equal(z["goal"], np.asarray(references)[bank["prototype"][z["group"]]])
        assert len(windows) == data["windows"] and len(cmd) == data["rows"] == n
    seeds = [e["seed"] for e in data["episodes"]]
    assert not set(seeds) & set(range(100000, 100050))
    return data, bank


def validate_fit(path, data, training_seed, group):
    meta = read(path / "fit.json")
    assert meta["group"] == group and meta["seed"] == training_seed
    assert (
        meta["task"] == data["task"]
        and meta["data_sha256"] == data["data_sha256"]
        and meta["goal_sha256"] == data["goal_sha256"]
    )
    assert meta["frames"] == 8 and meta["chunk"] == 5 and meta["size"] == data["size"]
    assert (
        digest(path / "weights.pt") == meta["weights"]
        and digest(path / "config.yaml") == meta["model_config"]
    )
    assert digest(path / "actor.pt") == meta["export"]["actor_sha256"]
    assert meta["export"]["max_error"] < 0.00025 and meta["export"]["n_debug"] == 10
    assert meta["export"]["modules"] == ["encoder", "projector", "action_encoder", "core", "actor", "codec"]
    assert meta["prediction_weight"] == int(group == "D") and meta["sigreg_weight"] == 0.015
    assert meta["sadl_weight"] == 0.0 and meta["local_weight"] == 0.1 and meta["goal_weight"] == 0.05
    for a in meta["audits"]:
        for k, v in a["gradients"].items():
            assert np.isfinite(v) and ((v > 0) == (k not in ("pred_proj", "predictor") or group == "D"))
    n, b = meta["steps"], meta["batch"]
    rng = np.random.default_rng(training_seed)
    ix = np.concatenate(
        [rng.permutation(data["windows"]) for _ in range(math.ceil(n * b / data["windows"]))]
    )[: n * b].reshape(n, b)
    assert sha(ix) == meta["order"]
    assert digest(path / "metrics.jsonl") == meta["metrics"]
    rows = [json.loads(x) for x in (path / "metrics.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows] == sorted(set([1, *range(50, n, 50), n]))
    for r in rows:
        assert np.isfinite(list(r.values())).all()
        loss = (
            meta["prediction_weight"] * r["forward"]
            + 0.1 * r["local"]
            + 0.05 * r["goal"]
            + 0.015 * r["sigreg"]
        )
        assert abs(r["loss"] - loss) < 1e-5
    return meta


def trial(path, split, index, meta, data, bank):
    fp = path / "runs" / split / f"{index:03d}.npz"
    m = read(fp.with_suffix(".json"))
    assert m["split"] == split and m["index"] == index and m["actor_sha256"] == meta["export"]["actor_sha256"]
    assert m["task"] == meta["task"] and m["group"] == meta["group"] and m["training_seed"] == meta["seed"]
    assert digest(fp) == m["trace"] and m["predictor_calls"] == 0
    assert (
        m["feedback_interval"] == 5
        and m["goal_id"] in data["goals"]
        and m["nearest_train_id"] in data["train_ids"]
    )
    assert m["seed"] not in [e["seed"] for e in data["episodes"]]
    if split == "fixture":
        assert m["seed"] == FIXED[split][0] + index
    if split in ("dev", "test"):
        scene = scene_ids(meta["task"], split)[index]
        assert all(m[k] == v for k, v in scene.items())
    if split not in ("approach", "pinch"):
        assert m["start"] == 0
    assert m["limit"] == (15 if split == "fixture" else 400)
    assert m["commands"] + m["start"] <= m["limit"] and (
        m["success"] or m["commands"] + m["start"] == m["limit"]
    )
    p = int(np.where(bank["train_ids"] == m["goal_id"])[0][0])
    assert sha(bank["goals"][p]) == m["goal_sha256"]
    assert m["goal_matches"] == (data["classes"][p] == f"{m['model']}_{m['side']}")
    with np.load(fp) as z:
        actions = z["actions"]
        states = z["states"]
        commands = z["commands"]
        plan = z["blocks"]
        history = z["history"]
        n = m["commands"]
        calls = m["decisions"]
        assert states.shape == (n + 1, 12) and commands.shape == (n + 1, 14) and actions.shape == (n, 14)
        assert calls == (n + 4) // 5 and plan.shape == history.shape == (calls, 5, 14)
        assert np.isfinite(states).all() and np.isfinite(commands).all() and np.isfinite(plan).all()
        assert z["views"].shape == (calls, data["size"], data["size"], 3)
        assert sha(z["first"]) == m["initial_view_sha256"] and sha(states[0]) == m["initial_state_sha256"]
        assert (plan >= np.asarray(data["low"]) - 1e-6).all() and (
            plan <= np.asarray(data["high"]) + 1e-6
        ).all()
        if not m["start"]:
            np.testing.assert_array_equal(history[0], np.tile(data["home"], (5, 1)))
        np.testing.assert_array_equal(history[1:], plan[:-1])
        np.testing.assert_array_equal(plan.reshape(-1, 14)[:n], actions)
        values = check_scene(meta["task"], m["side"], states, commands)
        for k, v in values.items():
            assert abs(v - m[k]) < 1e-8, (k, v, m[k])
    return m


def check(task, exp, split, seeds=SEEDS, groups="BD", audit=True, total=None):
    src = RT / task
    data, bank = validate_data(task)
    if split == "test" and exp == "clean":
        lock = read(src / "selection.json")
        assert lock["test_scenes"] == digest(src / "scenes/test.json")
        assert not ({x["seed"] for x in scene_ids(task, split)} & set(lock["development_envs"]))
    fixed = {}
    pairs = {}
    n = total or FIXED[split][1]
    rows = []
    for seed in seeds:
        for group in groups:
            folder = src / exp / str(seed) / group
            fit = validate_fit(folder, data, seed, group)
            settings = read(folder / "settings.json")
            if split == "test" and exp == "clean":
                assert all(lock[k] == fit[k] for k in ("batch", "steps", "kind"))
            assert all(fit[k] == v for k, v in settings.items())
            for key in settings:
                if key in ["group", "prediction_weight"]:
                    continue
                tag = (key, seed if key in ["init", "order", "seed"] else None)
                assert fixed.setdefault(tag, settings[key]) == settings[key], tag
            first = len(rows)
            for j in range(n):
                outcome = trial(folder, split, j, fit, data, bank)
                for k in [
                    "seed",
                    "start",
                    "model",
                    "side",
                    "goal_id",
                    "goal_sha256",
                    "nearest_train_id",
                    "initial_state_sha256",
                    "initial_view_sha256",
                ]:
                    assert pairs.setdefault((k, j), outcome[k]) == outcome[k], (k, j, seed, group)
                rows.append(outcome)
            if audit:
                check = read(folder / f"audit_{split}.json")
                assert check["actor_sha256"] == fit["export"]["actor_sha256"] and check["episodes"] == n
                assert check["camera_decisions"] == sum(r["decisions"] for r in rows[first:])
                assert check["actor_max_error"] <= 1e-5 and check["physics"]
                for trial_meta in check["physics"]:
                    row = rows[first + trial_meta["index"]]
                    assert trial_meta["trace"] == row["trace"] and trial_meta["max_error"] == 0.0
    clusters = np.arange(n)
    result = {}
    compact = []
    for f in FIELDS:
        a = {
            g: np.array([[r[f] for r in rows if r["group"] == g and r["training_seed"] == s] for s in seeds])
            for g in groups
        }
        if f.startswith("max_"):
            result[f] = {
                g: dict(cm=float(t.mean() * 100), by_seed=(t.mean(1) * 100).tolist()) for g, t in a.items()
            }
            continue
        info = stats(a, clusters, seeds)
        any_hit = (np.stack(list(a.values()), 0) > 0).any((0, 1))
        if not any_hit.any():
            info["upper_any_scene_95"] = 1 - 0.05 ** (1 / n)
        result[f] = info
        for k in ["rates", "effects"]:
            compact += flat(f, k, info[k], seeds, n, n)
    record = dict(
        task=task,
        exp=exp,
        split=split,
        n=n,
        seeds=list(seeds),
        training_success=data["success"],
        windows=data["windows"],
        eligible=40,
        metrics=result,
        goal_matches=sum(r["goal_matches"] for r in rows[:n]),
        decisions=sum(r["decisions"] for r in rows),
        actions=sum(r["commands"] for r in rows),
        actor_replay=audit,
        raw_trials=len(rows),
        pairing=True,
        scene_seeds=[r["seed"] for r in rows[:n]],
        rejected=len(read(src / "scenes" / (split + ".json"))["rejected"])
        if split in ("dev", "test")
        else None,
    )
    root = f"robotwin/{task}_{exp}_{split}"
    write(OUT / (root + ".json"), record)
    table(root + "_raw.csv", rows)
    table(root + "_effects.csv", compact)
    print(
        "RT",
        task,
        exp,
        split,
        n,
        "matched settings and starts",
        len(rows),
        "success",
        {k: v["hits"] for k, v in result["success"]["rates"].items()},
    )
    return record, rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task")
    p.add_argument("exp")
    p.add_argument("split")
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--groups", default="BD")
    p.add_argument("--no-audit", action="store_true")
    p.add_argument("--n", type=int)
    a = p.parse_args()
    check(a.task, a.exp, a.split, a.seeds, a.groups, not a.no_audit, a.n)
