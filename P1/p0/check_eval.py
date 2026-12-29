"""Audit the 300 starts, raw successes, search budget, planning cadence, split overlap and paired changes."""

import csv
import hashlib
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401  Register HDF5 compression filters.
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
current = "fac3cb98a635723bd88a26700f51b661a50aab52f08efca11d7f45f49a62c07d"
previous = "26a71d69b80827bea6b916c1d21a72d19c590abaf5418fba7fcd114a83292bf3"
worldsha = "39318b81ed151d8556d8540f460a63eedaed0ce4b2211ce0af9f8200e7d83bde"


def read(p):
    return json.loads(p.read_text())


def paired(a, b):
    assert len(a) == len(b) and all(
        (x["seed"], x["episode"], x["start"]) == (y["seed"], y["episode"], y["start"]) for x, y in zip(a, b)
    )
    c = Counter((x["success"], y["success"]) for x, y in zip(a, b))
    gains, losses = c[0, 1], c[1, 0]
    return dict(
        gain=gains,
        loss=losses,
        both=c[1, 1],
        neither=c[0, 0],
        n=len(a),
        delta_pp=100 * (gains - losses) / len(a),
    )


def distances(states, goal):
    pos = np.linalg.norm(states[..., :4] - goal[..., :4], axis=-1)
    angle = np.abs(states[..., 4] - goal[..., 4])
    angle = np.minimum(angle, 2 * np.pi - angle)
    return pos, angle


def check(name):
    folder = Path("results") / name
    train = Path("runs") / name
    ref = name == "reference"
    ckpt = Path("hf/checkpoints/intact/single_task/seed3072/pusht") if ref else train / "exports/pusht"
    src = Path("hf/datasets/pusht_expert_train.h5")
    with h5py.File(src, "r") as ds:
        lengths = ds["ep_len"][:].astype(np.int64)
        offsets = ds["ep_offset"][:].astype(np.int64)
        st = ds["state"][:]
        commands = ds["action"][:]
        assert np.array_equal(ds["episode_idx"][:], np.repeat(np.arange(len(lengths)), lengths))
    startposes = st[offsets, :5]
    groups, ids = np.unique(startposes, axis=0, return_inverse=True)
    ids = ids.reshape(-1)
    train_names = range(len(lengths))
    test_episodes = set()
    if Path("grouped/episodes.json").exists():
        m = read(Path("grouped/episodes.json"))
        test_episodes = set(m["splits"]["test"])
        if name.endswith("-grouped"):
            train_names = m["splits"]["train"]
    windows = np.maximum(0, lengths[list(train_names)] - 39)
    bases = np.cumsum(windows) - windows
    lookup = {int(ep): (int(b), int(n)) for ep, b, n in zip(train_names, bases, windows)}
    exposure = None
    if not ref:
        tr = np.load(train / "splits/pusht_train.npy")
        exposure = np.zeros(windows.sum(), dtype=bool)
        exposure[tr] = True
        assert len(tr) == exposure.sum()

    def exposed(e, t):
        if exposure is None:
            return None, None, None
        if e not in lookup:
            return 0, 0, 0
        first, n = lookup[e]

        def present(a):
            return 0 <= a < n and bool(exposure[first + a])

        # In a clip starting at a the samples are a,a+5,...,a+35. Goal intent uses the final sample.
        # The pair (t,t+25) appears as a supervised pair iff a=t-10 is in the training split.
        return (
            int(exposure[first : first + n].any()),
            int(any(present(t - k) for k in (0, 5, 10))),
            int(present(t - 10)),
        )

    summaries = {}
    rows = {}
    for path in sorted(folder.glob("*.json")):
        tag = path.stem
        if tag in ("training", "audit", "sample", "case_summary", "latency"):
            continue
        d = read(path)
        if not isinstance(d, dict) or "seeds" not in d:
            continue
        expected_ckpt = ckpt
        if tag.startswith("step"):
            expected_ckpt = train / "snapshots" / tag / "pusht"
            snap = read(folder / "snapshots.json")[tag]
            assert (
                hashlib.sha256((expected_ckpt / "weights_epoch_1.pt").read_bytes()).hexdigest()
                == snap["sha256"]
            )
        assert Path(d["checkpoint"]).resolve() == expected_ckpt.resolve()
        assert [i["seed"] for i in d["seeds"]] == [0, 1, 42] and d["task"] == "pusht"
        records = []
        per_seed = []
        solver_calls = []
        costs = 0
        samples = 0
        diag = []
        reached_in_25 = 0
        for sd in d["seeds"]:
            seed = sd["seed"]
            where = folder / f"{tag}_seed{seed}"
            out = read(where / "evaluation.txt.json")
            blocks = out["receding_horizon"]
            assert (out["goal_offset_steps"], out["eval_budget"], out["horizon"], out["action_block"]) == (
                25,
                50,
                1 if tag == "short" else 5,
                5,
            )
            assert out["seed"] == seed and out["num_eval"] == sd["episodes"] == len(out["episodes"]) == 100
            assert out["solver_batch_size"] == 1 and blocks == d.get("executed_blocks", 5)
            assert out["action_history_protocol"]["target_action_visible"] is False
            assert out["history_spec"] == {"n_blocks": 1, "block_size": 5}
            assert out["process"]["world_py_sha256"] == worldsha
            assert (
                out["numerics_start"] == out["numerics_end"]
                and out["numerics_start"]["matmul_allow_tf32"] is False
            )
            shas = [v for k, v in out["imported_sources"].items() if k.endswith("/jepa.py")]
            assert shas == [previous if tag == "pre" else current], (tag, shas)
            assert Path(out["dataset_file"]).resolve() == src.resolve()
            assert (where / "cache/checkpoints/model/weights_epoch_1.pt").resolve() == (
                expected_ckpt / "weights_epoch_1.pt"
            ).resolve()
            nsolves = int(out["metrics"]["solver_timing"]["num_solves"])
            solver_calls.append(nsolves)
            trace = out["solver_trace"]
            assert trace["installed"]
            costs += trace["get_cost_calls"]
            samples += trace["candidate_sequences"]
            if d["planner"] == "direct":
                assert (
                    trace["get_cost_calls"]
                    == trace["candidate_sequences"]
                    == trace["candidate_action_steps"]
                    == 0
                )
                assert 1 <= nsolves <= math.ceil(50 / (blocks * 5))
            else:
                assert trace["get_cost_calls"] > 0 and trace["candidate_sequences"] > 0
            scores = np.asarray(out["metrics"]["episode_successes"], dtype=bool)
            assert np.array_equal(scores, [r["success"] for r in out["episodes"]])
            assert int(scores.sum()) == sd["successes"]
            per_seed.append(int(scores.sum()))
            eps = np.asarray(out["eval_episodes"])
            ts = np.asarray(out["eval_start_steps"])
            assert np.all(ts >= 0) and np.all(ts + 25 < lengths[eps])
            idx = offsets[eps] + ts
            initial = st[idx]
            goal = st[idx + 25]
            pi, ai = distances(initial, goal)
            if tag.startswith("group"):
                assert out["episode_split"] == "test" and set(eps.tolist()) <= test_episodes
            else:
                assert out["episode_split"] is None
            step_hit = [None] * len(eps)
            pos_hit = [None] * len(eps)
            if d.get("trace"):
                plans = read(where / "plans.json")
                assert len(plans) == nsolves
                assert [v["step"] for v in plans] == list(range(0, nsolves * blocks * 5, blocks * 5))
                assert all(v["horizon"] == out["horizon"] for v in plans)
                spec = read(where / "spec.json")
                assert (
                    spec["p0_zero_history"] == d["zero_initial_history"]
                    and spec["p0_reset_seed"] == 100000 + seed * 1000
                )
                assert spec.get("p0_swap_goals", False) == d.get("swap_goals", False) == tag.endswith("swap")
                assert (
                    spec.get("p0_episode_origin", False)
                    == d.get("episode_origin", False)
                    == tag.endswith("origin")
                )
                if tag.endswith("origin"):
                    assert not ts.any() and all(r["padded_slots"] == 5 for r in out["episodes"])
                    assert (
                        eps.tolist()
                        == read(folder / f"group5_seed{seed}/evaluation.txt.json")["eval_episodes"]
                    )
                with np.load(where / "trace.npz") as trace_file:
                    states = trace_file["states"]
                    success = trace_file["success"]
                    actions = trace_file["actions"]
                    np.testing.assert_allclose(trace_file["goal"], goal, atol=1e-5)
                    np.testing.assert_allclose(states[0], initial, atol=1e-5)
                    h = trace_file["histories"] if "histories" in trace_file else None
                    if h is not None:
                        sources = np.arange(len(eps))
                        if tag.endswith("swap"):
                            sources = np.roll(sources, 1)
                        np.testing.assert_array_equal(trace_file["goal_source"], sources)
                if not ref:
                    assert h is not None
                assert np.array_equal(success.any(axis=0), scores)
                pos, ang = distances(states[1:], goal)
                hit = (pos < 20) & (ang < np.pi / 9)
                assert np.array_equal(hit.any(axis=0), scores)
                assert np.array_equal(hit.argmax(axis=0), success.argmax(axis=0))
                step_hit = np.where(scores, success.argmax(axis=0) + 1, 0).tolist()
                pos_hit = (pos < 20).any(axis=0).astype(int).tolist()
                reached_in_25 += int(success[:25].any(axis=0).sum())
                alive = np.vstack(
                    [np.ones(len(eps), dtype=bool), ~np.logical_or.accumulate(success, axis=0)[:-1]]
                )
                assert np.isfinite(actions[alive]).all()
                if h is not None:
                    assert h.shape == (len(actions), len(eps), 5, 2)
                    expected = np.zeros_like(h[0])
                    if not d["zero_initial_history"]:
                        for j, (k, t) in enumerate(zip(idx, ts)):
                            avail = min(t, 5)
                            if avail:
                                expected[j, -avail:] = commands[k - avail : k]
                    for step in range(len(actions)):
                        use = alive[step]
                        np.testing.assert_allclose(h[step, use], expected[use], rtol=0, atol=1e-6)
                        expected = np.concatenate([expected[:, 1:], actions[step, :, None]], axis=1)
                assert all(int(alive[v["step"]].sum()) == v["batch"] for v in plans)
                diag.append([[v["step"], v["batch"]] for v in plans])
            for i, r in enumerate(out["episodes"]):
                e, t = int(eps[i]), int(ts[i])
                assert (r["episode"], r["start_step"]) == (e, t)
                ep, both, pair = exposed(e, t)
                records.append(
                    dict(
                        seed=seed,
                        slot=i,
                        episode=e,
                        start=t,
                        initial_group=int(ids[e]),
                        padded=int(r["padded_slots"]),
                        started_in_goal=int(pi[i] < 20 and ai[i] < np.pi / 9),
                        success=int(scores[i]),
                        first_hit=step_hit[i],
                        ever_position=pos_hit[i],
                        train_episode=ep,
                        both_frames_in_one_clip=both,
                        supervised_pair=pair,
                    )
                )
        total = sum(per_seed)
        n = len(records)
        assert n == 300 and abs(d["success_rate"] - 100 * total / n) < 1e-6
        stats = dict(
            success=total,
            n=n,
            pct=d["success_rate"],
            per_seed=per_seed,
            num_solves=solver_calls,
            plan_steps=blocks * 5,
            cost_calls=costs,
            candidates=samples,
            plans=diag,
            groups=len({r["initial_group"] for r in records}),
            unique_pairs=len({(r["episode"], r["start"]) for r in records}),
            started_in_goal=sum(r["started_in_goal"] for r in records),
        )
        if not ref:
            stats.update(
                {
                    k: sum(r[k] for r in records)
                    for k in ("train_episode", "both_frames_in_one_clip", "supervised_pair")
                }
            )
        if d.get("trace"):
            stats.update(
                hit25=reached_in_25,
                hit_later=total - reached_in_25,
                position_miss=sum(1 for r in records if not r["success"] and not r["ever_position"]),
                angle_miss=sum(1 for r in records if not r["success"] and r["ever_position"]),
            )
        print(name, tag, total, per_seed, "solves", solver_calls, "seen", stats.get("supervised_pair"))
        summaries[tag] = stats
        rows[tag] = records
    comparisons = {}
    for a, b in [
        ("direct", "traced"),
        ("traced", "fast"),
        ("direct", "fast"),
        ("direct", "pre"),
        ("direct", "guard"),
        ("fast", "short"),
        ("fast", "cold"),
        ("traced", "cold25"),
        ("group25", "group5"),
        ("group5", "group5cold"),
        ("fast", "swap"),
        ("group5", "group5swap"),
    ]:
        if a in rows and b in rows:
            comparisons[a + "__" + b] = paired(rows[a], rows[b])
    for left, right in [("traced", "fast"), ("group25", "group5"), ("cold25", "cold")]:
        if left not in rows or right not in rows:
            continue
        for seed in [0, 1, 42]:
            with (
                np.load(folder / f"{left}_seed{seed}/trace.npz") as x,
                np.load(folder / f"{right}_seed{seed}/trace.npz") as y,
            ):
                np.testing.assert_allclose(x["actions"][:5], y["actions"][:5], equal_nan=True, atol=1e-6)
                np.testing.assert_allclose(x["states"][:6], y["states"][:6], equal_nan=True, atol=1e-5)
    if "short" in rows and "fast" in rows:
        diffs = []
        for seed in [0, 1, 42]:
            with (
                np.load(folder / f"short_seed{seed}/trace.npz") as x,
                np.load(folder / f"fast_seed{seed}/trace.npz") as y,
            ):
                for key in ("actions", "states", "success"):
                    np.testing.assert_allclose(x[key], y[key], equal_nan=True, rtol=0, atol=1e-6)
                diffs.append(float(np.nanmax(np.abs(x["actions"] - y["actions"]))))
        comparisons["fast__short"]["max_abs_action_diff"] = max(diffs)
    report = dict(
        name=name,
        all_episodes=len(lengths),
        groups=len(groups),
        all_rows=len(st),
        results=summaries,
        comparisons=comparisons,
    )
    (folder / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    with (folder / "rollouts.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["condition"] + list(next(iter(rows.values()))[0]))
        w.writeheader()
        for tag, rr in rows.items():
            w.writerows(dict(condition=tag, **r) for r in rr)
    print(comparisons)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        check(name)
