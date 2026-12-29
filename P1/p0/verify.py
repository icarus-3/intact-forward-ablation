"""Recompute the reported PushT outcomes from the portable evidence. Requires only NumPy."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

BASE = "INTACT_PUSHT_S3072"
MATCHED = "INTACT_PUSHT_S3074"
RUNS = ("reference", BASE, BASE[:-1] + "3", BASE + "-grouped")
SEEDS = (0, 1, 42)
SPLITS = ("train_episode", "both_frames_in_one_clip", "supervised_pair")


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def digest(p):
    with p.open("rb") as stream:
        h = hashlib.sha256()
        for buf in iter(lambda: stream.read(4 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def verify_manifest(root):
    manifest = root / "SHA256SUMS"
    if not manifest.is_file():
        return
    count = 0
    for line in manifest.read_text(encoding="utf-8").splitlines():
        h, path = line.split("  ", 1)
        f = (root / path).resolve()
        assert f.is_relative_to(root.resolve()) and f.is_file(), path
        assert digest(f) == h, path
        count += 1
    print("SHA-256 OK:", count, "files")


def compare_timing(ev):
    """Check identical windows up to the machine switch, without treating the prefix as another model."""
    desktop = ev / "desktop_timing"
    if not (desktop / "metadata.json").is_file():
        return None
    record = read(desktop / "metadata.json")
    full = ev / MATCHED
    assert record["cell"] == MATCHED and record["purpose"] == "timing_only" and record["step"] == 3000
    assert record["status"] == "stopped_at_checkpoint"
    contract = read(full / "contract.json")
    assert {**record["contract"], "workers": contract["workers"]} == contract
    train = read(full / "training.json")
    assert record["order_sha256"] == train["order_sha256"]
    assert record["train_sha256"] == train["train_sha256"]
    by_machine = []
    for folder in (desktop, full):
        logs = [json.loads(s) for s in (folder / "metrics.jsonl").read_text().splitlines()]
        if folder == desktop:
            assert logs[-1]["step"] == record["step"]
        item = next(r for r in logs if r["step"] == record["step"])
        assert item["task_windows"] == [record["step"] * contract["global_batch"]]
        rate = item["task_windows"][0] / item["elapsed_seconds"]
        assert math.isclose(rate, item["samples_per_second"], rel_tol=1e-6)
        by_machine.append((item["elapsed_seconds"], rate))
    return by_machine


def verify_training(folder, lengths, episodes):
    train = read(folder / "training.json")
    c = read(folder / "contract.json")
    assert c["id"] == folder.name.split("-")[0] and train["run"] == folder.name
    assert c["seed"] == train["seed"] == int(c["id"].rsplit("S", 1)[1])
    assert c["objective"] == "intact" and c["tasks"] == ["pusht"]
    assert (
        c["global_batch"] == c["micro_batch"] == 256
        and c["world_size"] == c["accumulation"] == c["epochs"] == 1
    )
    assert c["sigreg_weight"] == 0.015 and c["sadl_weight"] == (
        0 if folder.name.endswith("-noSADL") else 0.01
    )
    assert train["parameters"] == 8961346 and train["sha256"] != train["reference_sha256"]
    assert train["reference_sha256"] == "c6e833a6744c8457dcdff79cde16e199e5f629d1c07c393e0b031e1c5fd8625b"
    model = read(folder / "effective_model.json")
    assert model["parameters"] == train["parameters"]
    assert model["actual_sadl_weight"] == train["weighted_sadl"] == c["sadl_weight"]
    assert model["actual_sigreg_weight"] == c["sigreg_weight"]
    sizes = np.maximum(lengths[episodes] - 39, 0)
    bases = np.cumsum(sizes) - sizes
    mask = np.unpackbits(np.load(folder / "window_mask.npy"), count=int(sizes.sum()))
    assert int(sizes.sum()) == train["total_windows"]
    assert mask.sum() == train["windows"] == math.ceil(len(mask) * c["train_fraction"])
    steps = math.ceil(mask.sum() / 256)
    assert steps == train["steps"] == read(folder / "COMPLETE.json")["optimizer_steps"]
    assert (steps, train["windows"]) == (
        (5623, 1439351) if folder.name.endswith("-grouped") else (5654, 1447219)
    )
    logs = {}
    for s in (folder / "metrics.jsonl").read_text().splitlines():
        row = json.loads(s)
        for k in list(logs):
            if k >= row["step"]:
                del logs[k]
        logs[row["step"]] = row
    assert next(iter(logs)) == 1 and next(reversed(logs)) == steps
    assert set(range(50, steps + 1, 50)) <= logs.keys()
    for step, row in logs.items():
        pred, local, goal, lmae, gmae = row["task_metrics"]["pusht"]
        assert row["task_windows"] == [min(256 * step, train["windows"])]
        assert np.isfinite([row["grad_norm"], lmae, gmae, pred, local, goal]).all()
        assert abs(row["rvp_loss"] - c["sadl_weight"] * row["capacity_gap"] ** 2) < 3e-6
        objective = (
            pred
            + 0.1 * local
            + 0.05 * goal
            + 0.015 * row["sigreg_loss"]
            + c["sadl_weight"] * row["capacity_gap"] ** 2
        )
        assert abs(objective - row["loss"]) < 3e-6
    for k, rows in [("first10", list(logs.values())[:10]), ("last10", list(logs.values())[-10:])]:
        for j, key in [(0, "pred_mse"), (3, "local_mae"), (4, "goal_mae")]:
            assert abs(np.mean([v["task_metrics"]["pusht"][j] for v in rows]) - train[k][key]) < 1e-7
    lookup = {int(e): (int(b), int(n)) for e, b, n in zip(episodes, bases, sizes)}

    def exposure(e, t):
        if e not in lookup:
            return 0, 0, 0
        base, n = lookup[e]

        def present(x):
            return 0 <= x < n and bool(mask[base + x])

        return (
            int(mask[base : base + n].any()),
            int(any(present(t - i) for i in (0, 5, 10))),
            int(present(t - 10)),
        )

    return exposure


def verify_trace(d, side, tag, rows):
    with np.load(d / "trace.npz") as trace:
        a, s, g, success = [trace[k] for k in ("actions", "states", "goal", "success")]
        initial = s[0] - g
        distance = np.linalg.norm(initial[:, 2:4], axis=1)
        rotation = np.abs(initial[:, 4])
        degrees = np.rad2deg(np.minimum(rotation, 2 * np.pi - rotation))
        np.testing.assert_allclose(distance, [float(v["block_distance"]) for v in rows], atol=0.00012)
        np.testing.assert_allclose(degrees, [float(v["rotation_degrees"]) for v in rows], atol=0.00012)
        assert np.array_equal(
            (distance >= 20) | (degrees >= 20), [int(v["outside_pose_threshold"]) for v in rows]
        )
        delta = s[1:] - g
        angle = np.abs(delta[:, :, 4])
        dist = np.linalg.norm(delta[:, :, :4], axis=-1)
        hit = (dist < 20) & (np.minimum(angle, 2 * np.pi - angle) < np.pi / 9)
        times = np.where(hit.any(0), hit.argmax(0) + 1, 0)
        assert np.array_equal(hit.any(0), side["metrics"]["episode_successes"])
        assert np.array_equal(times, [int(r["first_hit"]) for r in rows])
        assert np.array_equal(times, np.where(success.any(0), success.argmax(0) + 1, 0))
        alive = np.vstack([np.ones(len(g), dtype=bool), ~np.logical_or.accumulate(success, axis=0)[:-1]])
        assert np.isfinite(a[alive]).all()
        plans = read(d / "plans.json")
        cadence = side["action_block"] * side["receding_horizon"]
        assert [v["step"] for v in plans] == list(range(0, len(a), cadence))
        assert all(v["batch"] == alive[v["step"]].sum() for v in plans)
        if "histories" in trace:
            sources = np.arange(len(g))
            np.testing.assert_array_equal(
                trace["goal_source"], np.roll(sources, 1) if tag.endswith("swap") else sources
            )
            h = trace["histories"]
            if side["p0"]["p0_zero_history"]:
                assert (h[0] == 0).all()
            for t in range(1, len(a)):
                use = alive[t]
                expected = np.concatenate((h[t - 1, use, 1:], a[t - 1, use, None]), axis=1)
                np.testing.assert_allclose(h[t, use], expected, atol=1e-6, rtol=0)
        return int((times > 0).sum())


def verify(root, names=RUNS):
    if not __debug__:
        raise RuntimeError("Run without -O. Verification requires assertions.")
    verify_manifest(root)
    ev = root / "evidence"
    m = read(ev / "episodes.json")
    lengths = np.load(ev / "episode_lengths.npy")
    groups = np.load(ev / "episode_groups.npy").reshape(-1)
    tr, te = [np.array(m["splits"][k]) for k in ["train", "test"]]
    assert len(groups) == len(lengths) == 18685 and lengths.sum() == 2336736
    assert np.array_equal(np.sort(np.r_[tr, te]), np.arange(len(groups)))
    assert (len(set(groups[tr])), len(set(groups[te]))) == (167, 18)
    assert not set(groups[tr]) & set(groups[te])
    assert np.array_equal(np.sort(np.random.default_rng(3072).permutation(185)[:18]), sorted(set(groups[te])))
    assert hashlib.sha256(lengths.astype("int64").tobytes()).hexdigest() == m["episode_lengths_sha256"]
    all_starts = {}
    n = 0
    for name in names:
        run = ev / name
        audit = read(run / "audit.json")
        assert name == audit["name"]
        inspect = read(run / "case_summary.json")
        tags = audit["results"]
        assert set(inspect) == set(tags)
        exposure = (
            None
            if name == "reference"
            else verify_training(run, lengths, tr if name.endswith("-grouped") else np.arange(len(groups)))
        )
        with (run / "rollouts.csv").open(encoding="utf-8") as f:
            records = list(csv.DictReader(f))
        with (run / "case_detail.csv").open(encoding="utf-8") as f:
            allrows = list(csv.DictReader(f))
        assert len(records) == len(allrows)

        def entry(row):
            return row["condition"], row["seed"], row["slot"]

        raw = {entry(r): r for r in records}
        assert len(raw) == len(records)
        assert all(all(r[k] == v for k, v in raw[entry(r)].items()) for r in allrows)
        assert len(allrows) == len(tags) * 300
        successes = {}
        for tag, info in tags.items():
            rows = [r for r in allrows if r["condition"] == tag]
            assert len(rows) == info["n"] == 300
            for label in ("0", "1"):
                counts = inspect[tag]["outside_pose_threshold"][label]
                part = [r for r in rows if r["outside_pose_threshold"] == label]
                assert counts["n"] == len(part)
                assert counts["success"] == sum(int(r["success"]) for r in part)
                if part:
                    assert abs(counts["pct"] - 100 * counts["success"] / len(part)) < 1e-7
            cases = [(int(r["seed"]), int(r["slot"]), int(r["episode"]), int(r["start"])) for r in rows]
            use_groups = tag.startswith("group")
            origin = tag.endswith("origin")
            assert cases == all_starts.setdefault((use_groups, origin), cases)
            if origin:
                assert all(c[-1] == 0 for c in cases) and all(int(r["padded"]) == 5 for r in rows)
                assert [x[:3] for x in cases] == [x[:3] for x in all_starts[True, False]]
            if use_groups:
                assert {x[2] for x in cases} <= set(te)
            assert all(0 <= t and t + 25 < lengths[e] for _, _, e, t in cases)
            assert [int(r["initial_group"]) for r in rows] == [groups[q[2]] for q in cases]
            if exposure:
                observed = np.array([exposure(e, t) for _, _, e, t in cases])
                expected = np.array([[int(r[k]) for k in SPLITS] for r in rows])
                np.testing.assert_array_equal(expected, observed)
                np.testing.assert_array_equal(expected.sum(0), [info[k] for k in SPLITS])
                if name.endswith("-grouped"):
                    assert not observed.any()
            by_seed = []
            for seed in SEEDS:
                fold = run / "episodes" / f"{tag}_seed{seed}"
                side = read(fold / "evaluation.json")
                batch = [r for r in rows if int(r["seed"]) == seed]
                assert side["seed"] == seed and side["num_eval"] == len(batch) == 100
                assert [int(r["episode"]) for r in batch] == side["eval_episodes"]
                assert [int(r["start"]) for r in batch] == side["eval_start_steps"]
                assert [int(r["slot"]) for r in batch] == list(range(100))
                assert side["eval_budget"] == 50 and side["goal_offset_steps"] == 25
                values = [int(r["success"]) for r in batch]
                assert (
                    values == side["metrics"]["episode_successes"] == [r["success"] for r in side["episodes"]]
                )
                assert side["action_history_protocol"]["target_action_visible"] is False
                assert (side["solver_trace"]["get_cost_calls"] > 0) == (tag == "guard")
                if side["trace_hooks"]:
                    assert verify_trace(fold, side, tag, batch) == sum(values)
                by_seed.append(sum(values))
            assert by_seed == info["per_seed"] and sum(by_seed) == info["success"]
            assert abs(info["pct"] - sum(by_seed) / 3) < 1e-6
            successes[tag] = np.array([int(r["success"]) for r in rows])
            n += len(rows)
        for key, v in audit["comparisons"].items():
            left, right = key.split("__")
            delta = successes[right] - successes[left]
            assert (delta > 0).sum() == v["gain"] and (delta < 0).sum() == v["loss"]
        for slow, fast in [("traced", "fast"), ("group25", "group5"), ("cold25", "cold")]:
            if not {slow, fast} <= tags.keys():
                continue
            for seed in SEEDS:
                with (
                    np.load(run / "episodes" / f"{slow}_seed{seed}" / "trace.npz") as left_trace,
                    np.load(run / "episodes" / f"{fast}_seed{seed}" / "trace.npz") as right_trace,
                ):
                    for key, count in [("actions", 5), ("states", 6)]:
                        np.testing.assert_allclose(
                            left_trace[key][:count],
                            right_trace[key][:count],
                            rtol=0,
                            atol=1e-5,
                            equal_nan=True,
                        )
        if "short" in tags:
            for seed in SEEDS:
                with (
                    np.load(run / "episodes" / f"fast_seed{seed}" / "trace.npz") as a,
                    np.load(run / "episodes" / f"short_seed{seed}" / "trace.npz") as b,
                ):
                    for k in ["actions", "states", "success"]:
                        np.testing.assert_allclose(a[k], b[k], atol=1e-6, rtol=0, equal_nan=True)
        print(name, " ".join(f"{k}={v['success']}/300" for k, v in tags.items()))
    if BASE in names:
        model = root / "model/pusht/weights_epoch_1.pt"
        assert digest(model) == read(ev / BASE / "training.json")["sha256"]
        with np.load(ev / "example.npz") as example:
            seed, slot = int(example["seed"]), int(example["slot"])
            folder = ev / BASE / "episodes" / f"fast_seed{seed}"
            episode = read(folder / "evaluation.json")["episodes"][slot]
            assert (
                int(example["episode"]) == episode["episode"]
                and int(example["start"]) == episode["start_step"]
            )
            with np.load(folder / "trace.npz") as recording:
                np.testing.assert_array_equal(example["expected"], recording["actions"][:5, slot])
                np.testing.assert_array_equal(example["history"], recording["histories"][0, slot])
                np.testing.assert_array_equal(example["initial_state"], recording["states"][0, slot])
                np.testing.assert_array_equal(example["goal_state"], recording["goal"][slot])
                assert int(example["reset_seed"]) == 100000 + seed * 1000 + slot
            for key in ("pixels", "goal"):
                assert example[key].shape == (224, 224, 3) and example[key].dtype == np.uint8
    for name in (BASE, MATCHED):
        if name not in names:
            continue
        latency = read(ev / name / "latency.json")
        assert (
            latency["device"]
            == read(ev / name / "episodes/fast_seed0/evaluation.json")["process"]["gpu_name"]
        )
        assert latency["n"] == 300 and latency["batch"] == 1 and latency["n_examples"] == 100
        assert (
            latency["images_on_device"]
            and latency["synchronized"]
            and latency["precision"] == "torch.float32"
        )
        values = np.loadtxt(ev / name / "latency.csv", delimiter=",", skiprows=1)
        assert values.shape == (latency["n"], 2) and latency["max_abs_error"] <= 1e-6
        for col, mode in enumerate(("plan5", "first_only")):
            np.testing.assert_allclose(
                np.percentile(values[:, col], [50, 95]), [latency["ms"][mode][k] for k in ("median", "p95")]
            )
    if MATCHED in names:
        timing = compare_timing(ev)
        if timing is not None:
            print("Same first 3,000 updates, windows/s", *(round(item[1], 1) for item in timing))
    if MATCHED in names and MATCHED + "-noSADL" in names:
        pair = [ev / MATCHED, ev / (MATCHED + "-noSADL")]
        a, b = [read(u / "training.json") for u in pair]
        assert a["order_sha256"] == b["order_sha256"] and a["train_sha256"] == b["train_sha256"]
        assert a["sha256"] != b["sha256"]
        ca, cb = [read(u / "contract.json") for u in pair]
        assert {**ca, "sadl_weight": 0.0} == cb
        assert digest(pair[0] / "window_mask.npy") == digest(pair[1] / "window_mask.npy")
        assert read(pair[0] / "action_stats.json") == read(pair[1] / "action_stats.json")
        for tag in ("traced", "fast"):
            for seed in SEEDS:
                a, b = [u / "episodes" / f"{tag}_seed{seed}" for u in pair]
                left, right = [read(u / "evaluation.json") for u in (a, b)]
                assert left["process"] == right["process"] and left["p0"] == right["p0"]
                with np.load(a / "trace.npz") as x, np.load(b / "trace.npz") as y:
                    for key in ("states", "histories"):
                        np.testing.assert_array_equal(x[key][0], y[key][0])
                    np.testing.assert_array_equal(x["goal"], y["goal"])
    print("Verified", n, "episodes across", n // 300, "conditions. Repeated starts count separately.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--runs", nargs="+", choices=(*RUNS, MATCHED, MATCHED + "-noSADL"), default=RUNS)
    args = p.parse_args()
    verify(args.root, args.runs)
