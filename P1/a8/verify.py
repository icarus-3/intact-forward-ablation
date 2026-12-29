"""Offline A8 verification. Needs NumPy only, plus optional documented simulator for witness replay."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from design import ROOT, RESULTS, N, STEPS, SEED, BASE, ENGINE, conf, GROUPS, read, digest
from locations import SOURCES, GEOMS, BATCH, DIM, MAX
from cases import as_sha
from responses import measure
from probe_math import score, validate, test_ridge


def arrays(path):
    with np.load(path, allow_pickle=False) as d:
        return dict(d)


def integrity(folder):
    manifest = folder / "SHA256SUMS"
    if manifest.exists():
        lines = manifest.read_text().splitlines()
        for line in lines:
            h, name = line.split("  ", 1)
            p = (folder / name).resolve()
            assert p.is_relative_to(folder.resolve()) and p.is_file() and digest(p) == h, name
        print("Verified SHA-256 for", len(lines), "files")


def validity(d):
    x = d["target"].astype("float64") - d["initial"]
    angle = np.abs((x[:, 4] + np.pi) % (2 * np.pi) - np.pi)
    return (np.linalg.norm(x[:, 2:4], axis=1) >= 20) | (angle >= np.pi / 9)


def protocol(base):
    p = base / "protocol"
    m = read(p / "episodes.json")
    groups = np.load(p / "episode_groups.npy").reshape(-1)
    lengths = np.load(p / "episode_lengths.npy")
    tr, te = [np.array(m["splits"][k]) for k in ("train", "test")]
    assert len(tr) == 16867 and len(te) == 1818 and len(lengths) == len(groups) == 18685
    assert np.array_equal(np.sort(np.r_[tr, te]), np.arange(len(groups)))
    assert hashlib.sha256(lengths.astype("int64").tobytes()).hexdigest() == m["episode_lengths_sha256"]
    assert (lengths[tr] - 39).clip(0).sum() == N and lengths[tr].sum() == read(p / "scaler.json")["n"]
    assert lengths.sum() == 2336736 and len(set(groups[tr])) == 167
    assert set(groups[te]) == set(np.random.default_rng(SEED).permutation(185)[:18])
    assert not set(groups[tr]).intersection(groups[te])
    assert np.array_equal(np.bincount(groups), np.full(185, 101))
    cases = {name: arrays(p / f"{name}.npz") for name, _ in set(SOURCES.values())}
    r = np.random.default_rng(20261224)
    drawn = np.sort(r.choice(tr[lengths[tr] >= 61], len(te), replace=False))
    t = r.integers(10, lengths[te] - 50)
    t0 = r.integers(10, lengths[drawn] - 50)
    for k in ("novel", "seen", "origin", "far", "p0"):
        d = cases[k]
        ep = d["episode"]
        np.testing.assert_array_equal(groups[ep], d["cluster"])
        assert np.all(d["start"] + d["horizon"] < lengths[ep])
        assert int(d["horizon"]) == (50 if k == "far" else 25)
        if k == "p0":
            assert len(ep) == 300 and set(ep) <= set(te)
            assert len(set(zip(ep, d["start"]))) == 300
            for j, seed in enumerate((0, 1, 42)):
                gen = np.random.default_rng(seed)
                slots = gen.choice(len(te), 100, replace=False)
                starts = np.array([gen.integers(0, v - 25) for v in lengths[te[slots]]])
                rank = np.argsort(te[slots])
                sel = slice(j * 100, (j + 1) * 100)
                np.testing.assert_array_equal(ep[sel], te[slots[rank]])
                np.testing.assert_array_equal(d["start"][sel], starts[rank])
                np.testing.assert_array_equal(d["reset_seed"][sel], 100000 + 1000 * seed + np.arange(100))
        else:
            np.testing.assert_array_equal(ep, drawn if k == "seen" else te)
            np.testing.assert_array_equal(d["reset_seed"], np.arange(len(te)) + 600000)
            np.testing.assert_array_equal(
                d["start"], t0 if k == "seen" else np.zeros_like(t) if k == "origin" else t
            )
    assert (cases["origin"]["history"] == 0).all()
    for key in ["initial", "history", "episode", "cluster", "start", "reset_seed"]:
        np.testing.assert_array_equal(cases["novel"][key], cases["far"][key])
    assert (
        validity(cases["novel"]).sum(),
        validity(cases["far"]).sum(),
        validity(cases["origin"]).sum(),
    ) == (1397, 1651, 536)
    origin_counts = np.unique(cases["origin"]["cluster"][validity(cases["origin"])], return_counts=True)[1]
    assert len(origin_counts) == 14 and np.sort(origin_counts)[-6:].sum() == 525
    w = arrays(p / "witness.npz")
    geometry = read(p / "geometry.json")
    assert geometry["witness_sha256"] == digest(p / "witness.npz") and geometry["shapes"] == GEOMS
    replay = read(p / "geometry_replay.json")
    assert replay["verified"] == 1800 and replay["exact_RGB"] and replay["confirmed_step"] == 25
    assert (
        len(replay["first_hits"]) == 1800
        and min(replay["first_hits"]) >= 1
        and max(replay["first_hits"]) <= 25
    )
    assert w["actions"].shape == (600, 25, 2) and np.max(np.abs(w["actions"])) <= 1
    for g in GEOMS:
        d = cases[g]
        assert (d["history"] == 0).all() and validity(d).all()
        assert len(d["initial"]) == 600 and np.all(d["cluster"] == np.arange(600))
        for key in ["initial", "reset_seed"]:
            np.testing.assert_array_equal(w[key], d[key])
        radius = np.linalg.norm(d["initial"][:, 2:4] - d["target"][:, 2:4], axis=1)
        assert ((radius >= 22) & (radius <= 125)).all()
    overlap = read(p / "overlap.json")
    assert overlap["sha256"] == digest(p / "overlap.npz") and overlap["train_pairs"] == N
    counts = arrays(p / "overlap.npz")
    for group in ("novel", "p0", "seen"):
        exact, near = counts[group + "_exact"], counts[group + "_within"]
        assert (near >= exact).all() and (exact >= 0).all()
        assert len(exact) == len(cases[group]["initial"])
        assert bool((exact > 0).all()) == (group == "seen")
        if group != "seen":
            assert not exact.any()
        got = overlap["results"][group]
        assert got == dict(
            n=len(near),
            exact_both=int((exact > 0).sum()),
            within_both=int((near > 0).sum()),
            without_near_pair=int((near == 0).sum()),
            max_matches=int(near.max()),
        )
        cases[group]["near"] = near > 0
    assert cases["novel"]["near"].sum() == 254
    from speed import actual_speed

    speed = read(p / "speed.json")
    assert len({x["order"] for x in speed.values()}) == len({x["train"] for x in speed.values()}) == 1
    assert speed["w9"]["config"] == speed["retain"]["config"] == dict(speed["w5"]["config"], workers=9)
    for item in speed.values():
        assert abs(actual_speed(item["measurements"]) - item["windows_per_second"]) < 1e-6
    pd = arrays(p / "probe_input.npz")
    train_n = int(pd["train_n"])
    assert train_n == 16564 and set(pd["ep"][:train_n]) <= set(tr)
    np.testing.assert_array_equal(pd["ep"][:train_n], tr[lengths[tr] >= 61])
    np.testing.assert_array_equal(
        pd["start"][:train_n], np.random.default_rng(20260523).integers(10, lengths[pd["ep"][:train_n]] - 50)
    )
    for key, other in [
        ("ep", "episode"),
        ("start", "start"),
        ("state", "initial"),
        ("future25", "target"),
        ("history", "history"),
    ]:
        np.testing.assert_array_equal(pd[key][train_n:], cases["novel"][other])
    anchor = read(p / "anchor.json")
    assert anchor["first_hit_equal"] and anchor["float32_states_equal"] and anchor["max_action_error"] == 0
    assert anchor["reference_actions_sha256"] == anchor["actual_actions_sha256"]
    assert anchor["counts"]["predictor"] == 0 and anchor["counts"]["actor_examples"] == 548
    if (p / "anchor-trace.npz").exists():
        assert digest(p / "anchor-trace.npz") == anchor["trace_sha256"]
        a = arrays(p / "anchor-trace.npz")
        hits = a["success"].T
        steps = np.where(hits.any(1), hits.argmax(1) + 1, MAX)
        used = np.arange(MAX)[None, :] < steps[:, None]
        assert anchor["actual_actions_sha256"] == as_sha(a["actions"].transpose(1, 0, 2)[used])
        assert np.array_equal(cases["p0"]["initial"][:100], a["states"][0])
    print(
        "Protocols verified. Unseen trajectories",
        len(te),
        "pose clusters",
        len(set(groups[te])),
        "geometry goals",
        replay["verified"],
    )
    return cases, pd


def probe(folder, base, cases, pd, expected):
    raw = read(folder / "probe.json")
    assert raw["moments_sha256"] == digest(folder / "moments.npz")
    assert raw["model_sha256"] == expected and raw["source_sha256"] == digest(
        base / "protocol/probe_input.npz"
    )
    assert not any(raw["calls"].values())
    m = arrays(folder / "moments.npz")
    validate(m, pd)
    assert raw["response_source_sha256"] == digest(base / "protocol/responses.npz")
    controlled = measure(m, pd, base / "protocol")
    assert raw["response"].keys() == controlled.keys()
    np.testing.assert_allclose(
        list(raw["response"].values()), list(controlled.values()), atol=1e-7, rtol=1e-6
    )
    geo = {g: cases[g]["initial"] for g in GEOMS}
    for alpha, saved in [(0.001, raw["scores"])] + [(float(k), v) for k, v in raw["sensitivity"].items()]:
        recomputed = score(m, pd, geo, reg=alpha)
        assert saved.keys() == recomputed.keys()
        np.testing.assert_allclose(list(recomputed.values()), list(saved.values()), rtol=1e-6, atol=1e-7)
    return raw["scores"]


def training(base, g):
    folder = base / g / "train"
    c = read(folder / "contract.json")
    assert c == dict(conf(g), a8_memory="retain")
    model = read(folder / "effective_model.json")
    assert model["parameters"] == 8961346 and model["actual_sigreg_weight"] == 0.015
    assert model["execution"]["encoder"]["replay"] == "none"
    assert model["execution"]["mlp"]["preactivation_recompute"] is False
    f, l, s = GROUPS[g]
    assert model["actual_sadl_weight"] == 0.01 * s
    loss = read(folder / "loss.json")
    assert (
        loss["forward_weight"],
        loss["intent"]["local_weight"],
        loss["intent"]["goal_weight"],
        loss["sigreg"]["weight"],
    ) == (f, 0.1 * l, 0.05, 0.015)
    audit = read(folder / "audit_1.json")
    assert audit["engine_sha256"] == ENGINE and audit["step"] == 1 and audit["group"] == g
    np.testing.assert_allclose(audit["gradient_coefficients"], [f, 0.1 * l, 0.05], rtol=0, atol=1e-7)
    assert audit["sadl"] == s * 0.01 and audit["sigreg"] == 0.015
    assert all(
        (v > 0) == (k not in ("predictor", "pred_proj") or bool(f))
        for k, v in audit["gradient_norms"].items()
    )
    meta = read(folder / "training.json")
    assert meta["seed"] == SEED and meta["group"] == g and meta["parameters"] == model["parameters"]
    assert meta["order_sha256"] == "bd31b8e566730d9cc0042ede61e78a45006e008f0d7c485aa7d6f4058fdb087d"
    assert meta["train_sha256"] == "48adcf7413fec0e09a5f24188d6dd26ca1f1c9323b793f16132940086586488d"
    assert meta["metrics_sha256"] == digest(folder / "metrics.jsonl")
    assert all(digest(ROOT / "a8" / file) == sha for file, sha in meta["software"].items())
    model_dir = base / g / "model"
    assert digest(model_dir / "weights_epoch_1.pt") == meta["model_sha256"]
    assert read(model_dir / "eval_scaler.json") == read(base / "protocol/scaler.json")
    assert read(model_dir / "config.json")["intent_mode"] == "goal_displacement"
    budget = read(folder / "budget.json")
    done = read(folder / "COMPLETE.json")
    assert done["cell"] == BASE and meta["seconds"] == done["elapsed_seconds"]
    assert done["total_windows"] == budget["unique_train_windows"] == budget["total_windows"] == N
    assert done["optimizer_steps"] == budget["optimizer_steps"] == STEPS
    assert budget["warmup_steps"] == 56 and budget["terminal_schedule_lr"] == 0
    first = read(folder / "first_batch_rank0.json")[0]
    position = meta["batch_record_position"]
    order = np.random.default_rng(SEED).permutation(N)
    assert first["sample_ids"] == order[position : position + 256].tolist() and first["task_ids"] == [0] * 256
    logs = [json.loads(t) for t in (folder / "metrics.jsonl").read_text().splitlines()]
    ls = [r["step"] for r in logs]
    assert ls == sorted(set(ls)) and ls[0] == 1 and ls[-1] == STEPS
    assert set(range(50, STEPS, 50)) <= set(ls)
    for r in logs:
        step = r["step"]
        b = min(256, N - (step - 1) * 256)
        assert (
            r["task_counts"] == r["regularizer_min_group_windows"] == r["regularizer_max_group_windows"] == b
        )
        assert r["task_windows"] == [min(N, step * 256)] and r["steps"] == STEPS
        assert all(np.isfinite(v) for v in r.values() if isinstance(v, (int, float)))
        pred, local, goal, lmae, gmae = r["task_metrics"]["pusht"]
        assert np.isfinite([pred, local, goal, lmae, gmae]).all()
        i = step - 1
        expected_lr = (
            0.0005 * i / 56 if i < 56 else 0.00025 * (1 + math.cos(math.pi * (i - 56) / (STEPS - 56)))
        )
        assert abs(r["lr"] - expected_lr) < 1e-12
        task = f * pred + 0.1 * l * local + 0.05 * goal
        sadl = 0.01 * s * r["capacity_gap"] ** 2
        assert abs(r["task_loss"] - task) < 3e-6 and abs(r["rvp_loss"] - sadl) < 3e-6
        target = task + 0.015 * r["sigreg_loss"] + sadl
        assert abs(target - r["loss"]) < 3e-6 and abs(r["loss_backprop"] - target) < 3e-6
    for key, portion in [("goal_mae_begin", logs[:10]), ("goal_mae_end", logs[-10:])]:
        assert abs(np.mean([v["task_metrics"]["pusht"][-1] for v in portion]) - meta[key]) < 1e-7
    assert meta["z_effective_rank"] == logs[-1]["z_effective_rank"]
    assert meta["h_effective_rank"] == logs[-1]["h_effective_rank"]
    return meta, audit


def trace(base, g, name, cases, model):
    src, cold = SOURCES[name]
    inputs = cases[src]
    stem = base / g / "traces" / name
    info = read(stem.with_suffix(".json"))
    assert info["name"] == name and info["history_zero"] == cold
    assert info["feedback_interval"] == DIM == 5 and info["maximum"] == MAX == 50
    assert info["source"] == src and info["n"] == len(inputs["initial"])
    assert info["original_parameters"] == 8961346 > info["deployed_parameters"]
    assert info["signatures"]["model_sha256"] == model
    assert info["signatures"]["input_sha256"] == digest(base / "protocol" / f"{src}.npz")
    assert info["signatures"]["scale_sha256"] == digest(base / "protocol/scaler.json")
    assert all(digest(ROOT / "a8" / k) == h for k, h in info["signatures"]["evaluator_sha256"].items())
    assert info["trace_sha256"] == digest(stem.with_suffix(".npz"))
    data = arrays(stem.with_suffix(".npz"))
    s = data["states"]
    a = data["actions"]
    n = len(s)
    assert s.shape == (n, 51, 7) and a.shape == (n, 50, 2)
    np.testing.assert_array_equal(inputs["initial"], s[:, 0])
    delta = s[:, 1:] - inputs["target"][:, None]
    dist = np.sqrt((delta[:, :, :4] ** 2).sum(-1))
    angle = np.abs(delta[:, :, 4])
    hit = (dist < 20) & (np.minimum(angle, 2 * np.pi - angle) < np.pi / 9)
    first = np.where(hit.any(1), hit.argmax(1) + 1, 0)
    np.testing.assert_array_equal(data["first"], first)
    assert (first > 0).sum() == info["success"]
    alive = np.arange(50)[None, :] < np.where(first > 0, first, 50)[:, None]
    for z in [a, s[:, 1:]]:
        assert np.isfinite(z[alive]).all() and np.isnan(z[~alive]).all()
    act = alive[:, ::DIM]
    np.testing.assert_array_equal(data["active"], act)
    hist = data["histories"]
    np.testing.assert_array_equal(hist[:, 0], np.zeros_like(hist[:, 0]) if cold else inputs["history"])
    assert np.isnan(hist[~act]).all()
    for b in range(1, 10):
        idx = act[:, b]
        np.testing.assert_array_equal(hist[idx, b], a[idx, 5 * b - 5 : 5 * b])
    plan = [
        (i, t, int(alive[i : i + BATCH, t].sum()))
        for i in range(0, n, BATCH)
        for t in range(0, 50, 5)
        if alive[i : i + BATCH, t].any()
    ]
    np.testing.assert_array_equal(data["plans"], plan)
    counts = info["counts"]
    assert counts["actor"] == counts["actor_core"] == len(plan)
    assert counts["actor_examples"] == act.sum()
    assert all(counts[k] == 0 for k in ("predictor", "pred_proj", "prediction_core", "solver"))
    return first, int(act.sum())


def verify(base, groups):
    if not __debug__:
        raise RuntimeError("Verification requires Python assertions.")
    integrity(ROOT)
    test_ridge()
    cases, data = protocol(base)
    shared = {}
    heads = set()
    models = set()
    decisions = episodes = 0
    simulated = 0
    max_difference = 0.0
    for label in groups:
        meta, audit = training(base, label)
        for k in ("device", "parameters_sha256", "adapted_sha256"):
            assert shared.setdefault(k, audit[k]) == audit[k]
        for field in ("config.yaml", "action_stats.json"):
            h = digest(base / label / "model" / field)
            assert shared.setdefault(field, h) == h
        model = meta["model_sha256"]
        if GROUPS[label][0] == 0:
            heads.add(meta["predictor_parameters_sha256"])
        assert model not in models
        models.add(model)
        scores = probe(base / label, base, cases, data, model)
        if len(groups) == 8 or (base / label / "intent.json").is_file():
            from intent_probe import confirm

            confirm(base, label, data)
        output = []
        for name in SOURCES:
            first, d = trace(base, label, name, cases, model)
            if len(groups) == 8 or (base / label / "simulation" / (name + ".json")).exists():
                from physics_audit import check

                record = check(base / label, name, base)
                simulated += record["trials"]
                max_difference = max(max_difference, record["max_state_difference"])
            episodes += len(first)
            decisions += d
            output.append(f"{name}={int((first > 0).sum())}/{len(first)}")
        print(label, " ".join(output), "probe", round(scores["hist_z_25"], 4))
    assert len(heads) <= 1
    if heads:
        assert all(
            read(base / g / "train/training.json")["predictor_parameters_sha256"] not in heads
            for g in groups
            if GROUPS[g][0]
        )
    print(
        "Verified",
        len(groups),
        "trained models,",
        episodes,
        "trials,",
        decisions,
        "one-block decisions, zero predictor calls.",
    )
    if len(groups) == 8:
        assert simulated == episodes == 91920
    print("Validated simulator replay records", simulated, "episodes, max state difference", max_difference)
    return cases, data


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=RESULTS)
    ap.add_argument("--groups", nargs="*", choices=tuple(GROUPS), default=list(GROUPS))
    args = ap.parse_args()
    verify(args.data, args.groups)
