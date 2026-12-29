"""Audit the frozen, offline-only position and one-step prediction checks. NumPy only."""

import numpy as np
from pathlib import Path
from common import read, write, aliases, sha, harray, data_path, P1, TASK, ROOT
from evidence import table
from probe_plan import check, OUTP, SOURCE, ENCODERS, FUTURE

FEATURES = OUTP / "features"
HERE = Path(__file__).resolve().parent


def verify(plan, features):
    meta = read(features / "index.json")
    assert meta["plan"] == sha(OUTP / "plan.json") and meta["script"] == sha(HERE / "probe_extract.py")
    assert meta["model_init"] == read(aliases("ik_s1_B") / "3072/fit.json")["init"]
    expected = {"resets", *ENCODERS, *(f"{k}_{a}" for k in FUTURE for a in ["teacher", "act"])}
    assert {t + ".npz" for t in expected} == set(meta["files"])
    for name, h in meta["files"].items():
        assert sha(features / name) == h
    with np.load(features / "resets.npz") as z:
        x, y, ids = z["rgb"], z["xy"], z["seed"]
    assert x.shape == (1050, 112, 112, 3) and x.dtype == np.uint8 and y.shape == (1050, 2)
    assert np.isfinite(y).all() and len(set(ids)) == len(ids) == 1050
    assert ids[:1000].tolist() == read(data_path("ik_s5") / "data.json")["train_ids"]
    assert ids[:40].tolist() == read(data_path("ik_s1") / "data.json")["train_ids"]
    scenes = read(P1 / TASK / "scenes/test.json")["accepted"]
    assert [s["seed"] for s in scenes] == ids[1000:].tolist()
    pack = {}
    manifest = []
    train_images = set(map(harray, x[:1000]))
    for group in ["teacher", "act"]:
        segments = {}
        offset = 0
        for i, seed in enumerate(plan["holdout"] if group == "teacher" else list(map(int, ids[1000:]))):
            f = (
                OUTP / "ik" / f"{seed}.json"
                if group == "teacher"
                else aliases(SOURCE) / "3072/runs/test" / f"{i:03}.json"
            )
            a = read(f)
            assert a["seed"] == seed
            if group == "teacher" and not a["success"]:
                continue
            sig = sha(f.with_suffix(".npz"))
            with np.load(f.with_suffix(".npz")) as z:
                if group == "teacher":
                    assert a["ik"] == sha(ROOT / "p2/ik.py") and a["collector"] == sha(ROOT / "p2/collect.py")
                    assert sig == a["sha256"] and seed not in ids
                    views = z["rgb"][::5]
                else:
                    assert sig == a["trace"] and a["actor_sha256"] == plan["fit"][SOURCE]
                    assert a["initial_view_sha256"] == scenes[i]["initial_view_sha256"] == harray(z["first"])
                    views = z["views"]
                    np.testing.assert_array_equal(x[1000 + i], views[0])
                    np.testing.assert_array_equal(y[1000 + i], z["states"][0, :2])
                assert harray(views[0]) not in train_images
                commands = z["actions"][: 5 * (len(views) - 1)].reshape(-1, 5, 14)
                if group == "act":
                    np.testing.assert_array_equal(commands, z["blocks"][:-1])
                assert len(commands) == len(views) - 1 and len(commands) >= 3
                segments[seed] = (offset, commands)
                offset += len(views)
                manifest.append(
                    dict(
                        source=group,
                        seed=seed,
                        views=len(views),
                        trace=sig,
                        model=a["model"],
                        initial=harray(views[0]),
                    )
                )
        query = []
        pairs = []
        for j in range(2, max(len(a) for _, a in segments.values())):
            live = [s for s, (_, a) in segments.items() if len(a) > j]
            if len(live) < 2:
                continue
            for u, v in zip(live, np.roll(live, -1), strict=True):
                query.append([u, v, j, segments[u][0] + j])
                pairs.append([segments[s][1][j - 2 : j + 1] for s in [u, v]])
        pack[group] = (np.asarray(query), np.asarray(pairs, dtype=np.float32), offset)
    assert meta["inputs"] == manifest and len(set(q["seed"] for q in manifest)) == len(manifest)
    return x, y.astype(np.float64) * 1000, ids, pack


def ridge(grid, x, y, e):
    # Dual solution. The mean feature vector and intercept are learned on this fold only.
    centered = x - x.mean(axis=0)
    norm = np.mean(np.sum(centered**2, axis=1))
    assert norm > 0
    k = centered @ centered.T / norm
    cross = (e - x.mean(axis=0)) @ centered.T / norm
    vals, vecs = np.linalg.eigh(k)
    assert vals.min() >= -1e-8
    denom = np.maximum(vals, 0)[None, :, None] + np.asarray(grid)[:, None, None]
    coefs = (vecs.T @ (y - y.mean(axis=0)))[None, :, :] / denom
    return y.mean(axis=0) + (cross @ vecs) @ coefs


def positions(plan, features, x, y, ids):
    trials = []
    aggregate = []
    tuning = []
    labels = {"mean": None, "rgb28": x.reshape(len(x), 28, 4, 28, 4, 3).mean(axis=(2, 4)).reshape(len(x), -1)}
    for key in ENCODERS:
        with np.load(features / f"{key}.npz") as z:
            labels[key] = z["z"].astype(np.float64)
            assert labels[key].shape == (1050, 192) and np.isfinite(labels[key]).all()
    for n in [40, 1000]:
        splits = np.array_split(np.random.default_rng(plan["cv_seed"]).permutation(n), 5)
        for key, X in labels.items():
            penalty = None
            if X is None:
                out = np.tile(y[:n].mean(axis=0), (50, 1))
            else:
                losses = np.zeros(len(plan["grid"]))
                for test in splits:
                    train = np.setdiff1d(np.arange(n), test)
                    preds = ridge(plan["grid"], X[train], y[train], X[test])
                    losses += np.sum((preds - y[test][None]) ** 2, axis=(1, 2))
                penalty = plan["grid"][int(np.argmin(losses))]
                for l, loss in zip(plan["grid"], losses, strict=True):
                    tuning.append(
                        dict(
                            labels=n,
                            encoder=key,
                            penalty=l,
                            cv_mse_mm2=round(float(loss / n), 6),
                            selected=(l == penalty),
                        )
                    )
                out = ridge([penalty], X[:n], y[:n], X[1000:])[0]
            delta = out - y[1000:]
            errors = np.linalg.norm(delta, axis=1)
            assert len(errors) == 50 and np.isfinite(errors).all()
            for i, (pair, score) in enumerate(zip(out, errors, strict=True)):
                trials.append(
                    dict(
                        labels=n,
                        encoder=key,
                        seed=int(ids[1000 + i]),
                        x_mm=y[1000 + i, 0],
                        y_mm=y[1000 + i, 1],
                        estimated_x_mm=pair[0],
                        estimated_y_mm=pair[1],
                        distance_mm=score,
                    )
                )
            aggregate.append(
                dict(
                    labels=n,
                    encoder=key,
                    penalty=penalty,
                    n=50,
                    median_mm=round(float(np.median(errors)), 3),
                    mean_mm=round(float(errors.mean()), 3),
                    rmse_mm=round(float(np.sqrt(np.mean(errors**2))), 3),
                )
            )
    return aggregate, trials, tuning


def forwards(features, pack):
    controls = []
    outcomes = [read(aliases(SOURCE) / "3072/runs/test" / f"{i:03}.json") for i in range(50)]
    passed = [q["seed"] for q in outcomes if q["success"]]
    assert len(passed) == 47
    trials = []
    summary = []
    for tag in FUTURE:
        for key, (query, commands, count) in pack.items():
            with np.load(features / f"{tag}_{key}.npz") as z:
                np.testing.assert_array_equal(query, z["query"])
                np.testing.assert_array_equal(commands, z["commands"])
                assert z["trajectory_z"].shape == (count, 192)
                now = query[:, 3]
                np.testing.assert_array_equal(z["current"], z["trajectory_z"][now])
                np.testing.assert_array_equal(z["future"], z["trajectory_z"][now + 1])
                if key == "act":
                    with np.load(features / f"{tag}.npz") as v:
                        first = now[query[:, 2] == 2] - 2
                        assert len(first) == 50
                        np.testing.assert_allclose(
                            z["trajectory_z"][first], v["z"][-50:], atol=1e-4, rtol=1e-4
                        )
                actual = z["future"].astype(np.float64)
                estimates = [z[k] for k in ("predicted", "current", "swapped")]
                assert all(p.shape == actual.shape == (len(query), 192) for p in estimates)
                mse = np.column_stack([np.mean((p - actual) ** 2, axis=1) for p in estimates])
                assert np.isfinite(mse).all()
            selectors = {"all": np.ones(len(query), dtype=bool), "first_10_predictions": query[:, 2] < 12}
            if key == "act":
                selectors.update(
                    native_success=np.isin(query[:, 0], passed), timeout=~np.isin(query[:, 0], passed)
                )
            for name, selected in selectors.items():
                scenes = np.unique(query[selected, 0])
                a, b, c = mse[selected].sum(0)
                if name == "first_10_predictions":
                    assert selected.sum() == 10 * len(scenes)
                base = np.asarray([mse[selected & (query[:, 0] == s)].sum(0) for s in scenes])
                assert np.all(base[:, 1:] > 0)
                controls.append(
                    dict(
                        encoder=tag,
                        source=key,
                        subset=name,
                        n=len(scenes),
                        windows=int(selected.sum()),
                        vs_copy=round(float(a / b), 5),
                        vs_swapped=round(float(a / c), 5),
                        wins_copy=int((base[:, 0] < base[:, 1]).sum()),
                        median_vs_copy=round(float(np.median(base[:, 0] / base[:, 1])), 5),
                        prediction_sse_share=round(float(a / mse[:, 0].sum()), 5),
                    )
                )
            scene = []
            for seed in np.unique(query[:, 0]):
                idx = query[:, 0] == seed
                a, b, c = mse[idx].mean(axis=0)
                scene.append([a, b, c])
                trials.append(
                    dict(
                        encoder=tag,
                        source=key,
                        seed=int(seed),
                        windows=int(idx.sum()),
                        predictor=a,
                        copy=b,
                        swapped=c,
                    )
                )
            scene = np.array(scene)
            a, b, c = mse.mean(axis=0)
            summary.append(
                dict(
                    encoder=tag,
                    source=key,
                    n=len(scene),
                    windows=len(query),
                    vs_copy=round(float(a / b), 5),
                    vs_swapped=round(float(a / c), 5),
                    wins_copy=int((scene[:, 0] < scene[:, 1]).sum()),
                    wins_swapped=int((scene[:, 0] < scene[:, 2]).sum()),
                )
            )
    return summary, trials, controls


def run(where, features=FEATURES):
    plan = check()
    x, y, ids, pack = verify(plan, features)
    loc, trials, cv = positions(plan, features, x, y, ids)
    future, windows, controls = forwards(features, pack)
    import action_analysis

    actions, curves = action_analysis.evaluate(where)
    table(where / "future_sensitivity.csv", controls)
    table(where / "position_probe.csv", loc)
    table(where / "position_trials.csv", trials)
    table(where / "position_cv.csv", cv)
    table(where / "future_probe.csv", future)
    table(where / "future_trials.csv", windows)
    stats = dict(
        location=loc,
        future=future,
        sensitivity=controls,
        actions=actions,
        curves=curves,
        protocol=sha(OUTP / "plan.json"),
    )
    write(where / "probe.json", stats)
    return stats
