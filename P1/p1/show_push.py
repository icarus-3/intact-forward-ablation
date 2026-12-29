"""Replay selected recorded controls against fresh fixed scenarios for the offline viewer.
Selection is described for every example. Never used to compute the aggregate rates.
"""

import argparse
import gc
import json
import numpy as np
from check_push import P1, CROSS, SEEDS, SIX, A8, verify, base, read, write, digest
from locations import SOURCES, GEOMS, PROTOCOL
from views import restore


def folders(seed, test, preview):
    t = CROSS / str(seed)
    native = base(seed)
    frozen = P1 / "frozen" / str(seed)
    included = {"BB": native / "B", "DD": native / "D"}
    for code in ["BD", "DB", "BD_lin", "DB_lin"]:
        included[code] = t / code
    if not preview:
        included.update({f"frozen_{g}": frozen / g for g in "BD"})
    if test in ("novel", "cold", "far"):
        included["EE"] = native / "E"
    return included


def displacement(ds):
    return np.linalg.norm(ds["target"][:, 2:4] - ds["initial"][:, 2:4], axis=1)


def selection(seed, preview):
    def data(k):
        with np.load(PROTOCOL / (k + ".npz")) as f:
            return dict(f)

    # Matched primary, cold, and far scenes across all seeds. No prediction or outcome
    # is used for either these or the matched shape triplet.
    n = data("novel")
    mask = verify.validity(n)
    move = displacement(n)

    def median(where):
        w = np.flatnonzero(where)
        return int(w[np.abs(move[w] - np.median(move[w])).argmin()])

    first = median(mask)
    radii = np.stack([displacement(data(g)) for g in GEOMS])
    ix = int(np.linalg.norm(radii - np.median(radii, axis=1, keepdims=True), axis=0).argmin())
    chosen = [(side, first, "typical", "BB", "DD") for side in ("novel", "cold", "far")]
    chosen += [(side, ix, "typical", "BB", "DD") for side in GEOMS]
    # Additional directional examples on novel. Only for visual inspection.
    dirs = folders(seed, "novel", preview)
    outcome = {}
    for g, p in dirs.items():
        with np.load(p / "traces/novel.npz") as d:
            outcome[g] = d["first"] > 0
    possibilities = [("BD", "BD_lin", "BD_gain"), ("DB", "DB_lin", "DB_gain")]
    if not preview:
        possibilities.extend([("frozen_B", "frozen_D", "f_gain"), ("frozen_D", "frozen_B", "f_loss")])
    for a, b, tag in possibilities:
        subset = mask & ~outcome[a] & outcome[b]
        if subset.any():
            chosen.append(("novel", median(subset), tag, a, b))
    return chosen


def render(seed, preview):
    from replay import replay, data_url

    target = P1 / ("preview" if preview else "media") / str(seed)
    target.mkdir(parents=True, exist_ok=True)
    chosen = selection(seed, preview)
    items = [None] * len(chosen)
    n = 0
    steps = 0
    for source in dict.fromkeys(SOURCES[t][0] for t, *_ in chosen):
        worlds = restore(source)
        for test in [t for t in SIX if SOURCES[t][0] == source]:
            slots = [j for j, x in enumerate(chosen) if x[0] == test]
            if not slots:
                continue
            for j in slots:
                _, i, tag, a, b = chosen[j]
                items[j] = dict(
                    test=test,
                    index=i,
                    tag=tag,
                    left=a,
                    right=b,
                    seed=seed,
                    episode=int(worlds["episode"][i]),
                    offset=int(worlds["start"][i]),
                    horizon=int(worlds["horizon"]),
                    models={},
                    goal=data_url(worlds["goal"][i]),
                )
            for label, path in folders(seed, test, preview).items():
                trial = path / "traces" / (test + ".npz")
                file_sha = digest(trial)
                sim = read(path / "simulation" / (test + ".json"))
                assert file_sha == read(trial.with_suffix(".json"))["trace_sha256"] == sim["trace_sha256"]
                with np.load(trial) as d:
                    parsed = {k: d[k] for k in ("first", "actions", "states")}
                for j in slots:
                    i = items[j]["index"]
                    frames = replay(source, worlds, i, parsed)
                    items[j]["models"][label] = dict(**frames, source=file_sha)
                    n += 1
                    steps += len(frames["rgb"])
            print("Replay", seed, test, len(slots), n, steps, flush=True)
        del worlds
        gc.collect()
    dest = target / "recorded.json"
    dest.write_text(json.dumps(items, separators=(",", ":")) + "\n")
    write(
        target / "cases.json",
        dict(
            seed=seed,
            preview=preview,
            scenarios=len(chosen),
            trajectories=n,
            frames=steps,
            sha256=digest(dest),
        ),
    )
    verify_media(seed, preview)


def verify_media(seed, preview=False, full_decode=False):
    from views import frame_pixels, key

    parent = P1 / ("preview" if preview else "media") / str(seed)
    meta = read(parent / "cases.json")
    assert digest(parent / "recorded.json") == meta["sha256"]
    chosen = selection(seed, preview)
    items = read(parent / "recorded.json")
    assert meta["preview"] == preview and len(items) == len(chosen) == meta["scenarios"]
    n = steps = 0
    for j, (t, i, tag, a, b) in enumerate(chosen):
        item = items[j]
        assert (t, i, tag, a, b) == tuple(item[x] for x in ["test", "index", "tag", "left", "right"])
        models = item["models"]
        all_paths = folders(seed, t, preview)
        assert list(models) == list(all_paths)
        assert len({z["rgb"][0] for z in models.values()}) == 1
        if tag != "typical":
            assert models[a]["hit"] == 0 and models[b]["hit"] > 0 and t == "novel"
        for name, row in models.items():
            path = all_paths[name] / "traces" / (t + ".npz")
            assert digest(path) == row["source"]
            with np.load(path) as d:
                assert row["hit"] == d["first"][i]
            assert len(row["rgb"]) == (row["hit"] or 50) + 1
            if full_decode:
                for uri in row["rgb"]:
                    frame_pixels(uri)
            n += 1
            steps += len(row["rgb"])
    if full_decode:
        with np.load(A8 / "protocol/views.npz") as d:
            for source in dict.fromkeys(SOURCES[k["test"]][0] for k in items):
                for what in ["goal", "view"]:
                    frames = d[key(source, what)]
                    for item in items:
                        if SOURCES[item["test"]][0] == source:
                            uri = item["goal"] if what == "goal" else item["models"]["BB"]["rgb"][0]
                            np.testing.assert_array_equal(frames[item["index"]], frame_pixels(uri))
                    del frames
    assert meta["trajectories"] == n and meta["frames"] == steps
    print("Verified", seed, len(chosen), n, steps, flush=True)
    return items


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--preview", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    for seed in a.seeds:
        if a.check:
            verify_media(seed, a.preview, True)
        else:
            render(seed, a.preview)
