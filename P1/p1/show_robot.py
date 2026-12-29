"""Create lossless visual excerpts from the actual observed control frames in trial logs."""

from __future__ import annotations
import argparse
import base64
import io
import json
import numpy as np
from check_push import SEEDS, P1, read, digest, write
from rt_tables import RT, sha


def view(frame):
    from PIL import Image

    assert frame.dtype == np.uint8 and frame.shape in [(112, 112, 3), (240, 320, 3)]
    with io.BytesIO() as b:
        Image.fromarray(frame).save(b, format="WEBP", lossless=True, method=3)
        raw = b.getvalue()
    np.testing.assert_array_equal(np.asarray(Image.open(io.BytesIO(raw))), frame)
    return "data:image/webp;base64," + base64.b64encode(raw).decode()


def story(root, split, seed, idx, identifier):
    path = root / "runs" / split / f"{idx:03d}.npz"
    info = read(path.with_suffix(".json"))
    assert info["trace"] == digest(path) and info["index"] == idx
    assert info["training_seed"] == seed and info["split"] == split
    assert info["predictor_calls"] == 0 and info["feedback_interval"] == 5
    with np.load(path) as stream:
        assert info["initial_view_sha256"] == sha(stream["first"])
        n = info["commands"]
        vis = stream["views"]
        assert len(vis) == info["decisions"] == (n + 4) // 5
        gallery = [view(x) for x in vis] + [view(stream["final"])]
    record = {
        k: info[k]
        for k in (
            "task",
            "trace",
            "goal_id",
            "goal_sha256",
            "training_seed",
            "seed",
            "start",
            "initial_state_sha256",
            "initial_view_sha256",
            "success",
            "contact",
            "contact_closed",
            "grasp",
            "max_lift",
            "commands",
        )
    }
    return dict(**record, key=identifier, frames=gallery)


def direct(task, seed, g, experiment="clean"):
    return RT / task / experiment / str(seed) / g


def variants(task, seed, extra):
    models = {g: (seed, direct(task, seed, g)) for g in "BD"}
    if extra:
        guided = RT / "guided" / task
        models["P"] = (0, guided / "reference/0000/P")
        for g in "BD":
            models[g + "r"] = (seed, guided / "residual" / str(seed) / g)
    return models


def choose(task, extra, seeds=SEEDS):
    specs = [(seeds[0], 0, "start", "B", "D")]
    seen = {(seeds[0], 0)}
    by_pair = {}
    for s in seeds:
        paths = variants(task, s, extra)
        for i in range(50):
            by_pair[s, i] = {
                g: read(p / "runs/test" / f"{i:03d}.json")["success"] for g, (t, p) in paths.items()
            }
    for typ, a, b in [("direct", "B", "D")] + ([("guide", "Br", "Dr")] if extra else []):
        for tag, x, y in [("gain", a, b), ("loss", b, a)]:
            for key, result in by_pair.items():
                if key in seen or result[x] or not result[y]:
                    continue
                seen.add(key)
                specs.append((*key, typ + "_" + tag, a, b))
                break
    if extra and not any(row[2].startswith("guide") for row in specs):
        for key, result in by_pair.items():
            if key in seen or not (result["P"] or result["Br"] or result["Dr"]):
                continue
            seen.add(key)
            specs.append((*key, "guide_any", "P", "Dr"))
            break
    return specs


def package(task, seed, i, tag, a, b, paths, split):
    block = {g: story(p, split, t, i, g) for g, (t, p) in paths.items()}
    first = block[a]
    for entry in block.values():
        for k in ["goal_id", "goal_sha256", "seed", "start", "initial_state_sha256", "initial_view_sha256"]:
            assert first[k] == entry[k]
        assert entry["frames"][0] == first["frames"][0]
    bank = dict(np.load(RT / task / "data/goals.npz"))
    goal = bank["goals"][bank["train_ids"].tolist().index(first["goal_id"])]
    assert sha(goal) == first["goal_sha256"]
    return dict(
        task=task,
        training_seed=seed,
        scene=first["seed"],
        index=i,
        goal=view(goal),
        split=split,
        tag=tag,
        left=a,
        right=b,
        models=block,
    )


def main(tasks, extra):
    out = P1 / "media/robotwin"
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for task in tasks:
        guided = task in extra
        for s, i, tag, a, b in choose(task, guided):
            records.append(package(task, s, i, tag, a, b, variants(task, s, guided), "test"))
    path = out / "episodes.json"
    path.write_text(json.dumps(records, separators=(",", ":")) + "\n")
    count = sum(len(q["models"]) for q in records)
    total = sum(len(row["frames"]) for q in records for row in q["models"].values())
    d = dict(
        examples=len(records),
        trajectories=count,
        frames=total,
        sha256=digest(path),
        tasks=tasks,
        guided=extra,
    )
    write(out / "manifest.json", d)
    print(d)
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", nargs="+", default=["adjust_bottle", "grab_roller"])
    p.add_argument("--guided", nargs="*", default=[])
    a = p.parse_args()
    main(a.tasks, a.guided)
