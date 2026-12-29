"""Replay selected commands in fresh simulators and verify every state before encoding raw RGB frames."""

import argparse
import json
import sys
from pathlib import Path
import numpy as np
from design import ROOT, RESULTS, GROUPS, read, write, digest
from locations import GEOMS, PROTOCOL, SOURCES
from cases import load_case
from cases import save_npz
from physics import reset

sys.path.insert(0, str(ROOT))
from p0.replays import data_url  # noqa: E402


def trials(base):
    with np.load(PROTOCOL / "novel.npz") as source:
        delta = source["initial"] - source["target"]
    displacement = np.linalg.norm(delta[:, 2:4], axis=1)
    motion = (displacement >= 20) | (np.abs((delta[:, 4] + np.pi) % (2 * np.pi) - np.pi) >= np.pi / 9)
    hits = {}
    for g in GROUPS:
        with np.load(base / g / "traces/novel.npz") as f:
            hits[g] = f["first"] > 0
    selected = []
    for left, right in [("G", "E"), ("B", "D"), ("A", "C"), ("F", "H")]:
        for tag, where in [("gain", ~hits[left] & hits[right]), ("drop", hits[left] & ~hits[right])]:
            idx = np.flatnonzero(motion & where)
            if not len(idx):
                continue
            i = idx[np.argmin(np.abs(displacement[idx] - np.median(displacement[idx])))]
            selected.append(("novel", int(i), left, right, tag))
    if selected:
        selected.append(("far", selected[0][1], selected[0][2], selected[0][3], "far"))
    # Select the paired geometry case by movement only, without conditioning on any model's scores.
    radii = []
    for name in GEOMS:
        with np.load(PROTOCOL / (name + ".npz")) as d:
            radii.append(np.linalg.norm(d["target"][:, 2:4] - d["initial"][:, 2:4], axis=1))
    radii = np.array(radii)
    joint = np.argmin(np.linalg.norm(radii - np.median(radii, axis=1, keepdims=True), axis=0))
    for name in GEOMS:
        selected.append((name, int(joint), "G", "E", "shape"))
    return selected


def replay(source, source_case, i, trace):
    s = source_case["initial"][i]
    end = source_case["target"][i]
    env = reset(source, s, end, source_case["reset_seed"][i])
    frames = [data_url(source_case["view"][i])]
    hit = int(trace["first"][i])
    total = hit or 50
    actions = trace["actions"][i]
    try:
        for j in range(total):
            obs, _, done, trunc, _ = env.step(actions[j].copy())
            assert not trunc and bool(done) == bool(hit and j + 1 == hit)
            np.testing.assert_allclose(obs["state"], trace["states"][i, j + 1], rtol=0, atol=1e-7)
            frames.append(data_url(env.render().copy()))
    finally:
        env.close()
    return {"hit": hit, "rgb": frames}


def render(base=RESULTS):
    out = base / "media"
    out.mkdir(parents=True, exist_ok=True)
    selection = trials(base)
    items = [None] * len(selection)
    examples = []
    for name in dict.fromkeys(item[0] for item in selection):
        src, cold = SOURCES[name]
        data = load_case(src)
        indices = [j for j, v in enumerate(selection) if v[0] == name]
        for j in indices:
            _, i, a, b, case = selection[j]
            items[j] = {
                "name": name,
                "index": i,
                "left": a,
                "right": b,
                "tag": case,
                "start": int(data["start"][i]),
                "episode": int(data["episode"][i]),
                "horizon": int(data["horizon"]),
                "goal": data_url(data["goal"][i]),
                "models": {},
            }
            examples.append(
                {k: data[k][i] for k in ["view", "goal", "initial", "target", "reset_seed", "history"]}
            )
            assert not cold or np.all(data["history"][i] == 0)
        for g in GROUPS:
            file = base / g / "traces" / name
            assert digest(file.with_suffix(".npz")) == read(file.with_suffix(".json"))["trace_sha256"]
            with np.load(file.with_suffix(".npz")) as z:
                trace = {k: z[k] for k in ("first", "states", "actions")}
            for j in indices:
                items[j]["models"][g] = replay(src, data, selection[j][1], trace)
        print("Verified recorded simulator states", name, len(indices) * len(GROUPS), "episodes", flush=True)
    for item in items:
        assert len({v["rgb"][0] for v in item["models"].values()}) == 1
    assert list(dict.fromkeys(i["name"] for i in items)) == [
        i["name"] for j, i in enumerate(items) if j == 0 or i["name"] != items[j - 1]["name"]
    ]
    examples_file = out / "examples.npz"
    save_npz(
        examples_file,
        **{k: np.stack([part[k] for part in examples]) for k in examples[0]},
        source=np.array([name for name, *rest in selection]),
        index=np.array([i for _, i, *rest in selection]),
    )
    path = out / "replays.json"
    path.write_text(json.dumps(items, separators=(",", ":")) + "\n")
    write(
        out / "media.json",
        dict(
            examples_sha256=digest(examples_file),
            replay_sha256=digest(path),
            cases=len(selection),
            episodes=len(selection) * len(GROUPS),
            state_atol=1e-7,
            frames=sum(sum(len(row["rgb"]) for row in case["models"].values()) + 1 for case in items),
        ),
    )
    print("Saved replay evidence", path.stat().st_size, "bytes")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=RESULTS)
    render(p.parse_args().data)
