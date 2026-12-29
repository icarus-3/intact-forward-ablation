"""Losslessly package or check all closed-loop RGB inputs, without any training trajectories."""

import argparse
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
from cases import as_sha, load_case
from design import GROUPS, digest, read, write
from locations import CACHE, PROTOCOL, SOURCES

NAMES = list(dict.fromkeys(name for name, _ in SOURCES.values()))


def key(name, what):
    # The far and primary targets intentionally share every starting image.
    return ("novel" if name == "far" and what == "view" else name) + "-" + what


def restore(name, protocol=PROTOCOL):
    if name not in NAMES:
        raise ValueError(name)
    with np.load(protocol / (name + ".npz"), allow_pickle=False) as d:
        data = dict(d)
    with np.load(protocol / "views.npz", allow_pickle=False) as f:
        for item in ("view", "goal"):
            x = f[key(name, item)]
            assert x.shape == (len(data["initial"]), 224, 224, 3) and x.dtype == np.uint8
            data[item] = x
    assert data["rgb_sha256"].item() == as_sha(data["view"], data["goal"])
    return data


def examples(media):
    info = read(media / "media.json")
    assert digest(media / "replays.json") == info["replay_sha256"]
    assert digest(media / "examples.npz") == info["examples_sha256"]
    with np.load(media / "examples.npz", allow_pickle=False) as f:
        data = dict(f)
    items = read(media / "replays.json")
    assert len(items) == len(data["index"]) == info["cases"]
    assert len(GROUPS) * len(items) == info["episodes"]
    frames = 0
    for j, item in enumerate(items):
        name, i = item["name"], item["index"]
        assert data["source"][j] == name and data["index"][j] == i
        assert name in NAMES and set(item["models"]) == set(GROUPS)
        assert len({row["rgb"][0] for row in item["models"].values()}) == 1
        frames += 1
        for g, movie in item["models"].items():
            with np.load(media.parent / g / "traces" / (name + ".npz"), allow_pickle=False) as f:
                assert f["first"][i] == movie["hit"]
            assert len(movie["rgb"]) == (movie["hit"] or 50) + 1
            frames += len(movie["rgb"])
        if item["tag"] in ("gain", "drop"):
            pair = [item["models"][item[k]]["hit"] > 0 for k in ("left", "right")]
            assert pair == ([False, True] if item["tag"] == "gain" else [True, False])
    assert frames == info["frames"]
    print("Matched", info["episodes"], "replayed trajectories and", frames, "frames to evaluation records.")
    return items, data


def frame_pixels(uri):
    from PIL import Image
    import base64
    import io

    scheme, payload = uri.split(",", 1)
    assert scheme == "data:image/webp;base64"
    with Image.open(io.BytesIO(base64.b64decode(payload, validate=True))) as im:
        assert im.format == "WEBP" and im.size == (224, 224)
        return np.array(im)


def verify_views(protocol=PROTOCOL, decode=False):
    checked = 0
    info = read(protocol / "views.json")
    path = protocol / "views.npz"
    assert digest(path) == info["sha256"]
    with np.load(path, allow_pickle=False) as f:
        assert sorted(f.files) == sorted({key(k, v) for k in NAMES for v in ("view", "goal")})
    media = protocol.parent / "media"
    items, samples = examples(media) if (media / "media.json").exists() else ([], {})
    if decode and not items:
        raise ValueError("Replay evidence is required for --decode")
    for name in NAMES:
        d = restore(name, protocol)
        checked += len(d["view"])
        for j, case in enumerate(items):
            if case["name"] != name:
                continue
            i = case["index"]
            for key_ in ["view", "goal", "initial", "target", "reset_seed", "history"]:
                np.testing.assert_array_equal(d[key_][i], samples[key_][j])
            assert d["episode"][i] == case["episode"] and d["start"][i] == case["start"]
            assert int(d["horizon"]) == case["horizon"]
            if decode:
                np.testing.assert_array_equal(frame_pixels(case["goal"]), d["goal"][i])
                for row in case["models"].values():
                    np.testing.assert_array_equal(frame_pixels(row["rgb"][0]), d["view"][i])
                    for image in row["rgb"][1:]:
                        frame_pixels(image)
    assert checked == info["pairs"] and info["arrays"] == 15
    print("Identical RGB inputs for", checked, "view/goal pairs across", len(NAMES), "sources.")


def pack():
    assert PROTOCOL.is_dir()
    path = PROTOCOL / "views.npz"
    if path.exists() or (PROTOCOL / "views.json").exists():
        raise FileExistsError("Views already present. Use without --pack to verify.")
    saved = set()
    pairs = 0
    tmp = path.with_suffix(".building")
    with ZipFile(tmp, mode="x", compression=ZIP_DEFLATED, compresslevel=5) as z:
        for name in NAMES:
            data = load_case(name)
            pairs += len(data["initial"])
            for what in ("view", "goal"):
                k = key(name, what)
                if k in saved:
                    assert name == "far" and what == "view"
                    assert np.array_equal(np.load(CACHE / (k + ".npy"), mmap_mode="r"), data[what])
                    continue
                saved.add(k)
                z.write(CACHE / (k + ".npy"), k + ".npy")
            print("Packed", name, flush=True)
    tmp.replace(path)
    write(PROTOCOL / "views.json", dict(pairs=pairs, arrays=len(saved), sha256=digest(path)))
    print("Compressed bytes", path.stat().st_size)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pack", action="store_true")
    p.add_argument(
        "--decode", action="store_true", help="Decode every WebP frame and check keyframes (Pillow)"
    )
    p.add_argument("--protocol", type=Path, default=PROTOCOL)
    args = p.parse_args()
    if args.pack:
        assert args.protocol == PROTOCOL
        pack()
    verify_views(args.protocol, args.decode)
