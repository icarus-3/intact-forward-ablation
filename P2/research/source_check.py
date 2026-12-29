"""Streaming comparison of all retained raw simulator trajectories with the packaged arrays."""

from collections import Counter
from pathlib import Path
import hashlib, io, json, sys, tarfile, zipfile
import numpy as np
from readout import DST, LOCAL, ROOT, PAR, P1, TASK, HERE, read, write, sha, data_path, table, PORTABLE


def stream(path, total):
    if total == 40:
        for i in range(total):
            p = LOCAL / "data/p2/source/clean" / f"{400000 + i}.json"
            yield p.as_posix(), p.read_bytes()
            yield p.with_suffix(".npz").as_posix(), p.with_suffix(".npz").read_bytes()
        return
    with tarfile.open(path, "r|gz") as archive:
        seen = set()
        for info in archive:
            name = info.name
            p = Path(name)
            assert (
                name not in seen
                and ".." not in p.parts
                and not p.is_absolute()
                and p.parts[:4] == ("data", "p2", "source", "clean")
            )
            seen.add(name)
            if not info.isdir():
                assert (
                    info.isfile()
                    and len(p.parts) == 5
                    and p.suffix in (".json", ".npz")
                    and info.size < 12 * 1024**2
                )
                yield name, archive.extractfile(info).read()


def check(total):
    target = HERE / "preview" if total == 40 else DST / "tables"
    target.mkdir(exist_ok=True, parents=True)
    archive = (ROOT.parent if PORTABLE else DST) / "P2-teacher-source.tar.gz"
    if "--archive" in sys.argv:
        archive = Path(sys.argv[sys.argv.index("--archive") + 1]).resolve()
    path = data_path("ik_s1" if total == 40 else "ik_s5")
    stats = read(path / "data.json")
    assert len(stats["train_ids"]) == total and stats["success"] == total
    assert sha(path / "train.npz") == stats["data_sha256"] and sha(path / "goals.npz") == stats["goal_sha256"]
    forbidden = set()
    for split in ("dev", "test"):
        forbidden.update(
            q["initial_view_sha256"] for q in read(P1 / TASK / ("scenes/" + split + ".json"))["accepted"]
        )
    for split in ("train", "test"):
        forbidden.update(q["image"] for q in read(PAR / "recovery" / f"scenes_{split}.json")["accepted"])
    if (PAR / "retry/scenes.json").exists():
        forbidden.update(q["image"] for q in read(PAR / "retry/scenes.json")["accepted"])
    with np.load(path / "train.npz") as z:
        cmd = z["commands"]
        steps = z["index"]
        goals = z["goal"]
        family = z["group"]
        home = z["home"]
        low, high = z["low"], z["high"]
    with np.load(path / "goals.npz") as bank:
        endviews = bank["goals"]
        bankids = bank["train_ids"]
    assert list(bankids) == stats["train_ids"][:40]
    accepted = set(stats["train_ids"])
    if total == 1000:
        with np.load(PAR / "diagnostic/features/resets.npz") as frozen:
            reset_rgb = frozen["rgb"][:total]
            reset_xy = frozen["xy"][:total]
            assert frozen["seed"][:total].tolist() == stats["train_ids"]
    info = {}
    examples = []
    addresses = []
    cursor = 0
    w = 0
    prefix = None
    picture = hashlib.sha256()
    with zipfile.ZipFile(path / "train.npz") as pack, pack.open("rgb.npy") as rgb:
        magic = np.lib.format.read_magic(rgb)
        shape, fortran, dtype = (
            {(1, 0): np.lib.format.read_array_header_1_0, (2, 0): np.lib.format.read_array_header_2_0}[magic]
        )(rgb)
        assert shape == (stats["rows"], 112, 112, 3) and not fortran and dtype == np.dtype("uint8")
        for name, blob in stream(archive, total):
            rec = Path(name)
            if rec.name.startswith("prefix_"):
                if rec.name == f"prefix_{total}.json":
                    prefix = json.loads(blob)
                continue
            seed = int(rec.stem)
            if rec.suffix == ".json":
                assert seed not in info
                q = json.loads(blob)
                assert (
                    q["seed"] == seed
                    and q["ik"] == sha(ROOT / "p2/ik.py")
                    and q["collector"] == sha(ROOT / "p2/collect.py")
                )
                info[seed] = q
                continue
            digest = hashlib.sha256(blob).hexdigest()
            q = info[seed]
            assert q["sha256"] == digest and q["success"]
            if seed not in accepted:
                continue
            j = len(examples)
            assert stats["train_ids"][j] == seed and stats["digests"][j] == digest
            with np.load(io.BytesIO(blob)) as obj:
                images = obj["rgb"]
                poses = obj["states"]
                actual = obj["actual"]
                y = obj["actions"]
                targets = obj["commands"]
                finger = json.loads(obj["links"].item())
                first = hashlib.sha256(obj["first"].tobytes()).hexdigest()
                assert first == q["rgb0_sha"] and first not in forbidden
                if total == 1000:
                    np.testing.assert_array_equal(reset_rgb[j], images[0])
                    np.testing.assert_array_equal(reset_xy[j], poses[0, :2])
                n = q["steps"]
                assert obj["seed"] == seed and int(obj["model"]) == q["model"]
                assert n == len(y) and n + 1 == len(images) == len(poses) == len(targets) == len(
                    finger
                ) == len(actual)
                assert n > 35 and y.shape == (n, 14) and images.shape == (n + 1, 112, 112, 3)
                assert np.isfinite(y).all() and np.isfinite(poses).all() and np.isfinite(actual).all()
                assert (y >= low).all() and (y <= high).all()
                assert np.allclose(targets[1:-1], y[:-1], rtol=0, atol=2e-4)
                np.testing.assert_array_equal(targets[0], home)
                ok = (poses[:, 2] > 0.80) & (targets[:, [6, 13]] < 0.2).all(1)
                assert ok[-1] and not ok[:-1].any() and np.array_equal(ok, poses[:, 11].astype(bool))
                assert all(any(x.startswith(prefix_) for x in finger[-1]) for prefix_ in ("fl_", "fr_"))
                end = cursor + n
                if j < 40:
                    np.testing.assert_array_equal(endviews[j], images[-1])
                addresses.append(end)
                expected = np.concatenate([np.tile(home, (5, 1)), y, np.tile(y[-1], (5, 1))])
                expected = expected[np.arange(n + 1)[:, None] + np.arange(10)[None, :]]
                np.testing.assert_array_equal(cmd[cursor : end + 1], expected)
                g = slice(w, w + n - 34)
                assert (family[g] == j).all() and np.array_equal(steps[g], np.arange(cursor, end - 34))
                assert (goals[g] == addresses[stats["prototype"][j]]).all()
                picture.update(images)
                assert images.tobytes() == rgb.read(images.nbytes)
                examples.append(
                    dict(
                        number=j + 1,
                        seed=seed,
                        variant=q["model"],
                        commands=n,
                        views=len(images),
                        windows=n - 34,
                        terminal_lift_mm=round(float(poses[-1, 2] - poses[0, 2]) * 1000, 3),
                        initial_pixels=first,
                        raw_sha256=digest,
                    )
                )
                cursor = end + 1
                w += n - 34
        assert len(rgb.read(1)) == 0
    assert len(examples) == total and cursor == stats["rows"] and w == stats["windows"]
    if total == 1000:
        assert (
            prefix is not None
            and prefix["seeds"] == stats["train_ids"]
            and prefix["sha256"] == stats["digests"]
        )
        assert set(range(400000, 400000 + prefix["attempts"])) <= set(info)
        assert len(info) >= prefix["attempts"]
    result = dict(
        selected=len(examples),
        total_frames=cursor,
        commands=cursor - total,
        windows=w,
        attempts=stats["attempts"],
        variants=dict(Counter(x["variant"] for x in examples)),
        unique_pixels=len({x["initial_pixels"] for x in examples}),
        training_rgb_digest=picture.hexdigest(),
        simulator_touched_both=total,
        native_end=total,
        train_test_identical_reset_views=0,
        verified_reset_labels=total if total == 1000 else 0,
        identical_trajectory_images=True,
        identical_action_windows=True,
        raw_archive=sha(archive) if total > 40 else None,
    )
    table(target / "raw_teaching_audit.csv", examples)
    write(target / "raw_teaching_audit.json", result)
    print(result)


if __name__ == "__main__":
    check(40 if "--pilot" in sys.argv else 1000)
