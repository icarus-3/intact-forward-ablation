"""Prepare a separated local preflight folder or a deployable offline tree. No net access."""

from pathlib import Path
import argparse, shutil, os
from common import ROOT, P1, TASK, SEEDS, sha, aliases, read, OUT, data_path
from gate import original
from lock import RULES


def skip(n):
    return n.startswith(".") or n == "__pycache__" or n.endswith((".part", ".tmp", ".temp", ".pyc", ".pyo"))


def stage(out, mode="smoke", links=True):
    out.mkdir(parents=True, exist_ok=False)

    def include(rel):
        path = ROOT / rel
        assert path.exists(), path
        dest = out / rel
        dest.parent.mkdir(parents=True, exist_ok=True)

        def put(f, d):
            src = Path(f)
            dst = Path(d)
            if src.is_symlink():
                assert not src.readlink().is_absolute() and src.resolve().is_relative_to(ROOT)
                dst.symlink_to(src.readlink())
            elif links:
                os.link(src, dst)
            else:
                shutil.copy2(src, dst)

        if path.is_dir():
            shutil.copytree(
                path, dest, copy_function=put, symlinks=True, ignore=lambda d, ns: [n for n in ns if skip(n)]
            )
        else:
            put(path, dest)

    def add(p):
        include(p.relative_to(ROOT))

    for rel in [
        "runtime/train" if mode == "train" else "runtime",
        "p2",
        "p2vendor",
        "results/a8/B/model/config.yaml",
        "SADL/LICENSE",
        "SADL/NOTICE.md",
        "SADL/third_party/LeWM-MIT-LICENSE.txt",
        "SADL/src/protocol.py",
        "SADL/src/model/shared_model.py",
        "SADL/src/model/jepa.py",
        "SADL/src/model/module.py",
        "SADL/src/model/collapse_study",
        "robot/RoboTwin/LICENSE",
        "robot/RoboTwin/data/decode_image_bit.py",
        "robot/RoboTwin/README.md",
        "robot/RoboTwin/env_cfg",
        "robot/RoboTwin/envs",
        "robot/RoboTwin/assets/embodiments/aloha-agilex",
        "robot/RoboTwin/assets/files",
        "robot/RoboTwin/assets/objects/102_roller",
        "robot/demonstrations/grab_roller",
        "robot/expert/grab_roller",
        "results/p2/design.json",
        "results/p2/env310.txt",
        "results/p2/env312.txt",
    ]:
        if (
            mode == "train"
            and rel.startswith("robot/")
            and rel not in ("robot/RoboTwin/LICENSE", "robot/RoboTwin/README.md")
        ):
            continue
        include(rel)
    for file in [
        "rt_data",
        "rt_adapter",
        "scene_ids",
        "rt_audit",
        "rt_roll",
        "rt_expert",
        "rt_joint",
        "rt_guided_roll",
        "rt_prior_data",
    ]:
        include(f"p1/{file}.py")
    for f in [
        P1 / TASK / "data",
        P1 / TASK / "scenes",
        P1 / "guided" / TASK / "data/prior.npz",
        P1 / "guided" / TASK / "data/prior.json",
    ]:
        add(f)
    for seed in SEEDS:
        for g in "BD":
            f = original(g, seed)
            for name in [
                "settings.json",
                "actor.pt",
                "fit.json",
                "metrics.jsonl",
                "config.yaml",
                "audit_test.json",
                "runs/test",
            ]:
                if mode != "train" or name == "settings.json":
                    add(f / name)
    f = original("P")
    for name in ["binding.json", "audit_test.json", "runs/test"]:
        add(f / name)
    for tags in RULES["lists"].values():
        paths = [aliases(tag) / "protocol.json" for tag in tags if (aliases(tag) / "protocol.json").is_file()]
        assert len(paths) == 1
        add(paths[0])
    if mode != "smoke":
        extras(out, include, add, mode)
    (out / "PACKAGE").write_text(mode + "\n")
    for f in out.rglob("*"):
        if f.is_symlink():
            assert not f.readlink().is_absolute() and f.is_file() and f.resolve().is_relative_to(out), f
    print("STAGED", mode, flush=True)


def manifest(out):
    files = sorted(
        (f for f in out.rglob("*") if f.is_file() and not f.is_symlink() and f != out / "MANIFEST.sha256"),
        key=lambda f: f.relative_to(out).as_posix(),
    )
    with (out / "MANIFEST.sha256").open("w") as fp:
        for f in files:
            name = str(f.relative_to(out))
            assert not any(x in name for x in ("\\", "\r", "\n"))
            fp.write(sha(f) + "  " + name + "\n")
    print("MANIFEST", len(files), flush=True)


def extras(out, include, add, mode):
    from gate import validate
    from budget import CELLS

    decision = validate()
    add(OUT / "normal.json")
    add(aliases(decision["tag"]) / str(decision["seed"]))
    for tag in CELLS:
        add(aliases(tag) / "protocol.json")
    for ds in ("ik_s1", "ik_s5", "corrected"):
        f = data_path(ds)
        if mode == "partial" and not (f / "data.json").is_file():
            continue
        for name in ("data.json", "goals.npz", "train.npz"):
            add(f / name)
        if ds != "corrected":
            for g in "BD":
                add(aliases(ds + "_" + g) / "protocol.json")
    for f in ("plan.json", "branch.json", "scenes_train.json", "scenes_test.json", "train"):
        p = OUT / "recovery" / f
        if mode == "partial" and f == "train":
            continue
        add(p)
    if mode == "cloud":
        for name in ("train", "protocol.json", "detector.json", "scenes.json"):
            add(OUT / "retry" / name)
    # The changing data and the original P1 references are kept alongside their own manifests.
    # Files used as sources in the training run are all inside this directory.
    for a in ("ik_s1", "ik_s5", "corrected"):
        path = out / "data/p2" / a
        if path.exists():
            d = read(path / "data.json")
            assert sha(path / "train.npz") == d["data_sha256"] and sha(path / "goals.npz") == d["goal_sha256"]
    if (ROOT / "p2/START.md").is_file():
        shutil.copy2(ROOT / "p2/START.md", out / "README.md")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--mode", choices=["smoke", "partial", "cloud", "train"], default="smoke")
    p.add_argument("--copy", action="store_true")
    a = p.parse_args()
    assert a.name.replace("-", "").isalnum()
    out = ROOT / "build" / a.name
    stage(out, a.mode, not a.copy)
    manifest(out)
