"""Record versions, input digests and source revisions without host identifiers or absolute paths."""

import importlib.metadata as pkg
from pathlib import Path
import platform, subprocess, hashlib, json, argparse

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/p1/runtime"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def command(args, cwd=ROOT):
    return subprocess.check_output(args, cwd=cwd, text=True).strip()


def save(name, data):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    print(name, digest(OUT / name))


def git(project, expected):
    if (project / ".git").exists():
        current = command(["git", "rev-parse", "HEAD"], project)
        assert current == expected
        assert not command(["git", "diff", "--stat", "HEAD"], project)
        return current
    return None


def versions(select):
    return {k: pkg.version(k) for k in select}


def main():
    base = versions(
        [
            "torch",
            "torchvision",
            "numpy",
            "h5py",
            "hdf5plugin",
            "transformers",
            "stable-worldmodel",
            "stable-pretraining",
            "pillow",
            "scipy",
            "gymnasium",
            "pymunk",
            "pygame",
            "hydra-core",
            "safetensors",
        ]
    )
    tag = "193a50621ddfc47a5a5f07c5a93c700b2b22fefc"
    assert git(ROOT / "SADL", tag) in (None, tag)
    card = command(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"])
    record = dict(
        python=platform.python_version(),
        system=platform.system(),
        architecture=platform.machine(),
        device=card,
        base=base,
        sadl=tag,
    )
    save("desktop.json", record)


def rt():
    robot = ROOT / "robot"
    repo = robot / "RoboTwin"
    tag = "11702113eb0ef07d57222e2de88770d020b925c5"
    assert git(repo, tag) == tag
    import cv2

    libs = versions(
        [
            "sapien",
            "mplib",
            "toppra",
            "torch",
            "h5py",
            "numpy",
            "opencv-python-headless",
            "opencv-python",
            "transforms3d",
            "scipy",
            "trimesh",
            "gymnasium",
            "pyyaml",
            "imageio",
            "pillow",
        ]
    )
    libs["cv2_active"] = cv2.__version__
    assert libs["sapien"] == "3.0.3"
    vulkan = command(["dpkg-query", "-W", "mesa-vulkan-drivers", "libvulkan1"]).splitlines()
    dirs = [
        "envs",
        "env_cfg",
        "assets/embodiments/aloha-agilex",
        "assets/objects/001_bottle",
        "assets/objects/102_roller",
    ]
    hashes = {}
    for part in dirs:
        folder = repo / part
        assert folder.is_dir()
        for f in sorted(folder.rglob("*")):
            if not f.is_file() or "__pycache__" in f.parts or f.name.startswith("."):
                continue
            if part == "envs" and f.suffix != ".py":
                continue
            hashes[str(f.relative_to(robot))] = digest(f)
    for task in ("adjust_bottle", "grab_roller"):
        d = robot / "demonstrations" / task / task / "aloha_agilex"
        ids = sorted((d / "data").glob("*.hdf5"))
        assert len(ids) == 50
        for f in ids + [d / "seed.txt"]:
            hashes[str(f.relative_to(robot))] = digest(f)
    source = robot / ".venv/lib/python3.10/site-packages"
    versions_here = sorted(
        [d.metadata["Name"] + "==" + d.version for d in pkg.distributions(path=[str(source)])], key=str.lower
    )
    save(
        "robotwin.json",
        dict(python=platform.python_version(), packages=libs, vulkan=vulkan, robotwin=tag, hashes=hashes),
    )
    (OUT / "rt-base.txt").write_text("\n".join(versions_here) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rt", action="store_true")
    if p.parse_args().rt:
        rt()
    else:
        main()
