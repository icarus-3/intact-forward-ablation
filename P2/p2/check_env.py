"""Verify the vendor image and the isolated simulation runtime. Fail before large jobs."""

import argparse, os, sys, platform, time, shutil
from pathlib import Path
import numpy as np
import torch, torchvision
from common import ROOT, TASK, sha, read, write, P1, OUT, S1, metadata
from upstream import implementation, locked
import cv2


def train(n):
    from tiny import build
    from rt_joint import hash_weights

    assert sys.version_info[:2] == (3, 12) and torch.version.cuda == "12.8"
    assert torch.__version__.split("+")[0] == "2.9.1" and torchvision.__version__.split("+")[0] == "0.24.1"
    assert cv2.__version__ == "4.13.0" and np.__version__ == "2.2.6"
    assert torch.cuda.device_count() >= n and n > 0
    gpus = []
    for j in range(n):
        with torch.cuda.device(j):
            assert torch.cuda.is_bf16_supported()
            p = torch.cuda.get_device_properties(j)
            assert p.total_memory > 7 * 1024**3
            a = torch.ones((128, 128), device=f"cuda:{j}", dtype=torch.bfloat16)
            assert ((a @ a) == 128).all().item()
            gpus.append(dict(slot=j, name=p.name, sm=[p.major, p.minor], vram_mib=p.total_memory // 2**20))
    ref = read(P1 / TASK / "clean/3072/B/settings.json")
    init = hash_weights(build(3072).state_dict())
    assert (
        init == ref["init"]
        and sha(S1 / "train.npz") == ref["data_sha256"]
        and sha(S1 / "goals.npz") == ref["goal_sha256"]
    )
    return dict(gpus=gpus, init=init, staging_gib=round(shutil.disk_usage(ROOT).free / (2**30), 1))


def sim():
    import sapien
    from rt_audit import replay_physics
    from gate import original
    from rt_adapter import make, rgb
    from rt_data import sha as pixels
    from rt_expert import measure
    from scene_ids import scene_ids

    assert sys.version_info[:2] == (3, 10) and not torch.cuda.is_available()
    assert torch.__version__ == "2.9.1+cpu" and torchvision.__version__ == "0.24.1+cpu"
    assert sapien.__version__ == "3.0.3" and np.__version__ == "1.26.4" and cv2.__version__ == "4.11.0"
    r = original("B")
    reference = read(r / "runs/test/001.json")
    out = replay_physics(reference, r)
    assert out["success"] and out["n_actions"] == 149 and out["max_error"] == 0
    scenes = scene_ids(TASK, "test")
    e = make(TASK, scenes[0]["seed"], False)
    try:
        assert (
            pixels(rgb(e)) == scenes[0]["initial_view_sha256"]
            and pixels(measure(e)) == scenes[0]["initial_state_sha256"]
        )
    finally:
        e.close_env(clear_cache=False)
    outside = sorted(
        {
            Path(line.split()[-1]).name
            for line in Path("/proc/self/maps").read_text().splitlines()
            if ".so" in line
            and "/" in line.split()[-1]
            and not line.split()[-1].startswith(str(ROOT / "runtime"))
        }
    )
    return dict(sapien=sapien.__version__, physics=out, reset=True, other_libs=outside)


def transfer():
    from evaluate import Agent, check
    from rt_roll import execute
    import gc

    tests = []
    for tag in ("startup_B", "startup_D", "startup_ACT", "startup_DP"):
        a = Agent(tag, 3072)
        assert a.fit["steps"] == 5
        a.reset(0)
        execute(a, "fixture", 0)
        q = check(a, "fixture", 0, True)
        assert q["commands"] == 15 and q["decisions"] == 3
        tests.append(
            dict(
                tag=tag,
                trace=q["trace"],
                actor=q["actor_sha256"],
                commands=q["commands"],
                feedback=q["decisions"],
            )
        )
        del a
        gc.collect()
    return dict(executed=tests)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["train", "sim", "transfer"])
    p.add_argument("--cards", type=int, default=1)
    a = p.parse_args()
    torch.set_num_threads(1)
    assert platform.machine() == "x86_64" and platform.system() == "Linux" and sys.flags.optimize == 0
    assert os.environ.get("P2_PORTABLE") == "1"
    for k in ["lerobot", "diffusers", "resnet18"]:
        locked(k)
    assert implementation("act").ACT and implementation("diffusion").DiffusionModel
    t = time.monotonic()
    info = train(a.cards) if a.mode == "train" else sim() if a.mode == "sim" else transfer()
    out = dict(
        mode=a.mode,
        environment=metadata(),
        numpy=np.__version__,
        cv2=cv2.__version__,
        torchvision=torchvision.__version__,
        seconds=round(time.monotonic() - t, 3),
        **info,
    )
    write(OUT / "startup" / f"{a.mode}.json", out)
    print("CHECKED", out, flush=True)


if __name__ == "__main__":
    main()
