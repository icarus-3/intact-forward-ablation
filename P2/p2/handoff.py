"""Transfer only the new cells between the user's own training and reference-evaluation copies."""

import argparse, tarfile, tempfile, os, shutil
from pathlib import Path
from dispatch import build
from common import OUT, ROOT, aliases, sha, read, SEEDS, data_path
from resume_eval import complete
from retained import verify


def check_cell(path, tag, seed):
    s = read(path / "fit.json")
    cfg = read(path.parent / "protocol.json")
    assert s["group"] == cfg["tag"] == tag and s["seed"] == seed and seed in cfg["seeds"]
    assert all(s[k] == cfg[k] for k in ["steps", "data_sha256", "goal_sha256"])
    assert sha(path / "weights.pt") == s["weights"]
    assert sha(path / "metrics.jsonl") == (s.get("history") or s["metrics"])
    if s["family"] == "bd":
        assert sha(path / "actor.pt") == s["export"]["actor_sha256"] and s["export"]["predictor_calls"] == 0
    ds = data_path(s["exp"])
    assert (
        s["data_sha256"] == read(ds / "data.json")["data_sha256"]
        and sha(ds / "goals.npz") == s["goal_sha256"]
    )
    return s


def pack(a):
    arch = a.file.resolve()
    files = set()
    for tag, seed, args in build(a.phase, a.seeds):
        src = aliases(tag) / str(seed)
        check_cell(src, tag, seed)
        files.add(src.parent / "protocol.json")
        for k in [
            "setup.json",
            "settings.json",
            "weights.pt",
            "actor.pt",
            "config.yaml",
            "fit.json",
            "metrics.jsonl",
        ]:
            f = src / k
            if f.is_file():
                files.add(f)
        if a.evaluated:
            complete(tag, seed)
            files.add(src / "audit_test.json")
            _, metrics = verify(tag, seed)
            dest = OUT / "hold" / tag / str(seed)
            files.add(dest / "summary.json")
            for j in metrics:
                files.update(dest / f"{j:03d}{ext}" for ext in (".npz", ".json"))
            for i in range(50):
                for ext in (".npz", ".json"):
                    files.add(src / "runs/test" / f"{i:03d}{ext}")
    arch.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(arch, "x:gz", compresslevel=1) as tar:
        for f in sorted(files):
            assert f.is_file() and not f.is_symlink()
            tar.add(f, arcname=f.relative_to(ROOT).as_posix(), recursive=False)
    print("EXPORTED", len(files), arch.name, arch.stat().st_size, sha(arch), flush=True)


def unpack(a):
    if not a.sha256 or a.sha256 != sha(a.file):
        raise ValueError("Expected transfer SHA-256 does not match")
    allowed = {(tag, str(seed)) for tag, seed, args in build(a.phase, a.seeds)}
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        base = Path(tmp)
        files = {}
        with tarfile.open(a.file, "r:gz") as tar:
            for item in tar:
                p = Path(item.name)
                parts = p.parts
                if (
                    not item.isfile()
                    or p.is_absolute()
                    or ".." in parts
                    or p in files
                    or item.size < 0
                    or item.size > 1024**3
                    or len(parts) < 5
                    or parts[:2] != ("results", "p2")
                    or parts[2] not in ("fit", "hold")
                ):
                    raise ValueError(item.name)
                if parts[2] == "hold":
                    assert len(parts) == 6 and (parts[3], parts[4]) in allowed
                    assert p.name == "summary.json" or (
                        p.suffix in (".json", ".npz")
                        and p.stem.isdigit()
                        and len(p.stem) == 3
                        and int(p.stem) < 50
                    )
                elif len(parts) == 5:
                    assert parts[4] == "protocol.json" and parts[3] in {x for x, y in allowed}
                else:
                    assert (parts[3], parts[4]) in allowed
                    if len(parts) == 6:
                        assert parts[-1] in [
                            "setup.json",
                            "settings.json",
                            "weights.pt",
                            "actor.pt",
                            "config.yaml",
                            "fit.json",
                            "metrics.jsonl",
                            "audit_test.json",
                        ]
                    else:
                        assert (
                            len(parts) == 8
                            and parts[5:7] == ("runs", "test")
                            and p.suffix in (".json", ".npz")
                            and p.stem.isdigit()
                            and int(p.stem) < 50
                        )
                dest = base / p
                dest.parent.mkdir(exist_ok=True, parents=True)
                with tar.extractfile(item) as src, dest.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
                files[p] = sha(dest)
        for t, s in allowed:
            check_cell(base / "results/p2/fit" / t / s, t, int(s))
            top = base / "results/p2"
            if (top / "fit" / t / s / "audit_test.json").exists():
                verify(t, int(s), override=top)
            else:
                assert not (top / "hold" / t / s).exists() and not (top / "fit" / t / s / "runs").exists()
        for p, digest in files.items():
            old = ROOT / p
            if old.is_symlink() or (old.exists() and sha(old) != digest):
                raise FileExistsError(f"Existing results differ: {p}")
            assert old.resolve().is_relative_to(OUT)
        for p in sorted(files, key=lambda x: x.name in ("fit.json", "audit_test.json")):
            old = ROOT / p
            if not old.exists():
                old.parent.mkdir(parents=True, exist_ok=True)
                os.link(base / p, old)
        for tag, st in sorted(allowed):
            if (aliases(tag) / st / "audit_test.json").exists():
                complete(tag, int(st))
                verify(tag, int(st))
        print("IMPORTED", len(files), "checked files")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["pack", "unpack"])
    p.add_argument("phase", choices=["short", "official", "endpoints", "middle"])
    p.add_argument("file", type=Path)
    p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=[3073, 3074])
    p.add_argument("--evaluated", action="store_true")
    p.add_argument("--sha256")
    a = p.parse_args()
    assert __debug__
    if a.action == "pack":
        pack(a)
    else:
        unpack(a)
