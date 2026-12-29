"""Inventory completed study evidence. Ignore caches, machine-specific links and development smoke runs.
Run from the experiment root. The printed manifest is compared after copying files.
"""

from pathlib import Path
from integrity import digest
import sys

WHITELIST = {
    "3073",
    "3074",
    "baseline",
    "sanity",
    "transfer",
    "readout",
    "runtime",
    "robotwin",
    "frozen",
    "frozen_h",
    "media",
}


def experiment_data(root):
    prefixes = [Path("robot/expert"), Path("results/p1")]
    for prefix in prefixes:
        for path in sorted((root / prefix).rglob("*")):
            if path.is_symlink() or not path.is_file():
                continue
            rel = path.relative_to(root)
            sub = rel.parts[2:]
            if not sub or any(
                k.startswith(".") or k in {"__pycache__", "smoke", "small", "fixture", "protocol"}
                for k in sub
            ):
                continue
            if path.name.endswith((".tmp", ".part", ".temp", ".lock")):
                continue
            if rel.parts[0] == "results":
                if sub[0] not in WHITELIST:
                    continue
                if sub[:2] == ("media", "robotwin"):
                    continue
                if sub[0] == "runtime" and path.name.endswith(".sha256"):
                    continue
            assert all("\n" not in n and "\\" not in n and "\t" not in n for n in rel.parts)
            assert path.suffix in (".pt", ".json", ".jsonl", ".txt", ".yaml", ".npz", ".npy", ".csv"), rel
            yield rel.as_posix(), path


def generate(root):
    for name, file in experiment_data(root):
        print(f"{digest(file)}  {name}")


def verify(root, ref, partial=False):
    expected = {k: v for v, k in (s.split("  ", 1) for s in ref.read_text().splitlines())}
    files = {k: p for k, p in experiment_data(root)}
    missing = set(expected) - set(files)
    extra = set(files) - set(expected)
    bad = {k for k in set(files) & set(expected) if digest(files[k]) != expected[k]}
    print(
        "Verified matches",
        len(set(files) & set(expected)) - len(bad),
        "pending",
        len(missing),
        "extra",
        len(extra),
        "hash mismatches",
        len(bad),
    )
    assert not extra and not bad, (sorted(extra)[:4], sorted(bad)[:4])
    if not partial:
        assert not missing, sorted(missing)[:4]
    else:
        print("Pending paths", sorted(missing)[:3])
    return expected


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    if len(sys.argv) == 1:
        generate(Path.cwd())
    else:
        verify(Path.cwd(), Path(sys.argv[1]), "--partial" in sys.argv)
