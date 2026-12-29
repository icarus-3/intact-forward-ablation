"""Check a local deliverable before executing any fitted model. Standard library only."""

import argparse, hashlib, re
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(4 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check(root, manifest="SHA256SUMS", exact=True):
    root = root.resolve()
    entries = set()
    total = 0
    for row in (root / manifest).read_text(encoding="utf-8").splitlines():
        sig, path = row.split("  ", 1)
        assert re.fullmatch(r"[0-9a-f]{64}", sig)
        assert path not in entries and "\\" not in path
        file = root / path
        assert not Path(path).is_absolute() and ".." not in Path(path).parts
        assert file.resolve().is_relative_to(root) and not file.is_symlink()
        assert file.is_file() and digest(file) == sig, path
        entries.add(path)
        total += file.stat().st_size
    if exact:
        got = {
            f.relative_to(root).as_posix()
            for f in root.rglob("*")
            if f.is_file()
            and "__pycache__" not in f.parts
            and f.name != ".DS_Store"
            and f != root / manifest
            and not f.name.startswith("._")
        }
        assert got == entries, sorted(got ^ entries)[:6]
    assert entries
    print("Verified", len(entries), "files,", total, "bytes", manifest)
    return len(entries)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path, nargs="?", default=Path("."))
    p.add_argument("--exact", action="store_true")
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError("Use Python without -O")
    check(a.root, exact=a.exact)
    if (a.root / "results/p1/runtime/run-files.sha256").exists():
        check(a.root, "results/p1/runtime/run-files.sha256", False)
