"""Compare independent NumPy reconstructions, allowing small numerical differences."""

import argparse, csv, json, math
from pathlib import Path
from itertools import zip_longest
import numpy as np


def compare(a, b, name):
    if a == b:
        return
    if isinstance(a, list) and isinstance(b, list):
        assert len(a) == len(b), name
        for j, (x, y) in enumerate(zip(a, b)):
            compare(x, y, f"{name}.{j}")
    elif isinstance(a, dict) and isinstance(b, dict):
        assert a.keys() == b.keys(), name
        for k in a:
            compare(a[k], b[k], name + "." + k)
    else:
        if isinstance(a, bool) or isinstance(b, bool) or isinstance(a, int) and isinstance(b, int):
            raise AssertionError((name, a, b))
        try:
            x, y = float(a), float(b)
        except Exception:
            raise AssertionError((name, a, b)) from None
        assert math.isclose(x, y, rel_tol=2e-6, abs_tol=2e-7), (name, x, y)


def compare_files(old, new):
    names = lambda p: {f.relative_to(p) for f in p.rglob("*") if f.suffix in (".npz", ".json", ".csv")}
    paths = names(old)
    assert paths and paths == names(new), sorted(paths ^ names(new))[:10]
    for n in sorted(paths):
        a = old / n
        b = new / n
        if n.suffix == ".json":
            compare(json.loads(a.read_text()), json.loads(b.read_text()), str(n))
        elif n.suffix == ".csv":
            if a.read_bytes() == b.read_bytes():
                continue
            with a.open(encoding="utf-8-sig", newline="") as f, b.open(encoding="utf-8-sig", newline="") as g:
                for i, (x, y) in enumerate(zip_longest(csv.DictReader(f), csv.DictReader(g))):
                    compare(x, y, f"{n}#{i + 1}")
        elif n.suffix == ".npz":
            with np.load(a) as u, np.load(b) as v:
                assert set(u) == set(v)
                for k in u:
                    np.testing.assert_array_equal(u[k], v[k])
    print("Matched", len(paths), "files in the reconstructed summary")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("old", type=Path)
    p.add_argument("new", type=Path)
    args = p.parse_args()
    compare_files(args.old, args.new)
