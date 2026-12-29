"""Offline verification of the result supplement unpacked over a clean full package."""

from pathlib import Path
import sys, math

if not __debug__:
    raise RuntimeError("Use normal Python, without -O.")
from readout import HERE, ROOT, DST, PORTABLE, PAR, read, sha, readout


def same(x, y, path=""):
    if isinstance(x, dict):
        assert x.keys() == y.keys(), path
        for k, v in x.items():
            same(v, y[k], path + "." + k)
    elif isinstance(x, list):
        assert len(x) == len(y), path
        for i, (a, b) in enumerate(zip(x, y, strict=True)):
            same(a, b, path + f"[{i}]")
    elif isinstance(x, float):
        assert math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-8), (path, x, y)
    else:
        assert x == y, (path, x, y)


def start():
    assert PORTABLE and (ROOT / "PACKAGE").read_text().strip() == "cloud"
    assert not sys.flags.optimize
    visited = set()
    for name in ("MANIFEST.sha256", "RESULTS.sha256"):
        for r in (ROOT / name).read_text().splitlines():
            digest, key = r[:64], r[66:]
            assert (
                r[64:66] == "  "
                and key not in visited
                and not key.startswith("/")
                and ".." not in Path(key).parts
            )
            visited.add(key)
            file = ROOT / key
            assert file.is_file() and sha(file) == digest, key
    print(f"Verified {len(visited)} files across both manifests.", flush=True)
    readout(True)
    ref = HERE / "tables"
    here = DST / "tables"
    for k in (
        "statistics.json",
        "normal_results.json",
        "recovery_results.json",
        "retry.json",
        "probes.json",
        "sensor.json",
        "probe.json",
        "gripper.json",
    ):
        same(read(here / k), read(ref / k), k)
    videos = sorted((PAR / "witness").glob("*.json"))
    assert len(videos) >= 8
    for f in videos:
        spec = read(f)
        target = Path(spec["source"])
        assert not target.is_absolute() and ".." not in target.parts
        assert sha(ROOT / target) == spec["trace"] and sha(f.with_suffix(".npz")) == spec["sha256"]
    if "--with-source" in sys.argv:
        from source_check import check

        check(1000)
        same(read(here / "raw_teaching_audit.json"), read(ref / "raw_teaching_audit.json"))
    print("PASS. Verified the reference summaries and", len(videos), "camera records. Output", here)


if __name__ == "__main__":
    start()
