"""Fetch pinned public RoboTwin clean assets and demonstrations. No credentials are used."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import subprocess
import time
import zipfile
import argparse

REV = "3dc3b798668feb99ac61cc9086d84cbcc3d79186"
BASE = "https://huggingface.co/datasets/TianxingChen/RoboTwin2.0"
FILES = {
    "embodiments.zip": (219847741, "85ffeff55a5066def5931224a85cfa3f8abaa1fbf779bd17789a7fb3f85bc789"),
    "dataset/adjust_bottle/demo_clean.zip": (
        292557643,
        "74e8504ae0586467b0c03fe7b2423d01fc16ef32d2da1b279ea8a502cf748939",
    ),
    "dataset/grab_roller/demo_clean.zip": (
        214223771,
        "8edd838afe04259bb4302b5bc07d56a3427451fa90b9cf0395e752591ee57bd2",
    ),
    "dataset/stack_blocks_two/demo_clean.zip": (
        593584439,
        "86451c3cb143bb44a6f09fa656595065893cf9729938277fbcc3d1d886e11ab0",
    ),
    "objects.zip": (3737778549, "6aa56b3cf1e1064f7c809308144da36b00815f8b137fef2d7e4de856f8becf27"),
}


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(file, workers):
    size, digest = FILES[file]
    target = Path("assets-cache") / file
    target.parent.mkdir(exist_ok=True, parents=True)
    url = f"{BASE}/resolve/{REV}/{file}"
    if target.exists():
        assert sha(target) == digest
        return target
    step = 16 << 20

    def part(i):
        p = target.with_suffix(".part%04d" % i)
        low = i * step
        length = min(step, size - low)
        if p.exists() and p.stat().st_size == length:
            return p
        temp = p.with_suffix(p.suffix + ".tmp")
        for attempt in range(6):
            u = url + f"?download=true&range_id={i}&attempt={attempt}"
            out = subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--connect-timeout",
                    "18",
                    "--max-time",
                    "180",
                    "-r",
                    f"{low}-{low + length - 1}",
                    "-w",
                    "%{http_code}",
                    "-o",
                    str(temp),
                    u,
                ],
                capture_output=True,
                text=True,
            )
            if out.returncode == 0 and out.stdout == "206" and temp.stat().st_size == length:
                temp.replace(p)
                return p
            print("retry", i, attempt, out.returncode, out.stdout[:4], flush=True)
            time.sleep(attempt + 1)
        raise RuntimeError(f"failed part {i}")

    print("fetch", file, size, flush=True)
    parts = []
    timer = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool, target.with_suffix(".tmp").open("wb") as out:
        for i, p in enumerate(pool.map(part, range((size + step - 1) // step))):
            out.write(p.read_bytes())
            parts.append(p)
            if i % 8 == 0:
                print(
                    "verified size",
                    file,
                    i,
                    min((i + 1) * step, size),
                    round(time.time() - timer, 1),
                    flush=True,
                )
    final = target.with_suffix(".tmp")
    assert sha(final) == digest
    final.replace(target)
    for p in parts:
        p.unlink()
    print("verified archive", file, digest, flush=True)
    return target


def extract(file, path):
    dest = (
        Path("RoboTwin/assets")
        if file in ("embodiments.zip", "objects.zip")
        else Path("demonstrations") / path.parent.name
    )
    with zipfile.ZipFile(path) as z:
        count = 0
        roots = set()
        for info in z.infolist():
            filename = info.filename
            if "__MACOSX" in filename or (
                file == "objects.zip"
                and not set(Path(filename).parts).intersection({"001_bottle", "102_roller"})
            ):
                continue
            if file == "embodiments.zip" and "aloha" not in filename:
                continue
            if filename.endswith("/") or filename.endswith(".DS_Store"):
                continue
            assert not Path(filename).is_absolute() and ".." not in Path(filename).parts
            assert (dest / filename).resolve().is_relative_to(dest.resolve())
            if not (dest / filename).exists():
                z.extract(info, dest)
            assert (dest / filename).stat().st_size == info.file_size
            count += 1
            roots.add(filename.split("/")[0])
        print("extracted", dest, count, sorted(roots)[:5], flush=True)
        assert count > 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="*")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    for f in args.files or FILES:
        path = download(f, args.workers)
        extract(f, path)
