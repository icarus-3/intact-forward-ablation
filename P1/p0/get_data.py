"""Restartable range download of the original PushT HDF5. Validate each range and the complete SHA-256."""

import concurrent.futures as cf
import hashlib
import os
import pathlib
import shutil
import subprocess
import time

CURL = shutil.which("curl.exe") or "curl"
P = pathlib.Path
REV = "d44b6a05eeebe8e6c3440f038cb549b058c8c156"
NAME = "pusht_expert_train.h5"
ENDPOINT = os.environ.get("P0_HF_ENDPOINT", "https://huggingface.co").rstrip("/")
URL = f"{ENDPOINT}/DavidSunok/SADL/resolve/{REV}/datasets/{NAME}"
SIZE = 46300921856
SHA = "b6ebd9ac94bbe9e383f6e7a9cd92d74e9aa665ea57b758ed3717b0ee7df8d4fb"
DIR = P("hf/datasets")
DIR.mkdir(parents=True, exist_ok=True)
target = DIR / NAME
tmp = DIR / (NAME + ".partial")
chunks = DIR / ".ranges"
chunks.mkdir(exist_ok=True)
block = 32 * 1024**2
starts = list(range(0, SIZE, block))


def verify(f):
    h = hashlib.sha256()
    with f.open("rb") as stream:
        for b in iter(lambda: stream.read(4 * 1024**2), b""):
            h.update(b)
    print(f.name, f.stat().st_size, h.hexdigest(), flush=True)
    if f.stat().st_size != SIZE or h.hexdigest() != SHA:
        raise ValueError("file did not match HF LFS")


if target.exists():
    verify(target)
    raise SystemExit()
if os.environ.get("P0_PACKED_CACHE"):
    from packed import restore_archive

    restore_archive(target, SIZE, SHA, P(os.environ["P0_PACKED_CACHE"]), ENDPOINT)
    verify(target)
    raise SystemExit()
if not tmp.exists() and any(chunks.glob("*.ok")):
    raise RuntimeError("Missing partial output")
fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT, 0o644)
os.ftruncate(fd, SIZE)


def fetch(lo):
    hi = min(SIZE, lo + block) - 1
    mark = chunks / f"{lo}.ok"
    if mark.exists():
        return hi - lo + 1
    for attempt in range(15):
        cmd = [
            CURL,
            "--max-time",
            "140",
            "--connect-timeout",
            "8",
            "--speed-limit",
            "16384",
            "--speed-time",
            "30",
            "-fsSL",
            "-r",
            f"{lo}-{hi}",
            URL,
            "-o",
            "-",
            "-w",
            "%{response_code} %header{content-range}",
        ]
        p = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        raw = p.stdout[: hi - lo + 1]
        if (
            not p.returncode
            and len(raw) == hi - lo + 1
            and p.stdout[hi - lo + 1 :] == f"206 bytes {lo}-{hi}/{SIZE}".encode()
        ):
            if os.pwrite(fd, raw, lo) != len(raw):
                raise IOError("short write")
            mark.write_text(hashlib.sha256(raw).hexdigest())
            return len(raw)
        print("retry", lo, attempt, p.returncode, len(raw), p.stderr[-130:], flush=True)
        time.sleep(min(2**attempt, 60))
    raise RuntimeError(f"failed range at {lo}")


t = time.time()
done = sum(min(SIZE - s, block) for s in starts if (chunks / f"{s}.ok").exists())
print("remaining", SIZE - done, flush=True)
# Fetch both ends first so HDF5 metadata can be inspected during download.
queue = [starts[0], starts[-1], *starts[1:-1]]
with cf.ThreadPoolExecutor(max_workers=5) as pool:
    futures = [pool.submit(fetch, s) for s in queue]
    count = 0
    for i, f in enumerate(cf.as_completed(futures), 1):
        count += f.result()
        if i in (1, 6) or i % 10 == 0 or i == len(starts):
            print(
                f"{i}/{len(starts)} {100 * count / SIZE:.1f}% {max(0, count - done) / 1e6 / (time.time() - t):.2f} MB/s {time.time() - t:.1f}s",
                flush=True,
            )
os.fsync(fd)
os.close(fd)
verify(tmp)
tmp.rename(target)
print("Verified PushT dataset ready.", flush=True)
