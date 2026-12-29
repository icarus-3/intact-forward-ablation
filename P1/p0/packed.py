"""Optional compressed transfer. Only accept the exact HDF5 used in SADL."""

import concurrent.futures as cf
import hashlib
import os
import threading
import time

import requests
import zstandard

REV = "655cd446b9929369d7d406001da85c15d1457850"
SIZE = 13_136_247_974
HASH = "7cfbd6d90fa2f27876379a5ff169715a36ed82edbda64f9e5b5bfa34d212f318"
BLOCK = 8 << 20


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(8 << 20), b""):
            h.update(data)
    return h.hexdigest()


def download(archive, url, workers):
    if archive.exists():
        if archive.stat().st_size != SIZE or digest(archive) != HASH:
            raise ValueError(f"Invalid archive in {archive}. Move it aside and retry.")
        return
    partial = archive.with_suffix(".zst.partial")
    marks = archive.parent / ".zst_parts"
    marks.mkdir(exist_ok=True)
    if not partial.exists() and any(marks.iterdir()):
        raise ValueError("Missing partial archive. Use an empty cache folder.")
    tls = threading.local()
    fd = os.open(str(partial), os.O_RDWR | os.O_CREAT, 0o600)

    def get(lo):
        hi = min(SIZE, lo + BLOCK) - 1
        count = hi - lo + 1
        mark = marks / str(lo)
        if mark.is_file() and mark.read_text() == hashlib.sha256(os.pread(fd, count, lo)).hexdigest():
            return
        if not hasattr(tls, "session"):
            tls.session = requests.Session()
        headers = {"Range": f"bytes={lo}-{hi}", "Accept-Encoding": "identity"}
        for attempt in range(12):
            try:
                with tls.session.get(url, headers=headers, timeout=(15, 90), stream=True) as r:
                    if r.status_code != 206 or r.headers.get("Content-Range") != f"bytes {lo}-{hi}/{SIZE}":
                        raise ValueError(f"Expected HTTP 206 with matching range, got {r.status_code}")
                    buf = bytearray()
                    for bit in r.iter_content(262144):
                        buf.extend(bit)
                        if len(buf) > count:
                            raise ValueError("Too many bytes in response")
                    if len(buf) != count:
                        raise ValueError("Short response")
                break
            except (requests.RequestException, ValueError) as exc:
                if attempt == 11:
                    raise RuntimeError(f"Unable to fetch bytes {lo}-{hi}") from exc
                time.sleep(min(2**attempt, 30))
        if os.pwrite(fd, buf, lo) != count:
            raise OSError("Short archive write")
        mark.write_text(hashlib.sha256(buf).hexdigest())

    try:
        os.ftruncate(fd, SIZE)
        with cf.ThreadPoolExecutor(max_workers=workers) as pool:
            jobs = [pool.submit(get, i) for i in range(0, SIZE, BLOCK)]
            for i, job in enumerate(cf.as_completed(jobs), 1):
                job.result()
                if i % 25 == 0 or i == len(jobs):
                    print("Zstandard", i, "/", len(jobs), flush=True)
        os.fsync(fd)
    finally:
        os.close(fd)
    if digest(partial) != HASH:
        raise ValueError("Compressed file does not match the pinned LFS hash")
    partial.replace(archive)


def restore_archive(target, size, sha, cache, endpoint):
    cache.mkdir(exist_ok=True, parents=True)
    archive = cache / (target.name + ".zst")
    url = f"{endpoint}/datasets/quentinll/lewm-pusht/resolve/{REV}/{archive.name}"
    workers = int(os.getenv("P0_DOWNLOAD_WORKERS", "8"))
    download(archive, url, workers)
    if target.exists():
        raise FileExistsError(target)
    tmp = target.with_suffix(".h5.unpacking")
    h = hashlib.sha256()
    reader = zstandard.ZstdDecompressor()
    with archive.open("rb") as f, reader.stream_reader(f) as stream, tmp.open("wb") as out:
        for buf in iter(lambda: stream.read(8 << 20), b""):
            if out.tell() + len(buf) > size:
                raise ValueError("Decompressed stream exceeds original size")
            h.update(buf)
            out.write(buf)
        out.flush()
        os.fsync(out.fileno())
    if tmp.stat().st_size != size or h.hexdigest() != sha:
        raise ValueError("HDF5 does not match the original SADL byte count and hash")
    tmp.replace(target)
