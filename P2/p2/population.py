"""Bounded, restartable generation. Commit by scene seed, never by completion order."""

from pathlib import Path
import os
import argparse, concurrent.futures as cf, subprocess, sys, time, fcntl
from common import ROOT, TASK, sha, write, read
from gate import validate

SOURCE = ROOT / "data/p2/source/clean"
START = 400000
SIZES = (40, 100, 250, 500, 1000)


def reason(r):
    if not r["success"]:
        return r["rejected"]
    if not r["both"]:
        return "no dual contact"
    if r["err_max"] > 2e-4:
        return "command tracking"
    if r["lift"] <= 0.05 or max(r["grip"]) >= 0.2:
        return "insufficient lift"
    return ""


def files(count, check=True):
    a = []
    for i in range(START, START + count):
        f = SOURCE / f"{i:06d}.json"
        if not f.is_file():
            break
        r = read(f)
        assert r["ik"] == sha(ROOT / "p2/ik.py") and r["collector"] == sha(ROOT / "p2/collect.py")
        assert r["task"] == TASK and r["seed"] == i
        if r["success"] and check:
            assert sha(f.with_suffix(".npz")) == r["sha256"]
        a.append(dict(**r, exclude=reason(r)))
    return a


def prefix(n, check=True):
    trials = files(2 * n + 200, check)
    ok = [r for r in trials if not r["exclude"]][:n]
    if len(ok) != n:
        raise ValueError((n, len(ok)))
    assert len({x["rgb0_sha"] for x in ok}) == n
    return ok, trials[: ok[-1]["seed"] - START + 1]


def run(i, j):
    subprocess.run(
        [
            os.environ.get("SIM_PY_EXEC", sys.executable),
            "-I",
            str(ROOT / "p2/local_slot.py"),
            "nice",
            "-n",
            "12",
            os.environ.get("SIM_PY_EXEC", sys.executable),
            "-m",
            "collect",
            "clean",
            str(i),
            str(j),
        ],
        check=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("n", type=int, choices=SIZES)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--chunk", type=int, default=9)
    p.add_argument("--reserve-mib", type=int, default=0, help="physical memory left for other running tasks")
    p.add_argument("--attempt-limit", type=int)
    cfg = p.parse_args()
    assert 1 <= cfg.workers <= 48 and 1 <= cfg.chunk <= 24
    assert Path.cwd() == ROOT / "robot/RoboTwin"
    print("GATE", validate(), flush=True)
    SOURCE.mkdir(exist_ok=True, parents=True)
    lock = (SOURCE / ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    limit = cfg.attempt_limit or cfg.n * 2 + 200
    tick = time.time()
    count = 0
    with cf.ThreadPoolExecutor(max_workers=cfg.workers) as pool:
        jobs = {}
        next_id = START
        while True:
            rows = files(limit, check=False)
            good = sum(not x["exclude"] for x in rows)
            if len(rows) > count:
                count = len(rows)
                print("ACCEPT", good, "of", count, "elapsed", round(time.time() - tick, 2), flush=True)
            if good >= cfg.n:
                for f in jobs:
                    f.result()
                break
            if count >= limit:
                raise RuntimeError("insufficient successful native replays")
            upto = START + count
            next_id = max(next_id, upto)
            target = upto + min(limit - count, cfg.n - good)
            while next_id < target and len(jobs) < cfg.workers:
                if cfg.reserve_mib:
                    available = (
                        int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) // 1024
                    )
                    if available < cfg.reserve_mib + 3300:
                        break
                end = min(next_id + cfg.chunk, target)
                jobs[pool.submit(run, next_id, end)] = (next_id, end)
                print("SHARD", next_id, end, flush=True)
                next_id = end
                if cfg.reserve_mib:
                    time.sleep(5)
            if not jobs:
                if next_id >= target:
                    continue
                if time.time() - tick > 23 * 3600:
                    raise RuntimeError("not enough free RAM")
                time.sleep(15)
                continue
            done, _ = cf.wait(jobs, timeout=25 if cfg.reserve_mib else None, return_when=cf.FIRST_COMPLETED)
            for f in done:
                f.result()
                del jobs[f]

    ok, trials = prefix(cfg.n)
    write(
        SOURCE / f"prefix_{cfg.n}.json",
        dict(
            size=cfg.n,
            seeds=[r["seed"] for r in ok],
            attempts=len(trials),
            excluded=[(r["seed"], r["exclude"]) for r in trials if r["exclude"]],
            sha256=[r["sha256"] for r in ok],
        ),
    )
    print("COLLECTED", cfg.n, len(trials), flush=True)


if __name__ == "__main__":
    main()
