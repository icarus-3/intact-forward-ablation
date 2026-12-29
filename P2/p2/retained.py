"""Independent recomputation of the secondary contact score and missing physical replays."""

import argparse, concurrent.futures as cf, subprocess, os, math, fcntl
import numpy as np
from common import OUT, ROOT, CACHE, read, sha, aliases, write
from gate import records, original

COND = "After native success command zero arm velocity with final position and gripper targets. Require both arms touching and >=40 mm above reset at native time, after 0.5 s and >=113/125 extra physics ticks."


def source(tag, seed):
    return original(tag, seed) if tag in ["B", "D", "P"] else aliases(tag) / str(seed)


def score(tail, ground):
    assert tail.shape == (126, 14) and np.isfinite(tail).all()
    two = (tail[:, 12:14] > 0).all(1)
    up = tail[:, 2] - float(ground)
    lifted = two & (up >= 0.04)
    return dict(
        native_dual=bool(two[0]),
        final_dual=bool(two[-1]),
        dual_ticks=int(two[1:].sum()),
        min_lift=float(up.min()),
        final_lift=float(up[-1]),
        supported_ticks=int(lifted[1:].sum()),
        held=bool(lifted[0] and lifted[-1] and lifted[1:].sum() >= 113),
        seconds=0.5,
    )


def verify(tag, seed, create=False, override=None):
    if override is None:
        src = source(tag, seed)
        dest = OUT / "hold" / tag / str(seed)
    else:
        src = override / "fit" / tag / str(seed)
        dest = override / "hold" / tag / str(seed)
    rows = records(src)
    metrics = {}
    for q in rows:
        i = q["index"]
        path = dest / f"{i:03d}.json"
        if not q["success"]:
            assert not path.exists() and not path.with_suffix(".npz").exists()
            continue
        m = read(path)
        assert (
            m["index"] == i
            and m["seed"] == q["seed"]
            and m["actor"] == q["actor_sha256"]
            and m["trace"] == q["trace"]
        )
        assert m["evidence"] == sha(path.with_suffix(".npz"))
        with np.load(path.with_suffix(".npz")) as d, np.load(src / "runs/test" / f"{i:03d}.npz") as trace:
            states = trace["states"]
            contacts = d["contacts"]
            tail = d["tail"]
            assert states.shape == (q["commands"] + 1, 12) and contacts.shape == (len(states), 2)
            np.testing.assert_array_equal(tail[0, :12], states[-1])
            np.testing.assert_array_equal(tail[0, 12:], contacts[-1])
            result = score(tail, states[0, 2])
        assert all(m[k] == v for k, v in result.items())
        metrics[i] = result
    summary = dict(
        native=len(metrics),
        n=50,
        tag=tag,
        seed=seed,
        verified=sum(v["held"] for v in metrics.values()),
        dual=sum(v["native_dual"] for v in metrics.values()),
        condition=COND,
        code=sha(ROOT / "p2/verify_grasp.py"),
    )
    out = dest / "summary.json"
    if create and not out.exists():
        write(out, summary)
    assert read(out) == summary
    return summary, metrics


def ensure(tag, seed, workers):
    assert 1 <= workers <= 32 and os.environ.get("P2_PORTABLE") == "1"
    src = source(tag, seed)
    dest = OUT / "hold" / tag / str(seed)
    lock = CACHE / "evaluation" / f"{tag}_{seed}_hold.lock"
    lock.parent.mkdir(exist_ok=True, parents=True)
    with lock.open("a") as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        positive = [x for x in records(src) if x["success"]]
        count = max(1, min(8, math.ceil(len(positive) / workers)))
        starts = [
            k
            for k in range(0, len(positive), count)
            if any(not (dest / ("%03d.json" % r["index"])).exists() for r in positive[k : k + count])
        ]

        def launch(start):
            cmd = [
                "bash",
                "-ec",
                'source p2/env.sh sim; exec python -I "$BASE2/p2/local_slot.py" nice -n 10 python -m verify_grasp "$@"',
                "hold",
                tag,
                str(seed),
                "--start",
                str(start),
                "--n",
                str(count),
            ]
            subprocess.run(cmd, cwd=ROOT, check=True)

        with cf.ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(launch, starts))
        report, _ = verify(tag, seed, create=True)
        print("CONTACTS VERIFIED", tag, seed, report["native"], report["verified"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("seed", type=int)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    ensure(a.tag, a.seed, a.workers)
