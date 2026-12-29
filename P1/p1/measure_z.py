"""Auxiliary held-out readouts of h and z. Reuse the prior probe specification exactly.
No layer or controller is updated. This analysis cannot select a policy or an alignment.
"""

from pathlib import Path
import sys
import argparse
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "a8"))
from design import read, write, digest, DATA
from cases import save_npz, as_sha
from locations import PROTOCOL, GEOMS
from probe_math import Z, RIDGE, summarize, score, validate
from responses import add_statistics, measure
import intent_probe as ip

P1 = ROOT / "results/p1"
STORE = ROOT / ".cache/p1/probes"
DATAFILE = PROTOCOL / "probe_input.npz"


def frames(key):
    return STORE / (key + ".npy")


def prepare():
    import h5py
    import hdf5plugin  # noqa: F401

    task = ip.load(DATAFILE)
    manifest = read(PROTOCOL / "intent_input.json")
    assert manifest["source"] == digest(DATAFILE)
    sizes = np.load(PROTOCOL / "episode_lengths.npy").astype("int64")
    offsets = sizes.cumsum() - sizes
    rows = offsets[task["ep"]] + task["start"]
    assert len(rows) == 18382
    STORE.mkdir(parents=True, exist_ok=True)
    x = {
        k: np.lib.format.open_memmap(frames(k), mode="w+", dtype="uint8", shape=(len(rows), 224, 224, 3))
        for k in ["current", "target"]
    }
    t = time.monotonic()
    with h5py.File(DATA, "r", swmr=True) as f:
        pixels = f["pixels"]
        for j, i in enumerate(rows):
            u = pixels[i : i + 26]
            x["current"][j] = u[0]
            x["target"][j] = u[-1]
            if j % 1500 == 0:
                print(j, round(time.monotonic() - t, 2), flush=True)
        for k, v in x.items():
            v.flush()
            assert as_sha(v) == manifest[k]
    print("Matched all offline probe inputs", flush=True)


def profile(seed, group):
    import torch
    from policy import Policy
    import views
    from probe import encode

    torch.cuda.set_per_process_memory_fraction(0.074, 0)
    parent = ROOT / "results/a8" if seed == 3072 else P1 / str(seed)
    out = P1 / "readout" / str(seed) / group
    net = Policy(parent / group / "model")
    cache = {k: np.load(frames(k), mmap_mode="r") for k in ("current", "target")}
    manifest = read(PROTOCOL / "intent_input.json")
    assert all(as_sha(v) == manifest[k] for k, v in cache.items())
    data = ip.load(DATAFILE)
    n = int(data["train_n"])
    tic = time.perf_counter()
    x = encode(net, cache["current"])
    g = encode(net, cache["target"])[:, Z]
    stats = summarize(x, data)
    geo = {}
    for shape in GEOMS:
        d = views.restore(shape)
        geo[shape] = d["initial"]
        stats["geom_" + shape] = encode(net, d["view"])
    assert not any(net.counts.values())
    add_statistics(stats, data, x, PROTOCOL)
    validate(stats, data)
    save_npz(out / "moments.npz", **stats)
    scores = score(stats, data, geo)
    write(
        out / "probe.json",
        dict(
            scores=scores,
            response=measure(stats, data, PROTOCOL),
            response_source_sha256=digest(PROTOCOL / "responses.npz"),
            sensitivity={str(r): score(stats, data, geo, reg=r) for r in [0.0001, 0.01]},
            model_sha256=net.sha,
            source_sha256=digest(DATAFILE),
            moments_sha256=digest(out / "moments.npz"),
            train_n=n,
            test_n=len(x) - n,
            group=group,
            calls=net.counts,
            seconds=time.perf_counter() - tic,
        ),
    )
    train = ip.assembly(x[:n, Z], g[:n], data["history"][:n], data["actions"][:n])
    mu, cov = ip.stats(train)
    item = dict(train_mean=mu, train_cov=cov, goal_held=g[n:])
    save_npz(out / "intent.npz", **item)
    intent = {str(r): ip.measure(stats, item, data, r)[0] for r in [0.0001, RIDGE, 0.01]}
    write(
        out / "intent.json",
        dict(
            visual_sha256=digest(out / "moments.npz"),
            intent_sha256=digest(out / "intent.npz"),
            model_sha256=net.sha,
            calls=net.counts,
            input_sha256=digest(PROTOCOL / "intent_input.json"),
            scores=intent,
        ),
    )
    print(
        "READOUT",
        seed,
        group,
        {k: scores[k] for k in ["z_now", "hist_z_5", "hist_z_25"]},
        intent[str(RIDGE)]["expert_product"],
        round(time.perf_counter() - tic, 2),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("item")
    arg = p.parse_args().item
    if arg == "prepare":
        prepare()
    else:
        profile(int(arg[:4]), arg[4:])
