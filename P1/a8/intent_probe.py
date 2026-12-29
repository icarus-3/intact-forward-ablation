"""Extra offline check: decode the next 5 expert commands from the two frozen views.

No policy, shared controller, predictor, search or simulation is used. Only group-specific frozen
Z embeddings and the same training-only ridge design. No change to any model or scored episodes.
"""

import argparse
import numpy as np
from cases import as_sha, save_npz
from design import GROUPS, RESULTS, DATA, digest, read, write
from locations import CACHE, PROTOCOL
from probe_math import Z, HISTORY, COMMANDS, predict, r2vec, RIDGE


def load(path):
    with np.load(path, allow_pickle=False) as a:
        return dict(a)


def prepare():
    import h5py
    import hdf5plugin  # noqa: F401

    d = load(PROTOCOL / "probe_input.npz")
    sizes = np.load(PROTOCOL / "episode_lengths.npy")
    idx = (np.cumsum(sizes) - sizes)[d["ep"]] + d["start"] + 25
    n = int(d["train_n"])
    train = set(read(PROTOCOL / "episodes.json")["splits"]["train"])
    assert set(d["ep"][:n]) <= train and train.isdisjoint(d["ep"][n:])
    assert (d["start"] + 25 < sizes[d["ep"]]).all()
    dest = CACHE / "probe-goal.npy"
    with h5py.File(DATA, "r", swmr=True) as f:
        s = f["state"][:]
        np.testing.assert_array_equal(s[idx], d["future25"])
        frames = np.lib.format.open_memmap(dest, mode="w+", dtype=np.uint8, shape=(len(idx), 224, 224, 3))
        v = f["pixels"]
        for j, x in enumerate(idx[:n]):
            frames[j] = v[x]
        frames[n:] = np.load(CACHE / "novel-goal.npy", mmap_mode="r")
        frames.flush()
        for j in list(range(n, len(idx))) + [0, 1, n // 2, n - 1]:
            np.testing.assert_array_equal(v[idx[j]], frames[j])
    write(
        PROTOCOL / "intent_input.json",
        dict(
            n=n,
            test=len(idx) - n,
            current=d["rgb_sha256"].item(),
            target=as_sha(frames),
            source=digest(PROTOCOL / "probe_input.npz"),
            goal_offset=25,
        ),
    )
    print("Confirmed paired goals from training and held splits", n, len(idx) - n)


def assembly(z, goal, history, commands):
    now = z.astype("float64")
    delta = goal.astype("float64") - now
    return np.column_stack(
        (now, delta, now * delta, history.reshape(len(z), 10), commands[:, :5, :].reshape(len(z), 10))
    )


def stats(matrix):
    mu = matrix.mean(0)
    centered = matrix - mu
    return mu, centered.T @ centered / len(matrix)


def measure(visual, m, data, reg=RIDGE):
    n = int(data["train_n"])
    mean, cov = m["train_mean"], m["train_cov"]
    assert m["goal_held"].shape == (1818, 192) and cov.shape == (596, 596)
    raw = np.r_[Z, HISTORY, COMMANDS[:10]]
    now = np.r_[0:192, 576:596]
    np.testing.assert_allclose(mean[now], visual["train_mean"][raw], rtol=3e-6, atol=3e-7)
    np.testing.assert_allclose(
        cov[np.ix_(now, now)], visual["train_cov"][np.ix_(raw, raw)], rtol=3e-6, atol=3e-7
    )
    x = assembly(visual["held"][:, Z], m["goal_held"], data["history"][n:], data["actions"][n:])
    assert np.isfinite(x).all()
    y = np.r_[586:596]
    hist = np.r_[576:586]
    out, fits = {}, {}
    for key, features in [
        ("expert_history", hist),
        ("expert_current", np.r_[0:192, hist]),
        ("expert_pair", np.r_[0:384, hist]),
        ("expert_product", np.r_[0:586]),
        ("expert_visual_only", np.r_[0:576]),
    ]:
        assert not set(features).intersection(y)
        prediction = predict(mean, cov, features, y, x, reg)
        truth = x[:, y]
        out[key] = float(r2vec(truth, prediction).mean())
        out[key + "_mae"] = float(np.abs(truth - prediction).mean())
        fits[key] = (truth, prediction)
    return out, fits


def confirm(base, label, data, m=None):
    folder = base / label
    protocol = base / "protocol"
    ref = read(protocol / "intent_input.json")
    info = read(folder / "intent.json")
    assert info["visual_sha256"] == digest(folder / "moments.npz")
    assert info["intent_sha256"] == digest(folder / "intent.npz")
    assert info["model_sha256"] == read(folder / "train/training.json")["model_sha256"]
    assert info["input_sha256"] == digest(protocol / "intent_input.json")
    assert ref["source"] == digest(protocol / "probe_input.npz")
    assert ref["current"] == data["rgb_sha256"].item()
    assert (ref["n"], ref["test"], ref["goal_offset"]) == (16564, 1818, 25)
    assert not any(info["calls"].values())
    if m is None:
        m = load(folder / "moments.npz")
    item = load(folder / "intent.npz")
    scores, fits = measure(m, item, data)
    for reg, perf in [(RIDGE, scores)] + [(a, measure(m, item, data, a)[0]) for a in (0.0001, 0.01)]:
        saved = info["scores"][str(reg)]
        assert perf.keys() == saved.keys()
        np.testing.assert_allclose(list(perf.values()), list(saved.values()), rtol=1e-6, atol=1e-7)
    return scores, fits


def produce(label):
    from probe import encode
    from policy import Policy

    path = RESULTS / label
    if (path / "intent.json").exists():
        confirm(RESULTS, label, load(PROTOCOL / "probe_input.npz"))
        print("Already verified", label)
        return
    src = read(PROTOCOL / "intent_input.json")
    data = load(PROTOCOL / "probe_input.npz")
    base = load(path / "moments.npz")
    model = Policy(path / "model")
    view = np.load(CACHE / "probe-current.npy", mmap_mode="r")
    goal = np.load(CACHE / "probe-goal.npy", mmap_mode="r")
    assert as_sha(view) == src["current"] and as_sha(goal) == src["target"]
    n = int(data["train_n"])
    current = encode(model, view)
    np.testing.assert_allclose(current[n:], base["held"], rtol=1e-6, atol=1e-7)
    target = encode(model, goal)[:, Z]
    assert not any(model.counts.values())
    train = assembly(current[:n, Z], target[:n], data["history"][:n], data["actions"][:n])
    mu, cov = stats(train)
    item = dict(train_mean=mu, train_cov=cov, goal_held=target[n:])
    scores = {str(r): measure(base, item, data, r)[0] for r in (0.0001, RIDGE, 0.01)}
    file = path / "intent.npz"
    save_npz(file, **item)
    write(
        path / "intent.json",
        dict(
            visual_sha256=digest(path / "moments.npz"),
            intent_sha256=digest(file),
            model_sha256=model.sha,
            calls=model.counts,
            input_sha256=digest(PROTOCOL / "intent_input.json"),
            scores=scores,
        ),
    )
    print("Offline expert decoding", label, confirm(RESULTS, label, data, base)[0], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("group", choices=[*GROUPS, "prepare"])
    args = parser.parse_args()
    if args.group == "prepare":
        prepare()
    else:
        produce(args.group)
