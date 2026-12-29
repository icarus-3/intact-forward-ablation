"""Independent reconstruction of representation, action and response probes on paired seeds."""

import argparse
import numpy as np
from check_push import SEEDS, verify, A8, P1, original, read, write, digest
from metrics import table, OUT, line, BOOT, RNG
from contrasts import aggregate, draws
from probe_math import RIDGE, score, r2vec
import intent_probe as ip
import responses

NAME = "readout"
LABELS = ("B", "D", "E")
METRICS = (
    "h_now",
    "z_now",
    "hist",
    "hist_z_5",
    "hist_z_25",
    "hist_cmd_z_5",
    "hist_cmd_z_25",
    "hist_h_5",
    "hist_h_25",
    "response_hist",
    "response_z",
    "response_hist_z",
    "response_hist_h",
    "expert_history",
    "expert_current",
    "expert_product",
    "expert_pair",
    "expert_visual_only",
)


class Folder:
    """Bridge the original checker's relative paths to the unchanged A8 data."""

    def __init__(self, seed, g):
        self.path = P1 / NAME / str(seed) / g
        self.model = original(seed, g)

    def __truediv__(self, key):
        return (self.model if str(key).startswith("train/") else self.path) / key


class Source:
    def __init__(self, seed):
        self.seed = seed

    def __truediv__(self, label):
        return A8 / "protocol" if label == "protocol" else Folder(self.seed, label)


def analyze(folder, base, g, expected, cases, pd):
    scores = verify.probe(folder, A8, cases, pd, expected)
    m = verify.arrays(folder / "moments.npz")
    intent, fits = ip.confirm(base, g, pd, m)
    response, estimates, valid = responses.measure(m, pd, A8 / "protocol", return_errors=True)
    _, ordinary = score(m, pd, reg=RIDGE, return_errors=True)
    fits.update(ordinary)
    fits.update({"response_" + key: value for key, value in estimates.items()})
    values = {**scores, **intent, **{"response_" + k: v for k, v in response.items()}}
    for k, (x, y) in fits.items():
        np.testing.assert_allclose(r2vec(x, y).mean(), values[k], rtol=1e-6, atol=1e-7)
    return values, fits, valid


def paired_r2(fits, cluster):
    # For each draw, recompute the per-output test mean as well as the denominator.
    # Seed dimension is held fixed in this bootstrap. No refitting on test draws.
    y = fits[0][0].astype(float)
    for truth, pred in fits:
        np.testing.assert_array_equal(y, truth)
        assert np.isfinite(pred).all()
    nvec = y.shape[1]
    raw = np.column_stack([y, y * y] + [(y.astype(float) - p) ** 2 for _, p in fits])
    x, n = aggregate(cluster, raw)
    assert len(n) == 18

    def stat(d):
        mat = (d @ x).reshape(len(d), -1, nvec)
        count = (d @ n)[:, None]
        denom = mat[:, 1] - mat[:, 0] ** 2 / count
        assert np.min(denom) > 1e-10
        return 1 - (mat[:, 2:] / denom[:, None]).mean(2)

    q = stat(np.ones((1, len(n))))[0]
    dist = np.vstack([stat(d) for d in draws(len(n), BOOT, RNG)])
    return q, dist


def build(seeds, legacy=False):
    assert __debug__ and (not legacy or seeds == [3072])
    cases, pd = verify.protocol(A8)
    cl = cases["novel"]["cluster"]
    n = int(pd["train_n"])
    np.testing.assert_array_equal(pd["ep"][n:], cases["novel"]["episode"])
    results = {}
    mask = None
    rows = []
    for s in seeds:
        base = A8 if legacy else Source(s)
        for g in LABELS:
            folder = base / g
            meta = read(original(s, g) / "train/training.json")
            target = meta["model_sha256"]
            assert target == digest(original(s, g) / "model/weights_epoch_1.pt")
            values, fits, valid = analyze(folder, base, g, target, cases, pd)
            if mask is not None:
                np.testing.assert_array_equal(mask, valid)
            mask = valid
            results[s, g] = fits
            rows.append(dict(seed=s, group=g, **values))
    summary = {}
    paired = []
    for key in METRICS:
        if key not in rows[0]:
            continue
        fs = [results[row["seed"], row["group"]][key] for row in rows]
        cluster = cl[mask] if key.startswith("response_") else cl
        point, dist = paired_r2(fs, cluster)
        np.testing.assert_allclose(point, [row[key] for row in rows], rtol=1e-6, atol=1e-7)
        point = point.reshape(len(seeds), len(LABELS))
        dist = dist.reshape(BOOT, len(seeds), len(LABELS)).mean(1)
        report = {"n": len(cluster)}
        contrasts = {g: np.eye(3)[i] for i, g in enumerate(LABELS)}
        contrasts.update({"D-B": np.array([-1, 1, 0]), "E-D": np.array([0, -1, 1])})
        for g, weights in contrasts.items():
            r = line(point @ weights, *np.percentile(dist @ weights, [2.5, 97.5]))
            report[g] = r
            paired.append(
                dict(
                    metric=key,
                    n=len(cluster),
                    label=g,
                    **{str(s): v for s, v in zip(seeds, r["by_seed"])},
                    **{k: v for k, v in r.items() if k != "by_seed"},
                )
            )
        summary[key] = report
        print(
            key,
            np.round(point.mean(0), 4),
            "D-B",
            np.round([report["D-B"][q] for q in ("mean", "lo", "hi")], 4),
        )
    if not legacy:
        table("readout.csv", rows)
        table("readout_paired.csv", paired)
        write(
            OUT / "readout.json",
            dict(
                seeds=seeds,
                train=n,
                summary=summary,
                scores=rows,
                controlled_train=read(A8 / "protocol/responses.json")["train_n"],
                ridge=RIDGE,
            ),
        )
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--legacy", action="store_true")
    a = p.parse_args()
    build(a.seeds, a.legacy)
