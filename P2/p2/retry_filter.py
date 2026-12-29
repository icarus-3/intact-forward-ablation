"""Small task-specific drop detector for the clean tabletop. Inputs are the current RGB only.
The caller also verifies a closed-gripper phase from its own last five commands.
"""

import numpy as np
from common import S1, OUT, read, sha
from lock import immutable

LOC = OUT / "retry"
STATS = LOC / "detector.json"


def closed(history):
    return bool(np.max(history[:, [6, 13]]) < 0.20)


def visual(x):
    assert x.shape == (112, 112, 3) and x.dtype == np.uint8
    r, g, b = x.astype(float).transpose(2, 0, 1)
    wood = (r > 102) & (r - g > 10) & (g - b > 5) & (b > 35) & (r - b >= 27) & (b < 196)
    dark = np.maximum.reduce([r, g, b]) < 93
    h, v = np.where(wood)
    if len(h) < 16 or np.ptp(v) < 6:
        return None
    # Relative image geometry only. No object pose, simulator contacts, camera calibration or depth.
    u, vv = np.quantile(v, [0.02, 0.98])
    xm = np.median(v)
    ym = np.median(h)
    slope = np.clip(np.dot(v - xm, h - ym) / max(1, np.dot(v - xm, v - xm)), -1.2, 1.2)
    center = np.median(h - slope * (v - xm))
    YY, XX = np.mgrid[:112, :112]
    rel = YY - center - slope * (XX - xm)
    half = np.clip(np.percentile(abs(h - center - slope * (v - xm)), 96), 1.5, 7)
    width = vv - u
    span = (XX >= u - 6) & (XX <= vv + 6)
    occupied = wood.sum(0) > 0
    result = [
        float(len(h)) / width,
        half,
        width / 40,
        np.mean(r[wood] - b[wood]) / 100,
        occupied.sum() / max(width, 1),
    ]
    descriptors = []
    for site in [span & (XX <= (u + vv) / 2), span & (XX > (u + vv) / 2)]:
        vals = rel[dark & site]
        desc = [
            min(np.sum((w <= vals) & (vals < z)) / (width + 8), 3)
            for w, z in [(-half - 6, -half - 1), (-half - 1, half), (half, half + 6), (half + 6, half + 15)]
        ]
        peak = np.quantile(vals, 0.98) if len(vals) else -12.0
        desc.append(np.clip(peak, -14, 14) / 10)
        if np.any(site & dark):
            # Number of dark columns near the colored center-line, ignoring fingers far from the roller.
            lanes = np.any(site & dark & (abs(rel) <= half + 1.0), axis=0).sum()
        else:
            lanes = 0
        desc.append(lanes / (width + 8))
        descriptors.append(np.array(desc))
    left, right = descriptors
    result.extend(np.minimum(left, right))
    result.extend(np.maximum(left, right))
    # Real grippers occlude part of the wood. A visible strip of white between them is evidence of a gap.
    bg = np.minimum.reduce([r, g, b]) > 192
    for above in (True, False):
        sign = -1 if above else 1
        dz = rel * sign - half
        for a, c in ((0, 3), (3, 7)):
            line = span & (dz > a) & (dz <= c)
            result.append(np.sum(bg & line) / max(1, line.sum()))
    return np.asarray(result, dtype=float)


def design(clean, episodes, excluded=None):
    negative = [x for x in clean]
    positive = []
    for s, pair in episodes.items():
        if s == excluded:
            continue
        negative.extend(pair[0])
        positive.extend(pair[1])
    X = np.stack(negative + positive)
    mu = X.mean(0)
    std = X.std(0).clip(0.025)
    X = (X - mu) / std
    # Balance the two classes and regularize each normalized descriptor.
    expected = np.r_[-np.ones(len(negative)), np.ones(len(positive))]
    weight = np.where(expected < 0, 0.5 / len(negative), 0.5 / len(positive))
    xx = np.column_stack((X, np.ones(len(X))))
    A = xx.T * weight[None]
    penalty = np.diag([0.16] * X.shape[1] + [0.0])
    coef = np.linalg.solve(A @ xx + penalty, A @ expected)
    outputs = xx @ coef
    cut = max(0.0, float(outputs[: len(negative)].max()) + 0.01)
    return dict(
        mu=mu.tolist(),
        std=std.tolist(),
        coef=coef.tolist(),
        cut=cut,
        negative=len(negative),
        positive=len(positive),
    )


def score(x, model):
    if x is None:
        return None
    vals = (x - np.asarray(model["mu"])) / np.asarray(model["std"])
    return float(np.r_[vals, 1.0] @ np.asarray(model["coef"]))


def clean_data():
    refs = []
    with np.load(S1 / "train.npz") as d:
        frames = d["rgb"]
        commands = d["commands"]
        for j, x in enumerate(frames):
            if closed(commands[j, :5]):
                vec = visual(x)
                if vec is not None:
                    refs.append(vec)
    return refs


def episodes():
    out = {}
    seals = []
    for folder in sorted((LOC / "train").glob("[0-9]*")):
        seed = int(folder.name)
        assert 520000 <= seed < 520300
        neg, pos = [], []
        for kind in ("clean", "slip"):
            path = folder / (kind + ".npz")
            q = read(path.with_suffix(".json"))
            assert q["sha"] == sha(path) and q["seed"] == seed and q["drop"] == (kind == "slip")
            seals.append(q["sha"])
            with np.load(path) as d:
                ground = d["states"][0, 2]
                for t, image, h, st in zip(d["ticks"], d["images"], d["history"], d["states"], strict=True):
                    if not closed(h):
                        continue
                    feat = visual(image)
                    if feat is None:
                        continue
                    if kind == "clean":
                        neg.append(feat)
                    elif t >= q["edge"] and st[2] - ground < 0.02 and st[10] == 0:
                        pos.append(feat)
        out[seed] = [neg, pos]
    assert len(out) == 12
    return out, seals


def build():
    refs = clean_data()
    rows, seals = episodes()
    heldout = []
    for s, (neg, pos) in rows.items():
        probe = design(refs, rows, s)

        def hits(vecs):
            return sum(score(f, probe) > probe["cut"] for f in vecs)

        heldout.append(
            dict(seed=s, n_clean=len(neg), n_drop=len(pos), false_alarms=hits(neg), hit_frames=hits(pos))
        )
    params = design(refs, rows)
    for k in ("mu", "std", "coef"):
        params[k] = np.round(params[k], 9).tolist()
    params["cut"] = round(params["cut"], 9)
    model = dict(
        **params,
        held_out_train=heldout,
        s1=sha(S1 / "train.npz"),
        source=seals,
        code=sha(__file__),
        version=1,
        criterion="One retry at most. Only after five commands with both grippers closed. RGB-only detector fitted to training scenes. Threshold above all in-sample clean frames. No simulator event indicators.",
    )
    immutable(STATS, model)
    print("DETECTOR", params["cut"], len(refs), params["negative"], params["positive"], heldout)
    return model


if __name__ == "__main__":
    build()
