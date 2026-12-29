"""Paired 2x2x2 contrasts. Differences in probability, no logistic-model assumptions."""

import itertools
import numpy as np
from design import GROUPS

LABELS = list(GROUPS)
BITS = np.array(list(GROUPS.values()), dtype="float64")
FACTORS = {"F": 0, "L": 1, "S": 2}
EFFECTS = ["F", "L", "S", "FL", "FS", "LS", "FLS"]
DRAWS = 20000
BS_SEED = 20261225


def contrast_table():
    result = {}
    signs = 2 * BITS - 1
    for term in EFFECTS:
        result[term] = signs[:, [FACTORS[f] for f in term]].prod(axis=1) / (2 ** (3 - len(term)))
    for term in EFFECTS[:6]:
        rest = [k for k in FACTORS if k not in term]
        for settings in itertools.product([0, 1], repeat=len(rest)):
            include = np.ones(8, bool)
            for k, x in zip(rest, settings):
                include &= BITS[:, FACTORS[k]] == x
            co = result[term] * include * (2 ** len(rest))
            if len(term) == 1:
                name = LABELS[np.argmax(co)] + "-" + LABELS[np.argmin(co)]
            else:
                name = term + "_" + rest[0] + str(settings[0])
            result[name] = co
    for a, b in [("E", "A"), ("E", "F"), ("D", "A"), ("G", "A"), ("H", "A"), ("H", "B")]:
        key = a + "-" + b
        aa, bb = LABELS.index(a), LABELS.index(b)
        result[key] = np.eye(8)[aa] - np.eye(8)[bb]
    # Observed joint improvement above the sum of three single-factor improvements, referenced to A.
    result["excess"] = result["E-A"] - result["C-A"] - result["B-A"] - result["F-A"]
    return result


CONTRASTS = contrast_table()
W = np.array(list(CONTRASTS.values()))
assert not W.sum(1).any()


def aggregate(clusters, values):
    labels, idx, counts = np.unique(clusters, return_inverse=True, return_counts=True)
    shape = (len(labels),) + values.shape[1:]
    totals = np.zeros(shape, dtype="float64")
    np.add.at(totals, idx.reshape(-1), values)
    return totals, counts


def draws(n, draws=DRAWS, seed=BS_SEED):
    """Whole-cluster resamples. A single draw contains every cell of every chosen start."""
    rng = np.random.default_rng(seed)
    p = np.full(n, 1 / n)
    for i in range(0, draws, 500):
        yield rng.multinomial(n, p, size=min(draws - i, 500))


def boot_rates(values, clusters, reps=DRAWS, seed=BS_SEED):
    a = np.asarray(values, dtype="float64")
    assert len(a) == len(clusters) and a.ndim == 2 and a.shape[1] == 8
    total, count = aggregate(clusters, a)
    if len(total) < 2:
        raise ValueError("Need at least two independent clusters")
    point = 100 * a.mean(0)
    leave = 100 * (total.sum(0) - total) / (len(a) - count[:, None])
    samples = np.vstack([100 * (k @ total) / (k @ count)[:, None] for k in draws(len(count), reps, seed)])
    return point, leave, samples


def summarize(point, leave, distribution):
    low, high = np.percentile(distribution, [2.5, 97.5], axis=0)
    return [
        dict(effect=float(p), low=float(a), high=float(b), loo_min=float(c), loo_max=float(d))
        for p, a, b, c, d in zip(point, low, high, leave.min(0), leave.max(0))
    ]


def contrast_stats(rates, values=None):
    point, leave, samples = rates
    summaries = summarize(point, leave, samples)
    effects = point @ W.T
    boot = samples @ W.T
    loo = leave @ W.T
    out = dict(zip(CONTRASTS, summarize(effects, loo, boot)))
    # Simultaneous max-standardized-deviation band for the seven factorial contrasts.
    # Use the empirical SE of each contrast and resample the same clusters for all seven.
    b7 = boot[:, :7]
    sd = b7.std(axis=0, ddof=1)
    active = sd > 1e-10
    if active.any():
        q = float(np.quantile(np.abs((b7[:, active] - effects[:7][active]) / sd[active]).max(1), 0.95))
    else:
        q = 0.0
    for i, k in enumerate(EFFECTS):
        out[k].update(sim_low=float(effects[i] - q * sd[i]), sim_high=float(effects[i] + q * sd[i]))
    if values is not None:
        a = values.astype("float64")
        for k, weights in CONTRASTS.items():
            if "-" in k:
                diff = a @ weights
                gain = int(np.sum(diff == 1))
                drop = int(np.sum(diff == -1))
                assert abs(100 * (gain - drop) / len(diff) - out[k]["effect"]) < 1e-7
                out[k].update(gain=gain, drop=drop)
        for row, x in zip(summaries, a.T):
            row["hit"] = int(x.sum())
    return dict(cells=dict(zip(LABELS, summaries)), effects=out)


def evaluate(values, clusters, reps=DRAWS, seed=BS_SEED):
    rates = boot_rates(values, clusters, reps, seed)
    return dict(n=len(values), clusters=len(set(clusters)), **contrast_stats(rates, values))


def unequal_gap(held, in_sample, g1, g2, reps=DRAWS):
    # No start pairing between train and held sets. The eight cells remain paired within each set.
    a, la, sa = boot_rates(held, g1, reps, BS_SEED)
    b, lb, sb = boot_rates(in_sample, g2, reps, BS_SEED + 1)
    return contrast_stats((a - b, np.vstack([la - b, a - lb]), sa - sb))


def probe_contrasts(stacked, clusters, draw_count=DRAWS):
    """Per-coordinate R2 with the held mean recomputed in each resampled set."""
    truth = np.asarray(stacked[0][0])
    predicted = np.stack([p for t, p in stacked], axis=1)
    assert all(np.array_equal(truth, t) for t, p in stacked)
    diff = (predicted - truth[:, None, :]) ** 2
    size = truth.shape[1]
    flat = np.column_stack((truth, truth**2, diff.reshape(len(truth), -1)))
    totals, count = aggregate(clusters, flat)

    def rates(w):
        x = w @ totals
        n = w @ count
        tss = x[:, size : 2 * size] - x[:, :size] ** 2 / n[:, None]
        assert (tss > 0).all()
        errors = x[:, 2 * size :].reshape(-1, 8, size)
        return (1 - errors / tss[:, None, :]).mean(-1)

    m = len(totals)
    point = rates(np.ones((1, m)))[0]
    leave = rates(1.0 - np.eye(m))
    samples = np.vstack([rates(x) for x in draws(m, draw_count)])
    return contrast_stats((point, leave, samples))


def test():
    assert set(GROUPS.values()) == set(itertools.product([0, 1], repeat=3))
    assert np.array_equal(CONTRASTS["F"], np.array([-1, -1, 1, 1, 1, -1, -1, 1]) / 4)
    assert np.array_equal(CONTRASTS["FLS"], [-1, 1, 1, -1, 1, 1, -1, -1])
    assert np.array_equal(CONTRASTS["FL_S0"], [1, -1, -1, 1, 0, 0, 0, 0])
    assert np.array_equal(CONTRASTS["FL_S1"], [0, 0, 0, 0, 1, 1, -1, -1])
    assert np.array_equal(CONTRASTS["FLS"], CONTRASTS["FL_S1"] - CONTRASTS["FL_S0"])
    assert np.array_equal(CONTRASTS["FLS"], CONTRASTS["LS_F1"] - CONTRASTS["LS_F0"])
    assert np.array_equal(CONTRASTS["FLS"], CONTRASTS["FS_L1"] - CONTRASTS["FS_L0"])
    assert np.array_equal(CONTRASTS["F"], sum(CONTRASTS[k] for k in ("C-A", "D-B", "H-F", "E-G")) / 4)
    F, L, S = BITS.T
    manual = 5 + 2 * F + 3 * L + 4 * S + 10 * F * L - 3 * F * S + 8 * L * S + 4 * F * L * S
    np.testing.assert_allclose((W @ manual)[:7], [6.5, 13, 7.5, 12, -1, 10, 4])
    x = np.arange(100)[:, None] < manual[None, :]
    out = evaluate(x, np.repeat(np.arange(10), 10), 500)
    np.testing.assert_allclose([out["effects"][k]["effect"] for k in EFFECTS], (W @ manual)[:7], atol=1e-7)
    np.testing.assert_allclose(out["effects"]["excess"]["effect"], 19)
    vals = np.repeat(np.arange(10), 10)
    y = np.arange(400).reshape(100, 4)
    r = probe_contrasts([(y, y + i) for i in range(8)], vals, 500)
    np.testing.assert_allclose(r["cells"]["E"]["effect"], 1 - 16 / y.var(0)[0])
    print("Validated all factorial weights, interaction signs, pairing and R² aggregation.")


if __name__ == "__main__":
    test()
