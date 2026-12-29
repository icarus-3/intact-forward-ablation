"""Frozen image probes. NumPy only. Fit ridge readouts from training-only first and second moments."""

import numpy as np

D = 192
H = np.arange(D)
Z = np.arange(D, 2 * D)
HISTORY = np.arange(2 * D, 2 * D + 10)
COMMANDS = np.arange(2 * D + 10, 2 * D + 60)
NOW = np.arange(2 * D + 60, 2 * D + 66)
DELTA5 = np.arange(2 * D + 66, 2 * D + 69)
DELTA25 = np.arange(2 * D + 69, 2 * D + 72)
RIDGE = 0.001


def pose(state):
    return np.column_stack((state[:, :4], np.sin(state[:, 4]), np.cos(state[:, 4])))


def delta(state, target):
    d = target - state
    return np.column_stack((d[:, 2:4], (d[:, 4] + np.pi) % (2 * np.pi) - np.pi))


def labels(data):
    state = data["state"].astype(np.float64)
    return np.column_stack(
        (
            data["history"].reshape(len(state), -1),
            data["actions"].reshape(len(state), -1),
            pose(state),
            delta(state, data["future5"]),
            delta(state, data["future25"]),
        )
    )


def summarize(features, data):
    n = int(data["train_n"])
    whole = np.column_stack((features, labels(data)))
    assert whole.shape == (len(features), 2 * D + 72)
    train = whole[:n]
    mean = train.mean(axis=0)
    centered = train - mean
    cov = (centered.T @ centered) / n
    assert np.isfinite(cov).all()
    return dict(train_n=n, train_mean=mean, train_cov=cov, held=features[n:].copy())


def predict(mean, cov, x, y, test, reg=RIDGE):
    # Equivalent to standardized design matrix X and lambda=n*reg in X'X+lambda I.
    sx = np.maximum(np.sqrt(np.maximum(0, np.diag(cov)[x])), 1e-10)
    normal = cov[np.ix_(x, x)] / sx[:, None] / sx[None, :]
    rhs = cov[np.ix_(x, y)] / sx[:, None]
    w = np.linalg.solve(normal + reg * np.eye(len(x)), rhs)
    return (test[:, x] - mean[x]) / sx @ w + mean[y]


def r2vec(truth, pred):
    denom = ((truth - truth.mean(0)) ** 2).sum(0)
    assert (denom > 0).all()
    return 1 - ((truth - pred) ** 2).sum(0) / denom


def score(readout, data, geometry=None, reg=RIDGE, return_errors=False):
    n = int(data["train_n"])
    assert int(readout["train_n"]) == n
    mean, cov = readout["train_mean"], readout["train_cov"]
    trial = np.column_stack((readout["held"], labels(data)[n:]))
    results = {}
    errors = {}

    def measure(tag, x, y):
        estimate = predict(mean, cov, x, y, trial, reg)
        truth = trial[:, y]
        r = r2vec(truth, estimate)
        results[tag] = float(r.mean())
        if return_errors:
            errors[tag] = (truth, estimate)
        return estimate

    for k, index in [("h", H), ("z", Z)]:
        est = measure(k + "_now", index, NOW)
        results[k + "_block_xy"] = float(r2vec(trial[:, NOW[2:4]], est[:, 2:4]).mean())
        results[k + "_block_angle"] = float(r2vec(trial[:, NOW[4:]], est[:, 4:]).mean())
        xy = est[:, 2:4] - trial[:, NOW[2:4]]
        results[k + "_block_error"] = float(np.linalg.norm(xy, axis=1).mean())
        if geometry:
            for name, gt in geometry.items():
                vec = readout["geom_" + name]
                est = predict(mean, cov, index, NOW, vec, reg)
                results[k + "_" + name + "_now"] = float(r2vec(pose(gt), est).mean())
                results[k + "_" + name + "_block_error"] = float(
                    np.linalg.norm(gt[:, 2:4] - est[:, 2:4], axis=1).mean()
                )
    for h, y in ((5, DELTA5), (25, DELTA25)):
        a = COMMANDS[: h * 2]
        for k, index in [
            ("hist", HISTORY),
            ("h", H),
            ("z", Z),
            ("hist_h", np.r_[HISTORY, H]),
            ("hist_z", np.r_[HISTORY, Z]),
            ("hist_pose", np.r_[HISTORY, NOW]),
            ("hist_cmd", np.r_[HISTORY, a]),
            ("hist_cmd_h", np.r_[HISTORY, a, H]),
            ("hist_cmd_z", np.r_[HISTORY, a, Z]),
            ("hist_cmd_pose", np.r_[HISTORY, a, NOW]),
        ]:
            est = measure(k + f"_{h}", index, y)
            if k in ("hist_z", "hist", "hist_cmd_z", "hist_cmd"):
                results[k + f"_{h}_xy"] = float(r2vec(trial[:, y[:2]], est[:, :2]).mean())
                results[k + f"_{h}_angle"] = float(r2vec(trial[:, y[2:]], est[:, 2:]).mean())
    return (results, errors) if return_errors else results


def validate(readout, data):
    """Verify that labels and moments could not have come from the test slice."""
    n = int(data["train_n"])
    y = labels(data)[:n]
    yc = y - y.mean(0)
    np.testing.assert_allclose(y.mean(0), readout["train_mean"][2 * D :], atol=1e-8, rtol=1e-8)
    np.testing.assert_allclose(yc.T @ yc / n, readout["train_cov"][2 * D :, 2 * D :], atol=1e-8, rtol=1e-8)
    assert readout["held"].shape == (len(data["state"]) - n, 2 * D)
    np.testing.assert_allclose(readout["train_cov"].T, readout["train_cov"], atol=1e-8)
    assert np.min(np.linalg.eigvalsh(readout["train_cov"])) > -1e-7


def test_ridge():
    rng = np.random.default_rng(332)
    X = rng.normal(size=(250, 14))
    n = 200
    x = np.arange(8)
    y = np.arange(8, 14)
    mean = X[:n].mean(0)
    cov = (X[:n] - mean).T @ (X[:n] - mean) / n
    std = X[:n, x].std(0)
    z = (X[:, x] - mean[x]) / std
    reference = np.linalg.lstsq(
        np.vstack((z[:n], np.eye(len(x)) * np.sqrt(n * RIDGE))),
        np.vstack((X[:n, y] - mean[y], np.zeros((len(x), len(y))))),
        rcond=None,
    )[0]
    direct = z[n:] @ reference + mean[y]
    np.testing.assert_allclose(predict(mean, cov, x, y, X[n:]), direct, atol=1e-10, rtol=1e-10)
    print("Ridge moment and direct fits agree")


if __name__ == "__main__":
    test_ridge()
