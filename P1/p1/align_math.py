"""Two directed linear ridge maps. No labels, controls, held-out episodes, or tuning."""

import numpy as np

RIDGE = 1e-3


def fit(x, y):
    x, y = x.astype("float64"), y.astype("float64")
    assert x.shape == y.shape == (60600, 192)
    cov = x.T @ x
    tau = RIDGE * np.trace(cov) / len(cov)
    w = np.linalg.solve(cov + tau * np.eye(len(cov)), x.T @ y)
    assert np.isfinite(w).all()
    return w.astype("float32"), tau


def score(x, y, w):
    x, y = x.astype("float64"), y.astype("float64")
    assert x.shape == y.shape == (6868, 192)
    u = x - x.mean(0)
    v = y - y.mean(0)

    def norm(a):
        return np.linalg.norm(a)

    def e(a, b):
        return np.sum((a - b) ** 2)

    def cos(a, b):
        return ((a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)).clip(1e-10)).mean()

    def diff(a):
        return np.diff(a.reshape(-1, 4, 192), axis=1).reshape(-1, 192)

    yh = x @ w
    cka = norm(u.T @ v) ** 2 / (norm(u.T @ u) * norm(v.T @ v))
    return dict(
        cka=cka,
        cosine_raw=cos(x, y),
        cosine_mapped=cos(yh, y),
        r2=1 - e(yh, y) / np.sum(v * v),
        r2_raw=1 - e(x, y) / np.sum(v * v),
        displacement_skill=1 - e(diff(yh), diff(y)) / np.sum(diff(y) ** 2),
        mapped_rmse=np.sqrt(np.mean((y - yh) ** 2)),
        n=len(x),
    )


def build(z, indices):
    val = indices["val"]
    assert len(val) == 67468 and val.sum() == 6868
    assert not set(indices["group"][val]) & set(indices["group"][~val])
    assert len(set(indices["episode"])) == 16867
    assert (np.diff(indices["episode"].reshape(-1, 4), axis=1) == 0).all()
    arrays = {}
    checks = {}
    for key in ["BD", "DB"]:
        x, y = [z[q] for q in key]
        w, tau = fit(x[~val], y[~val])
        arrays[key] = w
        checks[key] = dict(ridge=RIDGE, lambda_actual=tau, **score(x[val], y[val], w))
    return arrays, checks
