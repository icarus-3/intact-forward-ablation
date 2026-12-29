"""Offline intervention probes. Predict the difference in object response to opposing command sequences."""

import numpy as np
from probe_math import H, Z, HISTORY, delta, pose, predict, r2vec, RIDGE
from design import read, digest

POSITION = np.arange(394, 400)
TARGET = np.arange(400, 406)


def get_labels(path, data):
    meta = read(path / "responses.json")
    assert meta["label_sha256"] == digest(path / "responses.npz")
    assert meta["probe_inputs"] == digest(path / "probe_input.npz")
    n = int(data["train_n"])
    with np.load(path / "responses.npz") as f:
        s = f["final"]
        valid = f["inside"]
        assert len(f["repeat_ids"]) == 256 and meta["replay_states"] == 256
        np.testing.assert_allclose(
            f["initial"][:, :2], data["state"][:, :2] + data["state"][:, 5:] * 0.01, atol=1e-6
        )
        assert s.shape == (len(data["ep"]), 4, 7) and np.isfinite(s).all()
        np.testing.assert_array_equal(f["commands"], np.array([[0.25, 0], [-0.25, 0], [0, 0.25], [0, -0.25]]))
    assert int(valid[:n].sum()) == meta["train_n"] and int(valid[n:].sum()) == meta["test_n"]
    y = np.column_stack(
        (
            data["history"].reshape(len(s), 10),
            pose(data["state"]),
            delta(s[:, 1], s[:, 0]),
            delta(s[:, 3], s[:, 2]),
        )
    )
    return y, valid


def add_statistics(readout, data, features, path):
    y, valid = get_labels(path, data)
    n = int(data["train_n"])
    joint = np.column_stack((features[:n], y[:n]))[valid[:n]]
    mean = joint.mean(0)
    centered = joint - mean
    readout["response_mean"] = mean
    readout["response_cov"] = centered.T @ centered / len(joint)


def measure(readout, data, path, reg=RIDGE, return_errors=False):
    y, valid = get_labels(path, data)
    n = int(data["train_n"])
    held = np.column_stack((readout["held"], y[n:]))[valid[n:]]
    mean, cov = readout["response_mean"], readout["response_cov"]
    fit = y[:n][valid[:n]]
    centered = fit - fit.mean(0)
    np.testing.assert_allclose(mean[384:], fit.mean(0), atol=1e-8)
    np.testing.assert_allclose(cov[384:, 384:], centered.T @ centered / len(fit), atol=1e-8)
    results = {}
    estimates = {}
    truth = held[:, TARGET]
    for name, x in [
        ("hist", HISTORY),
        ("h", H),
        ("z", Z),
        ("hist_h", np.r_[HISTORY, H]),
        ("hist_z", np.r_[HISTORY, Z]),
        ("hist_pose", np.r_[HISTORY, POSITION]),
    ]:
        pred = predict(mean, cov, x, TARGET, held, reg)
        estimates[name] = (truth, pred)
        r = r2vec(truth, pred)
        results[name] = float(r.mean())
        results[name + "_xy"] = float(r[[0, 1, 3, 4]].mean())
        results[name + "_rot"] = float(r[[2, 5]].mean())
    if return_errors:
        return results, estimates, valid[n:]
    return results
