"""Exploratory readouts using the same ground-truth pose and history in all eight cells.

Only uses stored train moments and held-out features. The caller must keep the base
readouts unchanged, as recorded in the original per-group probe.json files.
"""

import numpy as np
from probe_math import HISTORY, Z, NOW, DELTA5, DELTA25, labels, predict, r2vec
from responses import POSITION, TARGET, get_labels


def pose_control(m, data, protocol, scores, errors, response_scores, response_errors, mask):
    n = int(data["train_n"])
    trial = np.column_stack((m["held"], labels(data)[n:]))
    y, valid = get_labels(protocol, data)
    np.testing.assert_array_equal(valid[n:], mask)
    targets = np.column_stack((m["held"], y[n:]))[mask]
    np.testing.assert_allclose(trial[mask][:, NOW], targets[:, POSITION], rtol=1e-6, atol=1e-7)

    def estimate(source, test, current, target, baseline, name, values, estimates):
        mu, cov = m[source + "_mean"], m[source + "_cov"]
        x = np.r_[HISTORY, current]
        z = np.r_[x, Z]
        assert np.intersect1d(z, target).size == 0 and len(set(z)) == 208
        truth = test[:, target]
        ordinary = predict(mu, cov, x, target, test)
        np.testing.assert_allclose(r2vec(truth, ordinary).mean(), values[baseline], atol=1e-9)
        joint = predict(mu, cov, z, target, test)
        estimates[name] = (truth, joint)
        values[name] = float(r2vec(truth, joint).mean())

    for steps, target in [(5, DELTA5), (25, DELTA25)]:
        estimate("train", trial, NOW, target, f"hist_pose_{steps}", f"hist_pose_z_{steps}", scores, errors)
    estimate(
        "response", targets, POSITION, TARGET, "hist_pose", "hist_pose_z", response_scores, response_errors
    )
