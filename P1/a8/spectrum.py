"""Descriptive spectrum of the frozen image features. No labels or model fitting."""

import numpy as np
from probe_math import H, Z


def spectrum(moments):
    test = moments["held"].astype("float64")
    center = test.mean(0)
    held = test - center
    stats = {}
    rows = []
    for split, size, mu, cov in [
        ("train", int(moments["train_n"]), moments["train_mean"], moments["train_cov"]),
        ("held", len(test), center, (held.T @ held) / len(test)),
    ]:
        for layer, ids in (("h", H), ("z", Z)):
            matrix = cov[np.ix_(ids, ids)]
            eig = np.linalg.eigvalsh(matrix)[::-1]
            assert eig[-1] > -1e-8 and np.isfinite(eig).all()
            eig = np.maximum(eig, 0.0)
            total = eig.sum()
            np.testing.assert_allclose(total, np.trace(matrix), atol=1e-8)
            if split == "held":
                sv = np.linalg.svd(held[:, ids], compute_uv=False)
                np.testing.assert_allclose(eig, sv**2 / size, rtol=1e-7, atol=1e-8)
            share = eig / total
            nonzero = share[share > 0]
            rank = float(np.exp(-np.dot(nonzero, np.log(nonzero))))
            fraction = float(total / (total + mu[ids] @ mu[ids]))
            assert 1 <= rank <= 192 + 1e-8 and 0 < fraction <= 1
            stats[split + "_" + layer] = dict(
                effective_rank=rank,
                centered_energy_fraction=fraction,
                n=size,
                top_fraction=float(share[0]),
            )
            rows.extend(
                dict(
                    split=split,
                    layer=layer,
                    n=size,
                    component=i + 1,
                    eigenvalue=float(e),
                    fraction=float(s),
                    effective_rank=rank,
                    centered_energy_fraction=fraction,
                )
                for i, (e, s) in enumerate(zip(eig, share))
            )
    return stats, rows
