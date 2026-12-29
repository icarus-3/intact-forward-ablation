"""Revalidate optional regenerated CPU outputs. No change to experiment artifacts."""

from readout import DST, read, sha
from probe_plan import OUTP, check
import numpy as np


def compare(source, fresh, action):
    a = sorted(x.name for x in source.glob("*.npz"))
    b = sorted(x.name for x in fresh.glob("*.npz"))
    assert len(a) > 0 and a == b
    if action:
        assert read(source / "plan.json") == read(fresh / "plan.json")
    else:
        base, updated = [read(d / "index.json") for d in (source, fresh)]
        assert {k: v for k, v in base.items() if k != "files"} == {
            k: v for k, v in updated.items() if k != "files"
        }
    n = 0
    worst = 0.0
    for f in a:
        if action:
            rec, rc = [read((d / f).with_suffix(".json")) for d in (source, fresh)]
            assert rec.pop("archive") == sha(source / f) and rc.pop("archive") == sha(fresh / f)
            assert rec == rc
        else:
            assert base["files"][f] == sha(source / f) and updated["files"][f] == sha(fresh / f)
        with np.load(source / f) as z, np.load(fresh / f) as w:
            assert set(z.files) == set(w.files)
            for k in z.files:
                x, y = z[k], w[k]
                assert (
                    x.shape == y.shape
                    and x.dtype == y.dtype
                    and np.isfinite(x).all()
                    and np.isfinite(y).all()
                )
                if action or k in ("z", "current", "future", "predicted", "swapped", "trajectory_z"):
                    worst = max(worst, float(np.max(np.abs(x - y))))
                    np.testing.assert_allclose(x, y, rtol=1e-4, atol=1e-5, err_msg=f + " " + k)
                else:
                    np.testing.assert_array_equal(x, y)
                n += 1
    print("Verified", source.name, len(a), "files", n, "arrays. Largest absolute change", worst, flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Do not disable assertions")
    check()
    compare(OUTP / "features", DST / "recomputed_features", False)
    compare(OUTP / "command", DST / "recomputed_commands", True)
