"""Use P0 only as a separate feedback experiment. Never mix with the P1 three-seed estimates."""

from check_push import ROOT, write, read, digest
from metrics import OUT
import numpy as np


def anchor():
    x = ROOT / "evidence"
    if not (x / "INTACT_PUSHT_S3072/latency.json").is_file():
        x = ROOT / "a8-test/INTACT-A8/evidence"
    base = x / "INTACT_PUSHT_S3072"
    fixed = x / "INTACT_PUSHT_S3072-grouped"
    out = {}
    for folder, first, last, key in [
        (base, "fast", "short", "planning"),
        (fixed, "group25", "group5", "frequency"),
    ]:
        m = read(folder / "audit.json")
        paths = []
        hit = []
        errors = []
        for seed in [0, 1, 42]:
            earlier, later = (folder / "episodes" / f"{k}_seed{seed}" for k in (first, last))
            pair = [read(d / "evaluation.json") for d in (earlier, later)]
            steps = [[(r["episode"], r["start_step"]) for r in v["episodes"]] for v in pair]
            assert steps[0] == steps[1] and len(steps[0]) == 100
            assert all(not x["action_history_protocol"]["target_action_visible"] for x in pair)
            with np.load(earlier / "trace.npz") as a, np.load(later / "trace.npz") as b:
                n = 50 if key == "planning" else 5
                for name, k in [("actions", n), ("states", n + 1), ("goal", 100)]:
                    np.testing.assert_allclose(a[name][:k], b[name][:k], rtol=0, atol=1e-5, equal_nan=True)
                diff = float(np.nanmax(np.abs(a["actions"][:n] - b["actions"][:n])))
                errors.append(diff)
                if key == "planning":
                    assert diff == 0
                result = np.stack([data["success"].any(0) for data in (a, b)])
                assert result.shape == (2, 100)
                np.testing.assert_array_equal(
                    result, [[bool(k["success"]) for k in q["episodes"]] for q in pair]
                )
                hit.append(result)
                paths.extend(digest(q / "trace.npz") for q in (earlier, later))
        left, right = np.concatenate(hit, 1)
        diff = right.astype(int) - left.astype(int)
        expected = m["comparisons"][first + "__" + last]
        assert left.sum() == m["results"][first]["success"] and right.sum() == m["results"][last]["success"]
        assert (diff > 0).sum() == expected["gain"] and (diff < 0).sum() == expected["loss"]
        out[key] = dict(
            before=first,
            after=last,
            success=[int(left.sum()), int(right.sum())],
            n=len(diff),
            pp=float(100 * diff.mean()),
            gains=int((diff > 0).sum()),
            losses=int((diff < 0).sum()),
            actions_compared=n,
            max_step_error=max(errors),
            inputs=paths,
        )
    ms = read(base / "latency.json")["ms"]
    out["milliseconds"] = [ms[k]["median"] for k in ("plan5", "first_only")]
    write(OUT / "p0_anchor.json", out)
    print("Independent P0 pairs", [(k, x["success"]) for k, x in out.items() if isinstance(x, dict)])
    return out


if __name__ == "__main__":
    anchor()
