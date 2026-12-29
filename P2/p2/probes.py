"""Read-only checks of the two exploratory counterfactuals. Scores stay separate from primary reports."""

from common import OUT, ROOT, sha, read, write, aliases
from evidence import table
from retained import score
from recovery_stats import R
import numpy as np


def episodes(tag, kind):
    a = read(R / "audit" / tag / (kind + ".json"))
    assert a["protocol"] == sha(R / "plan.json") and a["actor"] == sha(aliases(tag) / "3072/weights.pt")
    assert len(a["rows"]) == a["n"] == 16
    return a["rows"]


def check_trace(d, q):
    s = d["states"]
    c = d["commands"]
    u = d["actions"]
    h = d["history"]
    b = d["blocks"]
    assert len(u) == q["commands"] and len(s) == len(c) == len(u) + 1
    assert len(h) == len(b) == (len(u) + 4) // 5
    np.testing.assert_array_equal(b.reshape(-1, 14)[: len(u)], u)
    np.testing.assert_array_equal(h[1:], b[:-1])
    ok = (s[:, 2] > 0.80) & (c[:, [6, 13]] < 0.2).all(1)
    np.testing.assert_array_equal(ok, s[:, 11].astype(bool))
    assert bool(ok[-1]) == q["native"] and not np.any(ok[:-1]) and (ok[-1] or len(u) == 400)
    kept = score(d["tail"], s[0, 2])["held"] if ok[-1] else False
    assert q["held"] == kept


def visual(folder):
    probe = R / "visual_control"
    config = read(probe / "protocol.json")
    tag = config["tag"]
    assert config["code"] == sha(ROOT / "p2/visual_control.py") and config["actor"] == sha(
        aliases(tag) / "3072/weights.pt"
    )
    reference = episodes(tag, "clean")
    results = []
    report = []
    for kind in config["kinds"]:
        valid = []
        for x, m in zip(episodes(tag, kind), reference, strict=True):
            i = x["index"]
            f = probe / kind / f"{i:03d}.json"
            q = read(f)
            assert (
                q["record"] == x["trace"] and q["nominal"] == m["trace"] and q["eligible"] == x["effective"]
            )
            assert q["seed"] == x["seed"] == m["seed"] and q["nominal_horizon"] == m["commands"]
            if not q["eligible"]:
                continue
            assert q["sha"] == sha(f.with_suffix(".npz"))
            assert (
                q["real_held"] == x["held"]
                and q["real_native"] == x["native"]
                and q["real_commands"] == x["commands"]
            )
            assert q["held_same_time"] == bool(q["held"] and q["commands"] <= m["commands"])
            assert q["real_held_same_time"] == bool(x["held"] and x["commands"] <= m["commands"])
            source = R / "test" / tag
            with (
                np.load(f.with_suffix(".npz")) as z,
                np.load(source / "clean" / f.with_suffix(".npz").name) as clean,
                np.load(source / kind / f.with_suffix(".npz").name) as disturbed,
            ):
                check_trace(z, q)
                np.testing.assert_array_equal(z["event_series"], disturbed["event_series"])
                cut = min(q["commands"], m["commands"])
                np.testing.assert_array_equal(z["actions"][:cut], clean["actions"][:cut])
                np.testing.assert_array_equal(
                    z["feed_index"], np.arange(len(z["blocks"])).clip(max=len(clean["views"]) - 1)
                )
            valid.append(q)
        results.extend(valid)
        out = {
            k: sum(x[k] for x in valid)
            for k in ["real_native", "real_held", "native", "held", "real_held_same_time", "held_same_time"]
        }
        out.update(
            only_realtime=sum(x["real_held"] and not x["held"] for x in valid),
            only_recorded=sum(x["held"] and not x["real_held"] for x in valid),
            repeats=sum(x["repeats"] > 0 for x in valid),
        )
        report.append(dict(kind=kind, eligible=len(valid), **out))
    table(folder / "feedback_trials.csv", results)
    table(folder / "feedback.csv", report)
    return report


def limits(folder):
    probe = R / "limit_probe"
    config = read(probe / "protocol.json")
    tag = config["model"]
    assert config["code"] == sha(ROOT / "p2/limit_probe.py") and config["weight"] == sha(
        aliases(tag) / "3072/weights.pt"
    )
    a, b = np.array(config["old"], dtype="f4")
    x, y = np.array(config["expanded"], dtype="f4")
    assert (x <= a).all() and (y >= b).all() and ((a > x) | (b < y)).any()
    results = []
    report = []
    for kind in ["clean", "move", "bump", "slip"]:
        rows = []
        for u in episodes(tag, kind):
            i = u["index"]
            f = probe / kind / f"{i:03d}.json"
            r = read(f)
            assert r["original"] == u["trace"] and r["seed"] == u["seed"] and r["kind"] == kind
            expected = r["original_scores"]
            assert all(u[k] == v for k, v in expected.items())
            with np.load(R / "test" / tag / kind / f.with_suffix(".npz").name) as src:
                ref = src["actions"]
                start = np.flatnonzero((((ref <= a) & (x < a)) | ((ref >= b) & (y > b))).any(axis=1))
                assert r["touched"] == bool(len(start)) and r["first_touch"] == (
                    int(start[0]) + 1 if len(start) else 0
                )
            if r["touched"]:
                assert sha(f.with_suffix(".npz")) == r["trace"]
                with np.load(f.with_suffix(".npz")) as d:
                    check_trace(d, r)
                    np.testing.assert_array_equal(ref[: start[0]], d["actions"][: start[0]])
                    assert r["diverged"] == (not np.array_equal(ref, d["actions"]))
            else:
                assert r["trace"] == u["trace"] and not r["diverged"] and all(u[k] == r[k] for k in expected)
            rows.append(
                {
                    **{k: v for k, v in r.items() if k not in ("event", "original_scores")},
                    **{"old_" + k: v for k, v in expected.items()},
                }
            )
        results.extend(rows)
        stats = {
            k: sum(v[k] for v in rows)
            for k in (
                "touched",
                "diverged",
                "old_native",
                "native",
                "old_held",
                "held",
                "old_strict",
                "strict",
                "old_effective",
                "effective",
            )
        }
        report.append(dict(kind=kind, n=len(rows), **stats))
    table(folder / "limit_trials.csv", results)
    table(folder / "limit_summary.csv", report)
    return report


def build(folder=None):
    d = folder or OUT / "tables/probes"
    report = dict(visual=visual(d), limits=limits(d))
    write(d / "probes.json", report)
    return report


if __name__ == "__main__":
    print(build())
