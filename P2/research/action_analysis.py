"""Verify and aggregate frozen action predictions on expert camera records."""

from pathlib import Path
import numpy as np
from common import ROOT, read, sha, harray, aliases, data_path
from probe_plan import OUTP
from evidence import table


def evaluate(where, source=OUTP / "command"):
    plan = read(source / "plan.json")
    assert (
        plan["protocol"] == sha(OUTP / "plan.json") and plan["holdout"] == read(OUTP / "plan.json")["holdout"]
    )
    assert plan["script"] == sha(Path(__file__).with_name("action_probe.py"))
    assert plan["evaluate"] == sha(ROOT / "p2/evaluate.py")
    tags = [f"ik_s{s}_{c}" for s in [1, 5] for c in ("B", "D", "ACT")]
    assert plan["tags"] == tags and plan["interventions"] == ["expert", "initial", "self"]
    arms = [i for i in range(14) if i not in (6, 13)]
    fingers = [6, 13]
    result = []
    summary = []
    metadata = None
    offsets = np.arange(-25, 16)
    series = {}
    bankfile = data_path("ik_s1") / "goals.npz"
    with np.load(bankfile) as z:
        bank = z["goals"]
        ids = z["train_ids"]
        prototype = z["prototype"]
    recordings = {
        s: OUTP / "ik" / f"{s}.npz" for s in plan["holdout"] if read(OUTP / "ik" / f"{s}.json")["success"]
    }

    def closed(q):
        return (q[:, :, fingers] < 0.2).all(2)

    for tag in tags:
        d = read(source / f"{tag}.json")
        assert d["tag"] == tag and d["plan"] == sha(source / "plan.json")
        assert d["archive"] == sha(source / f"{tag}.npz")
        fit = read(aliases(tag) / "3072/fit.json")
        assert d["actor"] == (fit["export"]["actor_sha256"] if fit["family"] == "bd" else fit["weights"])
        assert d["bank"] == fit["goal_sha256"] == sha(bankfile)
        assert [r["seed"] for r in d["rows"]] == list(recordings)
        if metadata is None:
            metadata = d["rows"]
        assert d["rows"] == metadata
        with np.load(source / f"{tag}.npz") as preds:
            assert len(preds.files) == len(metadata) * len(plan["interventions"])
            for r in metadata:
                s = r["seed"]
                assert r["goal"] == harray(bank[prototype[np.flatnonzero(ids == r["nearest"]).item()]])
                assert sha(recordings[s]) == r["source"]
                with np.load(recordings[s]) as z:
                    y = z["actions"]
                nb = len(y) // 5
                y = y[: nb * 5].reshape(-1, 5, 14)
                assert harray(y) == r["target"] and r["blocks"] == nb
                close_at = int(np.flatnonzero(closed(y))[0])
                first = close_at // 5
                assert first > 0 and first < nb
                for mode in plan["interventions"]:
                    v = preds[f"{s}_{mode}"]
                    assert v.shape == y.shape and np.isfinite(v).all()
                    np.testing.assert_array_equal(v[0], preds[f"{s}_expert"][0])
                    diff = np.abs(v.astype(float) - y)
                    selected = offsets + close_at
                    assert min(selected) >= 0 and max(selected) < nb * 5
                    series.setdefault((tag, mode), []).append(v.reshape(-1, 14)[selected][:, fingers].max(1))
                    if tag == tags[0] and mode == "expert":
                        series.setdefault(("teacher", "reference"), []).append(
                            y.reshape(-1, 14)[selected][:, fingers].max(1)
                        )
                    captured = closed(v)
                    mark = np.flatnonzero(captured)
                    result.append(
                        dict(
                            tag=tag,
                            mode=mode,
                            seed=s,
                            windows=nb,
                            arm_rad=float(diff[:, :, arms].mean()),
                            finger=float(diff[:, :, fingers].mean()),
                            expert_tick=close_at + 1,
                            actor_tick=int(mark[0] + 1) if len(mark) else None,
                            will_close=bool(captured.any()),
                            same_block=bool(captured[first].any()),
                            first_same_block=bool(len(mark) and mark[0] // 5 == first),
                            close_finger=float(diff[first][:, fingers].mean()),
                        )
                    )
        for mode in plan["interventions"]:
            group = [x for x in result if x["tag"] == tag and x["mode"] == mode]
            assert len(group) == len(metadata)
            summary.append(
                dict(
                    tag=tag,
                    mode=mode,
                    n=len(group),
                    windows=sum(x["windows"] for x in group),
                    **{
                        k: round(float(np.mean([r[k] for r in group])), 6)
                        for k in ["arm_rad", "finger", "close_finger"]
                    },
                    **{k: sum(r[k] for r in group) for k in ["will_close", "same_block", "first_same_block"]},
                )
            )
    table(where / "action_trials.csv", result)
    table(where / "action_probe.csv", summary)
    records = []
    curves = []
    for (k, cond), a in series.items():
        assert len(a) == 16
        line = np.median(np.asarray(a, dtype=float), axis=0)
        curves.append(dict(tag=k, mode=cond, values=line.round(5).tolist()))
        for i, v in zip(offsets, line, strict=True):
            records.append(dict(tag=k, mode=cond, offset=i, gripper=v))
    table(where / "action_curves.csv", records)
    return summary, curves
