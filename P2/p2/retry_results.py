"""Independent release checks for the added controller. No test result is used to choose a controller."""

import argparse, gc
import numpy as np
from common import ROOT, OUT, sha, harray, read, write, aliases, S1
from retry_filter import closed, visual, score, LOC, STATS
from retained import score as held
from evidence import table

ROOT_TEST = LOC / "test"


def cases(arm, kind, scenes, model, plan):
    records = []
    reference = aliases(plan["actor"]) / "3072"
    assert plan["weights"] == sha(reference / "weights.pt")
    with np.load(S1 / "train.npz") as z:
        home, low, high = z["home"], z["low"], z["high"]
    for s in scenes:
        i = s["index"]
        f = ROOT_TEST / arm / kind / f"{i:03d}.json"
        q = read(f)
        assert (
            q["design"] == sha(LOC / "protocol.json")
            and q["arm"] == arm
            and q["kind"] == kind
            and q["split"] == "test"
        )
        assert (
            q["index"] == i
            and q["seed"] == s["seed"]
            and q["model"] == s["model"]
            and q["first"] == s["image"]
        )
        assert q["trace"] == sha(f.with_suffix(".npz")) and q["actor_verified"] and q["history_verified"]
        assert q["policy"] == plan["weights"] and q["detector"] == (sha(STATS) if arm == "visual" else None)
        with np.load(f.with_suffix(".npz")) as d:
            obs, h, b, u, x, c, touch, act = [
                d[k]
                for k in ("views", "history", "blocks", "actions", "states", "commands", "contacts", "actual")
            ]
            assert len(obs) == len(b) == len(h) == len(q["log"]) == q["blocks"] == (len(u) + 4) // 5
            assert len(u) == q["commands"] <= 400 and (len(u) == 400 or q["native"])
            assert len(x) == len(touch) == len(c) == len(act) == 1 + len(u)
            assert (u >= low - 1.0e-6).all() and (u <= high + 1.0e-6).all() and np.isfinite(u).all()
            assert harray(x[0]) == s["x"] and harray(d["first"]) == s["image"]
            np.testing.assert_array_equal(h[0], np.tile(home, (5, 1)))
            np.testing.assert_array_equal(h[1:], b[:-1])
            np.testing.assert_array_equal(b.reshape(-1, 14)[: len(u)], u)
            hit = (x[:, 2] > 0.80) & (c[:, [6, 13]] < 0.20).all(1)
            np.testing.assert_array_equal(x[:, 11].astype(bool), hit)
            assert not hit[:-1].any() and bool(hit[-1]) == q["native"]
            kept = held(d["hold"], x[0, 2])["held"] if hit[-1] else False
            assert kept == q["held"]
            signal = None
            count = 0
            for block, (image, prior, log) in enumerate(zip(obs, h, q["log"], strict=True)):
                count = count + 1 if closed(prior) else 0
                assert count == log["closed_blocks"]
                flag = False
                if signal is None and count:
                    if arm == "visual":
                        result = score(visual(image), model)
                        if result is not None:
                            assert abs(log["value"] - result) < 1e-5
                            flag = result > model["cut"]
                    elif arm == "timer":
                        flag = count >= 6
                if flag:
                    signal = block * 5
                assert flag == log["trigger"]
            assert signal == q["retry"]
            if signal is not None and len(u) >= signal + 80:
                np.testing.assert_array_equal(u[signal + 70 : signal + 80], np.tile(home, (10, 1)))
            assert bool(q["event"]) == q["triggered"]
            edge = None
            strict = False
            event_at = None
            if q["triggered"]:
                assert kind == "slip"
                a = d["event_series"]
                e = q["event"]
                event_at = e["at"]
                assert a.shape[0] == 161 and not a[:, 11].any()
                airborne = not bool(a[0, -1])
                assert a[0, 2] - x[0, 2] >= 0.035 and (a[0, 12:14] > 0).all()
                free = a[1:, 10] == 0
                detached = bool(np.any(np.convolve(free.astype(int), np.ones(10, dtype=int), "valid") >= 10))
                valid = (
                    airborne
                    and detached
                    and bool(np.any((a[1:, -1] > 0) & free & (a[0, 2] - a[1:, 2] >= 0.02)))
                )
                assert valid == q["effective"]
                if valid:
                    edge = ((e["at"] + 4) // 5) * 5
                    keys = u[:, [6, 13]]
                    op = np.flatnonzero((keys[edge:] > 0.65).all(1)) + edge
                    if len(op):
                        cl = np.flatnonzero((keys[op[0] + 1 :] < 0.20).all(1)) + op[0] + 1
                        if len(cl):
                            rows = (
                                (touch > 0).all(1)
                                & (c[:, [6, 13]] < 0.20).all(1)
                                & (x[:, 2] - x[0, 2] >= 0.02)
                            )
                            strict = bool(kept and np.any(rows[cl[0] + 1 :]))
            else:
                assert not q["effective"]
            assert strict == q["strict"]
            if kind == "slip":
                clean = ROOT_TEST / arm / "clean" / f.name
                nominal = read(clean)
                assert nominal["goal"] == q["goal"] and nominal["first"] == q["first"]
                with np.load(clean.with_suffix(".npz")) as o:
                    m = e["at"] if q["triggered"] else len(u) + 1
                    np.testing.assert_array_equal(x[:m], o["states"][:m])
                    np.testing.assert_array_equal(u[:m], o["actions"][:m])
                    if not q["triggered"]:
                        assert len(u) == len(o["actions"])
            if arm != "unchanged":
                base = ROOT_TEST / "unchanged" / kind / f.name
                assert read(base)["goal"] == q["goal"]
                with np.load(base.with_suffix(".npz")) as z:
                    n = signal if signal is not None else len(u)
                    np.testing.assert_array_equal(u[:n], z["actions"][:n])
                    np.testing.assert_array_equal(x[: n + 1], z["states"][: n + 1])
                    if signal is None:
                        assert len(u) == len(z["actions"])
        ok = bool(strict and (arm == "unchanged" or (signal is not None and signal >= edge)))
        row = {
            k: q[k]
            for k in (
                "index",
                "seed",
                "arm",
                "kind",
                "model",
                "commands",
                "native",
                "held",
                "triggered",
                "effective",
                "retry",
                "opening",
                "closing",
                "dual",
                "strict",
                "trace",
            )
        }
        row.update(
            grounded_retry=ok,
            detected=signal is not None,
            effective_detection=bool(signal is not None and edge is not None and signal >= edge),
            event_at=event_at,
            decision_delay=(signal - event_at if signal is not None and event_at is not None else None),
        )
        records.append(row)
    return records


def report(physics=False, folder=None):
    model = read(STATS)
    plan = read(LOC / "protocol.json")
    assert all(sha(ROOT / "p2" / s) == v for s, v in plan["code"].items())
    assert model["s1"] == sha(S1 / "train.npz") and model["code"] == sha(ROOT / "p2/retry_filter.py")
    assert sorted(model["source"]) == sorted(sha(p) for p in (LOC / "train").glob("*/*.npz"))
    scenes = read(LOC / "scenes.json")["accepted"]
    assert (
        len(scenes) == 16
        and len({s["seed"] for s in scenes}) == 16
        and all(x["seed"] >= 550000 for x in scenes)
    )
    seen = set()
    for split in ("train", "test", "dropcheck"):
        seen.update(x["image"] for x in read(OUT / "recovery" / f"scenes_{split}.json")["accepted"])
    assert not seen.intersection(s["image"] for s in scenes)
    groups = []
    rows = []
    tickets = []
    paired = []
    for arm in plan["arms"]:
        for kind in plan["kinds"]:
            entries = cases(arm, kind, scenes, model, plan)
            rows.extend(entries)
            totals = {
                k: sum(int(x[k]) for x in entries)
                for k in (
                    "native",
                    "held",
                    "triggered",
                    "effective",
                    "detected",
                    "effective_detection",
                    "strict",
                    "grounded_retry",
                )
            }
            groups.append(dict(arm=arm, kind=kind, n=len(entries), **totals))
            i = min(
                entries,
                key=lambda r: (not r["grounded_retry"], not r["effective"], not r["held"], r["index"]),
            )["index"]
            f = ROOT_TEST / arm / kind / f"{i:03d}.json"
            dest = LOC / "audit" / arm / (kind + ".json")
            if physics:
                from rec_audit import replay

                with np.load(f.with_suffix(".npz")) as d:
                    val = replay(scenes[i], kind, read(f), d)
                    write(dest, val)
                gc.collect()
            evidence = read(dest)
            assert evidence["trace"] == entries[i]["trace"] and evidence["exact"]
            tickets.append(evidence)
    for i in range(len(scenes)):
        block = [r for r in rows if r["index"] == i and r["kind"] == "slip"]
        assert len(block) == 3
        if all(r["effective"] and (r["retry"] is None or r["retry"] >= r["event_at"]) for r in block):
            assert len({x["event_at"] for x in block}) == 1
            refs = []
            for r in block:
                with np.load(ROOT_TEST / r["arm"] / "slip" / f"{i:03d}.npz") as tr:
                    refs.append(harray(tr["event_series"]))
            assert len(set(refs)) == 1
            paired.append(
                dict(
                    seed=block[0]["seed"],
                    index=i,
                    **{x["arm"]: x["grounded_retry"] for x in block},
                    event=refs[0],
                )
            )
    dest = folder or OUT / "tables/retry"
    table(dest / "retry.csv", groups)
    table(dest / "retry_scenes.csv", rows)
    table(dest / "retry_matched.csv", paired)
    info = dict(
        groups=groups,
        matched=paired,
        detector_train_cv=model["held_out_train"],
        detector=float(model["cut"]),
        n_neg=model["negative"],
        n_pos=model["positive"],
        reruns=tickets,
    )
    write(dest / "retry.json", info)
    return info, rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--physics", action="store_true")
    cfg = p.parse_args()
    detail, _ = report(cfg.physics)
    print("RETRY TEST", detail["groups"], "exactly matched drops", len(detail["matched"]), flush=True)
