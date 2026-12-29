"""Verify the held-out autonomous and same-state recovery tests without importing a policy or a simulator."""

import numpy as np
from common import OUT, ROOT, read, write, sha, harray, aliases, data_path
from evidence import table
from retained import score

R = OUT / "recovery"
DEST = OUT / "tables/recovery"


def count(rows, keys):
    return {k: sum(bool(x[k]) for x in rows) for k in keys}


def test(tag, kind, scenes, weight, plan):
    audit = read(R / "audit" / tag / (kind + ".json"))
    assert (
        audit["actor"] == weight
        and audit["protocol"] == plan
        and audit["code"] == sha(ROOT / "p2/rec_audit.py")
    )
    assert len(audit["reruns"]) >= 1 and all(x["exact"] for x in audit["reruns"])
    assert len(audit["rows"]) == audit["n"] == len(scenes)
    rows = []
    for x, s in zip(audit["rows"], scenes, strict=True):
        f = R / "test" / tag / kind / f"{s['index']:03d}.json"
        q = read(f)
        assert all(
            x[k] == q[k]
            for k in (
                "index",
                "seed",
                "kind",
                "tag",
                "model",
                "trace",
                "blocks",
                "commands",
                "effective",
                "native",
                "held",
                "triggered",
                "recovered",
                "recovered_held",
            )
        )
        assert (
            q["first"] == s["image"]
            and x["seed"] == s["seed"]
            and q["actor"] == weight
            and q["code"] == sha(ROOT / "p2/recovery.py")
        )
        assert (
            not q["script"]
            and not q["for_training"]
            and not q["takeover_data"]
            and x["trace"] == sha(f.with_suffix(".npz"))
        )
        event = q["event"] or {}
        with np.load(f.with_suffix(".npz")) as d:
            v = d["states"]
            assert len(v) == x["commands"] + 1 and bool(v[-1, 11]) == x["native"]
            if x["native"]:
                assert score(d["hold"], v[0, 2])["held"] == x["held"]
            else:
                assert x["commands"] == 400 and not x["held"]
            if event:
                assert x["triggered"] and event["kind"] == kind
                if kind == "slip" and x["effective"]:
                    assert (
                        event["max_drop"] >= 0.020 and event["free"] >= 10 and event["table_free_ticks"] > 0
                    )
            if x["strict"]:
                assert x["effective"] and x["recovered_held"] and x["saw_after"] and x["after_grasp"]
                assert kind != "slip" or x["opened_closed"]
        rows.append(
            dict(
                **x,
                actor=weight,
                goal=q["goal"],
                event_step=event.get("at"),
                drop_mm=round(1000 * event.get("max_drop", 0), 3),
                displacement_mm=round(1000 * event.get("displacement", 0), 3),
                table_ticks=event.get("table_free_ticks"),
            )
        )
    for k, v in audit["counts"].items():
        assert sum(x[k] for x in rows) == v
    return rows


def switched(tag, kind, parent, weight):
    i = parent["index"]
    file = R / "paired" / tag / kind / f"{i:03d}.json"
    q = read(file)
    assert (
        q["index"] == i
        and q["tag"] == tag
        and q["actor"] == weight
        and q["seed"] == parent["seed"]
        and q["kind"] == kind
    )
    assert q["parent"] == parent["trace"] and q["parent_hold"] == parent["recovered_held"]
    edge = 5 * (((parent["event_step"] or 0) + 4) // 5)
    assert q["switch"] == edge and q["eligible"] == bool(
        parent["effective"] and parent["commands"] > edge > 0
    )
    if not q["eligible"]:
        return None
    assert q["trace"] == sha(file.with_suffix(".npz"))
    base = R / "test" / parent["tag"] / kind / file.with_suffix(".npz").name
    with np.load(file.with_suffix(".npz")) as d, np.load(base) as b:
        h = d["history"]
        y = d["actions"]
        u = d["blocks"]
        states = d["states"]
        c = d["commands"]
        touch = d["contacts"]
        assert q["commands"] == edge + len(y) <= 400
        assert len(h) == len(u) == (len(y) + 4) // 5
        assert len(c) == len(states) == len(touch) == len(y) + 1
        np.testing.assert_array_equal(h[0], b["history"][edge // 5])
        np.testing.assert_array_equal(h[1:], u[:-1])
        np.testing.assert_array_equal(y, u.reshape(-1, 14)[: len(y)])
        np.testing.assert_array_equal(states[0], b["states"][edge])
        np.testing.assert_array_equal(c[0], b["commands"][edge])
        np.testing.assert_array_equal(d["views"][0], b["views"][edge // 5])
        assert (
            q["history"] == harray(h[0])
            and q["first_view"] == harray(d["views"][0])
            and q["switch_state"] == harray(states[0])
        )
        ground = float(b["states"][0, 2])
        closed = (c[:, [6, 13]] < 0.2).all(1)
        goal = closed & (states[:, 2] > 0.8)
        np.testing.assert_array_equal(goal, states[:, 11].astype(bool))
        assert not goal[:-1].any() and bool(goal[-1]) == q["native"]
        held = score(d["tail"], ground)["held"] if q["native"] else False
        touched = bool(np.any((closed & (np.min(touch, axis=1) > 0) & (states[:, 2] > ground + 0.020))[1:]))
        j = np.flatnonzero((y[:, [6, 13]] > 0.65).all(1))
        retry = bool(len(j) and np.any((y[j[0] + 1 :][:, [6, 13]] < 0.2).all(1)))
        assert q["reacquired"] == touched and q["held"] == held and q["open_then_close"] == retry
        assert q["strict"] == bool(touched and held and (kind != "slip" or retry))
        probe = q["visual_change"]
        if probe is not None:
            dy = np.abs(d["no_event_command"] - u[0])
            assert float(np.delete(dy, [6, 13], axis=1).mean()) == probe["arm_rad"]
            assert float(dy[:, [6, 13]].mean()) == probe["jaw"]
    info = {k: v for k, v in q.items() if k not in ("visual_change", "seconds")}
    return dict(
        **info,
        parent_strict=parent["strict"],
        probe_arm=(probe or {}).get("arm_rad"),
        probe_jaw=(probe or {}).get("jaw"),
    )


def run():
    plan = read(R / "plan.json")
    branch = read(R / "branch.json")
    mark = sha(R / "plan.json")
    assert branch["manifest"] == mark
    assert all(sha(ROOT / "p2" / k) == h for k, h in plan["code"].items())
    first, clean, mix = plan["allowed_agents"]
    assert branch["actors"] == [clean, mix] and branch["parent"] == first
    scenes = read(R / "scenes_test.json")["accepted"]
    training = read(R / "scenes_train.json")["accepted"]
    assert len(scenes) == plan["test_size"]
    assert not {x["seed"] for x in scenes} & {x["seed"] for x in training}
    assert not {x["image"] for x in scenes} & {x["image"] for x in training}
    labels = read(data_path("corrected") / "data.json")
    assert labels["plan"] == mark
    spec = {}
    for tag in plan["allowed_agents"]:
        folder = aliases(tag) / str(plan["seed"])
        f = read(folder / "fit.json")
        assert f["weights"] == sha(folder / "weights.pt") and f["history"] == sha(folder / "metrics.jsonl")
        spec[tag] = f
    assert all(
        spec[clean][k] == spec[mix][k]
        for k in (
            "paired_first_half",
            "init",
            "parameters",
            "parent",
            "batch",
            "steps",
            "seed",
            "lr",
            "plan",
            "scale",
        )
    )
    assert spec[clean]["parent"] == spec[first]["weights"] and spec[mix]["plan"] == mark
    assert (
        spec[mix]["data_sha256"] == labels["data_sha256"]
        and spec[clean]["data_sha256"] == spec[first]["data_sha256"] == labels["parent_sha256"]
    )
    cells = []
    rows = []
    active = []
    paired = []
    by = {}
    for tag in plan["allowed_agents"]:
        for k in plan["evaluation"]:
            q = test(tag, k, scenes, spec[tag]["weights"], mark)
            by[tag, k] = q
            rows.extend(q)
            stats = count(
                q, ["native", "held", "triggered", "effective", "recovered", "recovered_held", "strict"]
            )
            n = stats["effective"]
            strict = stats["strict"]
            base = by[first, "clean"]
            assert [x["goal"] for x in base] == [x["goal"] for x in q]
            cells.append(
                dict(
                    tag=tag,
                    kind=k,
                    n=len(q),
                    **stats,
                    strict_per_effective=strict / n if n else None,
                    observed=sum(x["saw_after"] and x["effective"] for x in q),
                    retry=sum(x["effective"] and x["opened_closed"] for x in q),
                )
            )
    for k in plan["kinds"]:
        matched = [[], []]
        for parent in by[first, k]:
            a, b = [switched(t, k, parent, spec[t]["weights"]) for t in (clean, mix)]
            assert (a is None) == (b is None)
            if a is None:
                continue
            assert all(
                a[t] == b[t]
                for t in [
                    "first_view",
                    "history",
                    "switch",
                    "switch_state",
                    "parent",
                    "seed",
                    "kind",
                    "parent_strict",
                ]
            )
            active.extend([a, b])
            matched[0].append(a)
            matched[1].append(b)
        u, v = matched
        head = dict(
            kind=k,
            n=len(u),
            parent=sum(q["parent_strict"] for q in u),
            only_mix=sum(y["strict"] and not x["strict"] for x, y in zip(u, v)),
            only_clean=sum(x["strict"] and not y["strict"] for x, y in zip(u, v)),
        )
        for name, data in zip(["clean", "mix"], matched):
            head.update(
                {
                    name + "_" + key: val
                    for key, val in count(
                        data, ["strict", "native", "held", "open_then_close", "reacquired"]
                    ).items()
                }
            )
            w = [x["probe_arm"] for x in data if x["probe_arm"] is not None]
            head[name + "_probe_n"] = len(w)
            head[name + "_probe_median_rad"] = float(np.median(w)) if w else None
        paired.append(head)
    table(DEST / "autonomous.csv", cells)
    table(DEST / "autonomous_episodes.csv", rows)
    table(DEST / "branch.csv", paired)
    table(DEST / "branch_episodes.csv", active)
    summary = dict(
        cells=cells,
        paired=paired,
        aggregate=labels["added"],
        trials=labels["trials"],
        correction_labels=labels["teacher_commands"],
        command_overflow=labels["commands_outside"],
        plan=mark,
        code=sha(__file__),
    )
    write(DEST / "summary.json", summary)
    return summary, rows, active


if __name__ == "__main__":
    s, rows, active = run()
    print("Verified", len(rows), "autonomous episodes and", len(active), "branches.")
    print("Tables", DEST)
