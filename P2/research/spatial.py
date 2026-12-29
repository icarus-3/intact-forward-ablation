"""Additional on-trajectory diagnosis using the same rollouts, with no further learned parameters."""

import numpy as np
from common import ROOT, OUT, read, sha
from geo_check import points, teach_points, diagnostic
from retained import source
from evidence import table


def verify():
    doc = read(OUT / "geometry/test.json")
    assert sha(ROOT / "p2/geo_check.py") == doc["probe"] and sha(ROOT / "p2/ik.py") == doc["ik"]
    assert sorted(x["model"] for x in doc["checks"]) == [0, 2]
    for r in doc["checks"]:
        name = source(r["tag"], 3072) / "runs/test" / f"{r['index']:03}.npz"
        assert sha(name) == r["trace"] and r["tcp_max_mm"] < 0.1 and r["mark_max_mm"] < 0.1
        with np.load(name) as f:
            assert len(f["states"]) == r["frames"]
            q = diagnostic(f, r["model"])
            assert q.keys() == r["sight"].keys()
            for k in q:
                assert abs(q[k] - r["sight"][k]) < 1e-5, (k, q[k], r["sight"][k])
    return doc


def diagnose(cells, folder, must):
    all_rows = []
    summary = {}
    for label, m in cells.items():
        logs = source(m["tag"], m["train_seed"] or 3072) / "runs/test"
        session = []
        for i, item in enumerate(m["trials"]):
            file = logs / f"{i:03}.npz"
            trail = read(file.with_suffix(".json"))
            assert item["seed"] == trail["seed"]
            with np.load(file) as data:
                sample = diagnostic(data, item["model"])
                row = dict(
                    id=label, seed=item["seed"], model=item["model"], held=item["held"], index=i, **sample
                )
                assert row["terminal_success"] == item["success"]
                assert row["contact_at_any_close"] == item["contact_closed"]
                assert row.get("first_close") == item["first_closed"]
                if row["closes"]:
                    j = row["first_close"]
                    current = points(data["actual"][j])
                    initial = teach_points(data["states"][0], item["model"])
                    start = initial.mean(axis=0)[:2] * 1e3
                    center = current.mean(axis=0)[:2] * 1e3
                    row.update(
                        start_x=float(start[0]),
                        start_y=float(start[1]),
                        tcp_x=float(center[0]),
                        tcp_y=float(center[1]),
                        center_initial_mm=float(np.linalg.norm(center - start)),
                    )
                    assert (
                        row["max_xy_mm"] >= 0 and row["vs_initial_xy_mm"] + 1e-6 >= row["center_initial_mm"]
                    )
                all_rows.append(row)
                session.append(row)
        assert len(session) == 50
        subset = [r for r in session if r["closes"]]
        assert (
            len(subset) == m["grip"] and sum(r["contact_at_any_close"] for r in subset) == m["contact_closed"]
        )

        def median(k, rows):
            if not rows:
                return None
            return round(float(np.median([x[k] for x in rows])), 2)

        left = [x for x in subset if x["held"]]
        lost = [x for x in subset if not x["held"]]
        metrics = dict(
            id=label,
            episodes=50,
            closed=len(subset),
            no_closure=50 - len(subset),
            contact=m["contact_closed"],
            native=m["native"],
            held=m["held"],
            at_first=sum(x["touches_at_first"] for x in subset),
            median_step=median("first_close", subset),
            median_worst_side_xy_mm=median("max_xy_mm", subset),
            median_worst_held_mm=median("max_xy_mm", left),
            median_worst_lost_mm=median("max_xy_mm", lost),
            median_initial_center_mm=median("center_initial_mm", subset),
            median_initial_worst_side_mm=median("vs_initial_xy_mm", subset),
            median_commanded_worst_side_mm=median("commanded_xy_mm", subset),
            median_object_displacement_mm=median("target_shift_mm", subset),
        )
        summary[label] = metrics
    table(folder / "spatial.csv", list(summary.values()))
    table(folder / "first_close.csv", all_rows)
    brief = [
        {
            k: round(r[k], 2) if isinstance(r[k], float) else r[k]
            for k in (
                "id",
                "seed",
                "model",
                "held",
                "start_x",
                "start_y",
                "tcp_x",
                "tcp_y",
                "first_close",
                "max_xy_mm",
            )
        }
        for r in all_rows
        if r["closes"]
    ]
    return dict(cells=summary, dots=brief, proof=verify() if must else None)
