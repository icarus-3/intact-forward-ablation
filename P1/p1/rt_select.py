"""Lock the action parameterization on pooled development results. No test episode is read."""

import argparse
from scene_ids import scene_ids
from rt_tables import read, write, digest, RT


def pooled(task, exp):
    path = RT / task / exp / "4002"
    rows = []
    setup = None
    for g in "BD":
        fit = read(path / g / "fit.json")
        settings = read(path / g / "settings.json")
        assert all(fit[k] == v for k, v in settings.items())
        if setup is None:
            setup = settings
        assert settings == dict(setup, group=g, prediction_weight=int(g == "D"))
        assert fit["steps"] * fit["batch"] == 25600
        for i in range(8):
            fp = path / g / "runs/dev" / f"{i:03d}.json"
            d = read(fp)
            assert (
                d["index"] == i
                and d["training_seed"] == 4002
                and d["seed"] == scene_ids(task, "dev")[i]["seed"]
            )
            assert d["start"] == 0 and d["group"] == g
            assert d["success"] or d["commands"] == 400
            assert d["initial_state_sha256"] and d["actor_sha256"] == fit["export"]["actor_sha256"]
            if g == "D":
                assert all(
                    d[k] == rows[i][k]
                    for k in ["initial_state_sha256", "initial_view_sha256", "goal_sha256", "goal_id"]
                )
            rows.append(d)
    criteria = ("success", "grasp", "contact_closed", "contact")
    counts = {k: sum(int(x[k]) for x in rows) for k in criteria}
    rank = list(counts.values()) + [int(setup["kind"] == "relative")]
    return dict(
        exp=exp,
        kind=setup["kind"],
        counts=counts,
        rank=rank,
        steps=setup["steps"],
        batch=setup["batch"],
        trainer=setup["trainer"],
        data_sha256=setup["data_sha256"],
        traces=[x["trace"] for x in rows],
    )


def select(task, options):
    d = [pooled(task, exp) for exp in options]
    assert d[0]["kind"] == "relative"
    if len(d) == 1:
        assert d[0]["counts"]["success"] > 0
    else:
        assert len(d) == 2 and d[1]["kind"] == "absolute"
    assert all(len(set(r[k] for r in d)) == 1 for k in ("data_sha256", "trainer", "steps", "batch"))
    selected = max(d, key=lambda x: x["rank"])
    out = RT / task / "selection.json"
    record = dict(
        task=task,
        development_seed=4002,
        development_envs=[r["seed"] for r in scene_ids(task, "dev")],
        test_scenes=digest(RT / task / "scenes/test.json"),
        n_per_arm=8,
        options=d,
        choice=selected["exp"],
        kind=selected["kind"],
        batch=selected["batch"],
        steps=selected["steps"],
        groups=["B", "D"],
        training_seeds=[3072, 3073, 3074],
        test_start=100000,
        test_episodes=50,
        forecast=False,
    )
    if out.exists():
        assert read(out) == record
    else:
        assert not (RT / task / "clean").exists()
        write(out, record)
    print("Locked", task, selected["kind"], [r["counts"] for r in d], digest(out))
    return record


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task")
    p.add_argument("experiments", nargs="+")
    a = p.parse_args()
    select(a.task, a.experiments)
