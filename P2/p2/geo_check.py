"""Post-hoc position diagnostic. Reads completed trajectories only. No controller calls or changes."""

import numpy as np
from common import aliases, TASK, OUT, ROOT, read, write, sha
from ik import teach_points, fk


def points(actual):
    return np.array([fk(actual[:6], "l")[0], fk(actual[7:13], "r")[0]])


def horizontal(tcp, marks):
    # Use the closer of the two possible matchings for an unoriented rod.
    a, b = (np.linalg.norm((tcp - ref)[:, :2], axis=1) * 1000 for ref in (marks, marks[::-1]))
    return a if max(a) <= max(b) else b


def diagnostic(data, model):
    u, s, a = [data[k] for k in ("commands", "states", "actual")]
    assert len(u) == len(s) == len(a) and u.shape == a.shape
    closed = (u[:, [6, 13]] < 0.2).all(1)
    i = np.flatnonzero(closed)
    touch = (s[:, 10] > 0) & closed
    base = dict(closes=bool(i.size), contact_at_any_close=bool(touch.any()), terminal_success=bool(s[-1, 11]))
    if not i.size:
        return base
    j = int(i[0])
    target = teach_points(s[j], model)
    tcp = points(a[j])
    e = horizontal(tcp, target)
    ep = horizontal(tcp, teach_points(s[0], model))
    return dict(
        **base,
        first_close=j,
        touches_at_first=bool(touch[j]),
        left_xy_mm=float(e[0]),
        right_xy_mm=float(e[1]),
        max_xy_mm=float(e.max()),
        vs_initial_xy_mm=float(ep.max()),
        commanded_xy_mm=float(horizontal(points(u[j]), target).max()),
        target_shift_mm=float(np.linalg.norm(s[j, :2] - s[0, :2]) * 1000),
    )


def test():
    from rt_adapter import make, obj
    from rt_expert import arm_state, measure
    import gc

    tag = "act_img_rel64"
    path = aliases(tag) / "3072/runs/test"
    scenes = [read(path / f"{i:03}.json") for i in range(50)]
    checks = []
    for model in (0, 2):
        x = next(r for r in scenes if r["model"] == model and r["success"])
        f = path / f"{x['index']:03}.npz"
        assert x["trace"] == sha(f)
        env = make(TASK, x["seed"], False)
        try:
            with np.load(f) as t:
                u = t["actions"]
                a, s = t["actual"], t["states"]
                assert int(env.model_id) == model
                q = []
                for i in range(len(a)):
                    if i:
                        env.take_action(u[i - 1])
                    np.testing.assert_array_equal(a[i], arm_state(env))
                    np.testing.assert_array_equal(s[i], measure(env))
                    measured = np.array(
                        [env.robot.get_left_tcp_pose()[:3], env.robot.get_right_tcp_pose()[:3]]
                    )
                    truth = np.array([obj(env).get_contact_point(k)[:3] for k in (0, 1)])
                    q.append(
                        [
                            float(np.linalg.norm(measured - points(a[i]), axis=1).max()) * 1000,
                            float(np.linalg.norm(truth - teach_points(s[i], model), axis=1).max()) * 1000,
                        ]
                    )
                errors = np.max(q, axis=0)
                row = dict(
                    tag=tag,
                    index=x["index"],
                    seed=x["seed"],
                    trace=x["trace"],
                    model=model,
                    frames=len(q),
                    tcp_max_mm=float(errors[0]),
                    mark_max_mm=float(errors[1]),
                    sight=diagnostic(t, model),
                )
                print("TCP CHECK", row, flush=True)
                assert errors.max() < 0.1
                checks.append(row)
        finally:
            env.close_env(clear_cache=False)
            gc.collect()
    write(
        OUT / "geometry/test.json",
        dict(probe=sha(ROOT / "p2/geo_check.py"), ik=sha(ROOT / "p2/ik.py"), checks=checks),
    )


if __name__ == "__main__":
    test()
