"""Task disturbances. Mechanics and privileged trigger logic run ONLY on the simulator side."""

import numpy as np
import sapien
import ik
from rt_adapter import qpos, obj
from rt_expert import measure, arm_state
from verify_grasp import freeze_step, sides

KINDS = ["move", "bump", "slip"]
CONFIG = dict(
    move_after=20,
    move_m=0.070,
    bump_speed=0.68,
    bump_min_displacement=0.015,
    bump_clearance=0.055,
    bump_xy=0.075,
    slip_lift=0.035,
    slip_fall=0.020,
    slip_min_free_ticks=10,
    slip_ticks=160,
    settle_ticks=38,
)


def distances(env, s):
    actual = arm_state(env)
    pts = ik.teach_points(s[:7], env.model_id)
    pts = pts[pts[:, 0].argsort()]
    tips = np.array([ik.fk(actual[j * 7 : j * 7 + 6], side)[0] for j, side in enumerate("lr")])
    diff = tips - pts
    return np.linalg.norm(diff[:, :2], axis=1), diff[:, 2]


def eligible(env, kind, ground, t):
    if kind == "clean" or env.eval_success:
        return False
    if kind == "move":
        return t == CONFIG["move_after"]
    if kind == "bump":
        if t < 26 or min(qpos(env)[[6, 13]]) < 0.75:
            return False
        state = measure(env)
        if state[10] != 0:
            return False
        gap, above = distances(env, state)
        return bool(
            gap.max() <= CONFIG["bump_xy"] and above.max() <= CONFIG["bump_clearance"] and above.min() > 0.006
        )
    assert kind == "slip"
    if max(qpos(env)[[6, 13]]) >= 0.2:
        return False
    return bool(measure(env)[2] - ground >= CONFIG["slip_lift"] and min(sides(env)) > 0)


def horizontal(env, state, seed, dist):
    pts = ik.teach_points(state[:7], env.model_id)
    d = pts[1, :2] - pts[0, :2]
    v = np.array([-d[1], d[0]])
    v = v / np.linalg.norm(v) * (1 - 2 * (int(seed) % 2))
    center = np.array([0, -0.15])
    # Prefer free space on the table. Never use the held-out grasp outcome to select the direction.
    for vec in (
        v,
        -v,
        np.array([1.0, 0.0]),
        np.array([-1.0, 0.0]),
        np.array([0.0, 1.0]),
        np.array([0.0, -1.0]),
    ):
        if (np.abs(state[:2] + dist * vec - center) <= np.array([0.153, 0.104])).all():
            return vec
    v = center - state[:2]
    return v / np.linalg.norm(v)


def intervene(env, kind, seed, ground):
    assert not env.eval_success and kind in KINDS
    roller = obj(env).actor
    body = next(c for c in roller.get_components() if isinstance(c, sapien.physx.PhysxRigidDynamicComponent))
    before = measure(env)
    ticks = CONFIG["slip_ticks"] if kind == "slip" else CONFIG["settle_ticks"]
    start = qpos(env)

    def table_contact():
        names = {obj(env).get_name(), env.table.name}
        return any(
            len(c.points) and {x.entity.name for x in c.bodies} == names for c in env.scene.get_contacts()
        )

    frames = [np.r_[before, sides(env), start, int(table_contact())]]
    arm = env.take_action_cnt
    if kind == "move":
        v = horizontal(env, before, seed, CONFIG["move_m"])
        pose = roller.get_pose()
        roller.set_pose(sapien.Pose(pose.p + np.r_[v * CONFIG["move_m"], 0.0], pose.q))
        body.set_linear_velocity(np.zeros(3))
        body.set_angular_velocity(np.zeros(3))
    elif kind == "bump":
        v = horizontal(env, before, seed, 0.049)
        body.set_linear_velocity(np.r_[v * CONFIG["bump_speed"], 0.0])
    else:
        assert before[2] - ground >= CONFIG["slip_lift"] and min(sides(env)) > 0
        v = np.array([0.0, 0.0])
    for i in range(ticks):
        fixed = start.copy()
        if kind == "slip":
            f = min(1.0, (i + 1) / 18)
            fixed[[6, 13]] = f + (1 - f) * start[[6, 13]]
        freeze_step(env, fixed)
        frames.append(np.r_[measure(env), sides(env), qpos(env), int(table_contact())])
    assert arm == env.take_action_cnt and not env.eval_success
    series = np.asarray(frames)
    assert np.isfinite(series).all()
    dr = float(np.linalg.norm(series[-1, :2] - series[0, :2]))
    drop = float(series[0, 2] - series[-1, 2])
    no_touch = series[1:, 10] == 0
    best = run = 0
    for flag in no_touch:
        run = run + 1 if flag else 0
        best = max(best, run)
    table_free = no_touch & (series[1:, -1] > 0) & (series[0, 2] - series[1:, 2] >= CONFIG["slip_fall"])
    effective = dict(
        move=dr >= 0.055,
        bump=dr >= CONFIG["bump_min_displacement"],
        slip=bool(best >= CONFIG["slip_min_free_ticks"] and not series[0, -1] and table_free.any()),
    )[kind]
    report = dict(
        kind=kind,
        at=arm,
        direction=v.tolist(),
        displacement=dr,
        drop=drop,
        table_free_ticks=int(table_free.sum()),
        max_drop=float(series[0, 2] - series[:, 2].min()),
        free=best,
        effective=bool(effective),
        before_dual=bool(min(series[0, 12:14]) > 0),
        initial_lift=float(before[2] - ground),
        post_lift=float(series[-1, 2] - ground),
        during_success=bool(series[1:, 11].any()),
        duration=ticks / 250,
    )
    return report, series
