"""Offline teacher for grab_roller. URDF joint transforms, TCP grasp frames, damped inverse kinematics.
No teacher state, poses or reference commands are exposed to deployed policies.
"""

import json
from pathlib import Path
from functools import lru_cache
import xml.etree.ElementTree as ET
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "robot/RoboTwin/assets"
DEMO = ROOT / "robot/expert/grab_roller"


def rot(v, angle):
    x, y, z = v
    w = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * w + (1 - np.cos(angle)) * (w @ w)


def matrix(q):
    w, x, y, z = np.array(q, float) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def angles(r, p, y):
    X, Y, Z = np.eye(3)
    return rot(Z, y) @ rot(Y, p) @ rot(X, r)


@lru_cache(None)
def chain(side):
    xml = ET.parse(ASSETS / "embodiments/aloha-agilex/urdf/arx5_description_isaac.urdf")
    names = ["f" + side + "_base_joint"] + ["f" + side + "_joint" + str(i) for i in range(1, 7)]
    elements = []
    for name in names:
        joint = xml.find(f"joint[@name='{name}']")
        a = joint.find("origin")
        origin = np.fromstring(a.get("xyz"), sep=" ")
        orientation = angles(*np.fromstring(a.get("rpy"), sep=" "))
        axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
        elements.append((origin, orientation, axis))
    return elements


def fk(q, side, jac=False):
    frame = angles(0, 0, np.pi / 2)
    pos = np.array([0.0, -0.65, 0.0])
    axes = []
    org = []
    for i, (o, m, v) in enumerate(chain(side)):
        pos = pos + frame @ o
        frame = frame @ m
        if i:
            if jac:
                axes.append(frame @ v)
                org.append(pos)
            frame = frame @ rot(v, q[i - 1])
    pos = pos + frame[:, 0] * 0.12
    frame = frame @ np.diag([1, -1, -1])
    if not jac:
        return pos, frame
    return pos, frame, np.hstack([np.cross(axes, pos - np.asarray(org)), axes]).T


@lru_cache(None)
def contacts(model):
    doc = json.loads((ASSETS / f"objects/102_roller/model_data{model}.json").read_text())
    return np.asarray(doc["contact_points_pose"])[:2, :3, 3] * np.array(doc["scale"])


def teach_points(state, model):
    ori = matrix(state[3:7])
    return state[:3] + contacts(int(model)) @ ori.T


def calibrate(i):
    with np.load(DEMO / f"{i:03}.npz") as f:
        m = json.loads(f["meta"].item())
        x = f["states"][0, :7]
        u = f["actions"]
        close = int(np.flatnonzero(u[:, 6] < 0.99)[0])
        return x, m["model"], u, close


class Unable(Exception):
    pass


def solve(side, xyz, goal, q):
    q = np.array(q, dtype=float)
    for step in range(46):
        pos, ori, J = fk(q, side, True)
        rotation = goal @ ori.T
        d = (rotation - rotation.T) * 0.5
        err = np.r_[xyz - pos, d[2, 1], d[0, 2], d[1, 0]]
        if np.linalg.norm(err) < 1e-5 and np.trace(rotation) > 2.999:
            return q
        J[3:] *= 0.17
        err[3:] *= 0.17
        gain = 0.00002 if step > 3 else 0.00018
        update = np.linalg.solve(J.T @ J + np.eye(6) * gain, J.T @ err)
        q += update / max(1, np.max(np.abs(update)) / 0.4)
    if np.linalg.norm(pos - xyz) < 0.003 and np.trace(rotation) > 2.999:
        return q
    raise Unable(f"{side} reach {np.linalg.norm(pos - xyz):.3f} m")


def waypoints(state, model, *, diagnostic=None):
    pts = teach_points(state, model)
    if pts[0, 0] > pts[1, 0]:
        pts = pts[::-1]
    direction = pts[1] - pts[0]
    direction[2] = 0
    if np.linalg.norm(direction) < 0.14:
        raise Unable("roller axis not on tabletop")
    direction /= np.linalg.norm(direction)
    axis = np.array([0.0, 0.0, -1.0])
    yaw = np.arctan2(direction[1], direction[0])
    jaw = np.cross(direction, axis)
    frames = []
    for j, hand in enumerate("lr"):
        u = jaw * (1 - 2 * j)
        r = np.stack([axis, u, np.cross(axis, u)], axis=1)
        q = (
            np.array([-0.68, 2.08, 1.31, -0.83, 0, -2.21 - yaw])
            if j == 0
            else np.array([0.67, 2.08, 1.31, -0.83, 0, 2.25 - yaw])
        )
        z = pts[j].copy()
        p = z + np.array([0, 0, 0.08])
        # Tilt the wrist toward the point only if a vertical approach would exceed reach.
        origin = angles(0, 0, np.pi / 2) @ chain(hand)[0][0] + np.array([0.0, -0.65, 0.0])
        lateral = z - origin
        lateral[2] = 0
        tilt_axis = np.cross(axis, lateral / np.linalg.norm(lateral))
        for tilt in (0.0, 0.06, 0.12, 0.18, 0.24, 0.30):
            aim = rot(tilt_axis, tilt) @ r if tilt else r
            try:
                above = solve(hand, p, aim, q)
                grasp = solve(hand, z, aim, above)
                raised = solve(hand, z + np.array([0.0, 0.0, 0.104]), aim, above)
                if max(abs(np.r_[above, grasp, raised])) > 4.2:
                    raise Unable("wrist wrap")
            except Unable:
                if tilt == 0.30:
                    raise
                continue
            break
        if diagnostic is not None:
            diagnostic[hand] = tilt
        frames.append((above, grasp, raised))
    return np.stack(frames, axis=1)  # (phase, arm, joint)


def action(arms, grip):
    return np.r_[arms[0], grip, arms[1], grip].astype(np.float32)


def interpolate(a, b, n):
    x = np.arange(1, n + 1) / n
    s = x * x * x * (10 + x * (-15 + 6 * x))
    return (1 - s[:, None]) * a + s[:, None] * b


def commands(state, model):
    tilts = {}
    above, close, raised = waypoints(state, model, diagnostic=tilts)
    home = action(np.zeros((2, 6)), 1)
    pre = action(above, 1)
    grasp = action(close, 1)
    shut = action(close, 0)
    high = action(raised, 0)
    # Smooth approach, straight down, synchronized jaw closure, then a vertical raise.
    n = int(np.clip(round(np.max(np.abs(pre - home)) * 9 + 14), 34, 49))
    approach = [home, home, *interpolate(home, pre, n), pre, pre]
    down = [*interpolate(pre, grasp, 14), grasp, grasp]
    squeeze = [action(close, g) for g in np.linspace(1, 0, 15)[1:]] + [shut] * 5
    lift = [*interpolate(shut, high, 18), high, high]
    q = np.asarray(approach + down + squeeze + lift, np.float32)
    assert np.isfinite(q).all() and len(q) < 120
    if np.max(np.abs(np.diff(q, axis=0))) >= 0.25:
        raise Unable("adjacent command jump")
    return q, dict(
        tilts=tilts,
        pre=len(approach),
        close=len(approach) + len(down),
        lift=len(approach) + len(down) + len(squeeze),
    )
