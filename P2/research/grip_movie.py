"""Native head-camera records for two contrasting gripper-timing examples on the new split."""

from pathlib import Path
from common import read, sha, TASK, write
from grip_schedule import check, SCHEDULE
import numpy as np

ARMS = ["B", "B_timed", "D", "D_timed"]
FOLDER = SCHEDULE / "cameras"


def selection():
    check()
    scenes = read(SCHEDULE / "resets.json")["accepted"]
    keys = {"D_only": None, "B_held_D_native_only": None}
    for r in scenes:
        s = r["seed"]
        b, d = [read(SCHEDULE / g / f"{s}.json") for g in ("B_timed", "D_timed")]
        if d["hold"]["held"] and not b["hold"]["held"] and keys["D_only"] is None:
            keys["D_only"] = s
        if (
            b["hold"]["held"]
            and d["success"]
            and not d["hold"]["held"]
            and keys["B_held_D_native_only"] is None
        ):
            keys["B_held_D_native_only"] = s
    assert all(keys.values())
    return keys


def record(c, s):
    from rt_adapter import make, rgb, qpos
    from rt_expert import measure, write_npz
    from verify_grasp import freeze_step, sides
    from rt_data import resize

    file = SCHEDULE / c / f"{s}.npz"
    meta = read(file.with_suffix(".json"))
    assert sha(file) == meta["trace"]
    dest = FOLDER / f"{s}_{c}.npz"
    if dest.with_suffix(".json").is_file():
        m = read(dest.with_suffix(".json"))
        assert m["evidence"] == sha(dest) and m["trace"] == sha(file) and m["script"] == sha(Path(__file__))
        return
    env = make(TASK, s, False)
    try:
        frames = []
        series = []
        with np.load(file) as z:
            a = z["actions"]
            states, cmd = z["states"], z["commands"]
            contact = z["touch"]
            obs = z["views"]

            def save(t, h, pic):
                frames.append(pic)
                series.append(np.r_[t, h, measure(env), sides(env), qpos(env)])

            for t in range(len(a) + 1):
                if t:
                    env.take_action(a[t - 1])
                np.testing.assert_array_equal(measure(env), states[t])
                np.testing.assert_array_equal(qpos(env), cmd[t])
                np.testing.assert_array_equal(sides(env), contact[t])
                if t <= 120 or t == len(a) or t % 10 == 0:
                    pic = rgb(env)
                    if t == 0:
                        np.testing.assert_array_equal(pic, z["first"])
                    if t < len(a) and t % 5 == 0:
                        np.testing.assert_array_equal(resize(pic), obs[t // 5])
                    save(t, 0, pic)
            if env.eval_success:
                assert meta["success"]
                tail = z["tail"]
                fixed = qpos(env)
                for i in range(1, 126):
                    freeze_step(env, fixed)
                    np.testing.assert_array_equal(np.r_[measure(env), sides(env)], tail[i])
                    if i % 5 == 0:
                        save(len(a), i, rgb(env))
        write_npz(dest, images=frames, values=series)
        write(
            dest.with_suffix(".json"),
            dict(
                seed=s,
                condition=c,
                trace=sha(file),
                evidence=sha(dest),
                frames=len(frames),
                script=sha(Path(__file__)),
                held=meta["hold"]["held"],
                native=meta["success"],
                count=meta["steps"],
            ),
        )
        print("CAMERA", s, c, len(frames), flush=True)
    finally:
        env.close_env(clear_cache=False)


if __name__ == "__main__":
    from lock import immutable
    import argparse, gc

    p = argparse.ArgumentParser()
    p.add_argument("case", type=int, choices=(0, 1))
    args = p.parse_args()
    ids = selection()
    immutable(FOLDER / "selection.json", ids)
    sid = list(ids.values())[args.case]
    for group in ARMS:
        record(group, sid)
        gc.collect()
