"""Compare the selected captures to the stored control logs. Encode on the authoring machine only."""

from pathlib import Path

if __name__ == "__main__":
    import readout as local
from common import read, sha
from grip_movie import selection, SCHEDULE, ARMS, FOLDER
from evidence import table
import numpy as np


def verify(where, encode=False):
    chosen = selection()
    assert chosen == read(FOLDER / "selection.json")
    rows = []
    for s in chosen.values():
        for tag in ARMS:
            name = f"{s}_{tag}"
            file = FOLDER / f"{name}.npz"
            info = read(file.with_suffix(".json"))
            assert info["seed"] == s and info["condition"] == tag
            assert info["script"] == sha(Path(__file__).with_name("grip_movie.py"))
            trace = SCHEDULE / tag / f"{s}.npz"
            q = read(trace.with_suffix(".json"))
            assert info["trace"] == sha(trace) == q["trace"] and info["evidence"] == sha(file)
            assert (
                info["count"] == q["steps"]
                and info["native"] == q["success"]
                and info["held"] == q["hold"]["held"]
            )
            with np.load(file) as z:
                x, v = z["images"], z["values"]
            assert x.shape == (info["frames"], 240, 320, 3) and v.shape == (len(x), 30)
            count = info["count"]
            ticks = [j for j in range(count + 1) if j <= 120 or j % 10 == 0 or j == count]
            with np.load(trace) as z:
                np.testing.assert_array_equal(x[0], z["first"])
                np.testing.assert_array_equal(v[: len(ticks), 0], ticks)
                assert not v[: len(ticks), 1].any()
                np.testing.assert_array_equal(v[: len(ticks), 2:14], z["states"][ticks])
                np.testing.assert_array_equal(v[: len(ticks), 14:16], z["touch"][ticks])
                np.testing.assert_array_equal(v[: len(ticks), 16:], z["commands"][ticks])
                if q["success"]:
                    assert (v[-25:, 0] == count).all()
                    np.testing.assert_array_equal(v[-25:, 1], np.arange(5, 126, 5))
                    np.testing.assert_array_equal(v[-25:, 2:16], z["tail"][5::5])
                assert len(x) == len(ticks) + int(q["success"]) * 25
            frames = []
            for j, raw in enumerate(v):
                out = [
                    int(raw[0]),
                    int(raw[1]),
                    round(float((raw[4] - v[0, 4]) * 1000), 3),
                    int(raw[14]),
                    int(raw[15]),
                    round(float(raw[22]), 4),
                    round(float(raw[29]), 4),
                ]
                frames.append(out)
                rows.append(
                    dict(
                        seed=s,
                        controller=tag,
                        frame=j,
                        commands=out[0],
                        hold_tick=out[1],
                        lift_mm=out[2],
                        left_contacts=out[3],
                        right_contacts=out[4],
                        target_left=out[5],
                        target_right=out[6],
                    )
                )
            if encode:
                from base64 import b64encode
                import subprocess, json

                blob = subprocess.run(
                    [
                        "ffmpeg",
                        "-nostdin",
                        "-v",
                        "error",
                        "-f",
                        "rawvideo",
                        "-pix_fmt",
                        "rgb24",
                        "-s",
                        "320x240",
                        "-r",
                        "20",
                        "-i",
                        "pipe:0",
                        "-an",
                        "-threads",
                        "3",
                        "-c:v",
                        "mjpeg",
                        "-q:v",
                        "2",
                        "-pix_fmt",
                        "yuvj444p",
                        "-f",
                        "image2pipe",
                        "pipe:1",
                    ],
                    input=x.tobytes(),
                    stdout=subprocess.PIPE,
                    check=True,
                ).stdout
                pics = blob.split(bytes.fromhex("ffd9"))
                assert (
                    len(pics) == len(frames) + 1
                    and not pics[-1]
                    and all(q.startswith(bytes.fromhex("ffd8")) for q in pics[:-1])
                )
                images = [b64encode(part + bytes.fromhex("ffd9")).decode() for part in pics[:-1]]
                (Path(__file__).parent / "media" / ("grip_" + name + ".json")).write_text(
                    json.dumps(dict(spec=info, values=frames, images=images), separators=(",", ":"))
                )
    table(where / "gripper_movie_frames.csv", rows)
    return dict(selected=chosen, frames=len(rows))


if __name__ == "__main__":
    print(verify(local.DST / "tables", True))
