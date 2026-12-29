"""Export the simulator's unmodified RGB observations as lossless WebP frames for offline replay."""

import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image


def data_url(array):
    assert array.shape == (224, 224, 3) and array.dtype == np.uint8
    with io.BytesIO() as f:
        Image.fromarray(array).save(f, format="WEBP", lossless=True, method=3)
        b = f.getvalue()
    assert np.array_equal(np.asarray(Image.open(io.BytesIO(b))), array)
    return "data:image/webp;base64," + base64.b64encode(b).decode()


def export(left, right, out):
    cases = []

    def get_run(folder):
        side = json.loads((folder / "evaluation.txt.json").read_text())
        with np.load(folder / "trace.npz") as z:
            t = z["success"]
            goal = z["goal"]
            state = z["states"]
        steps = np.where(t.any(0), t.argmax(0) + 1, 0)
        return side, steps, goal, state

    a, sa, g, states = get_run(left)
    b, sb, g2, states2 = get_run(right)
    assert a["eval_episodes"] == b["eval_episodes"] and a["eval_start_steps"] == b["eval_start_steps"]
    assert np.array_equal(g, g2)
    assert np.allclose(states[:6], states2[:6], rtol=0, atol=1e-5)
    # One deterministic example of each outcome, with a substantial T translation preferred.
    displacement = np.linalg.norm(states[0, :, 2:4] - g[:, 2:4], axis=1)
    for name, mask in [
        ("gain", (sa == 0) & (sb > 0)),
        ("both", (sa > 0) & (sb > 0)),
        ("loss", (sa > 0) & (sb == 0)),
        ("miss", (sa == 0) & (sb == 0)),
    ]:
        which = np.flatnonzero(mask)
        if not len(which):
            continue
        i = int(which[np.argmax(displacement[which])])
        cases.append(
            dict(
                name=name,
                seed=a["seed"],
                slot=i,
                episode=a["eval_episodes"][i],
                start=a["eval_start_steps"][i],
                t25=int(sa[i]),
                t5=int(sb[i]),
                distance=round(float(displacement[i]), 1),
            )
        )
    for tag, folder, term in [("a", left, "t25"), ("b", right, "t5")]:
        with np.load(folder / "frames.npz") as frames:
            imgs = frames["rgb"]
            goals = frames["goal"]
            for item in cases:
                j = item["slot"]
                goal = data_url(goals[j])
                if "goal" in item:
                    assert goal == item["goal"]
                item["goal"] = goal
                end = item[term] or (len(imgs) - 1)
                item[tag] = [data_url(frame) for frame in imgs[: end + 1, j]]
            del imgs
    for it in cases:
        assert it["a"][:6] == it["b"][:6]
        print({k: it[k] for k in ("name", "slot", "episode", "start", "t25", "t5", "distance")})
    out.write_text(json.dumps(cases, separators=(",", ":")))
    print(out, out.stat().st_size)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    base = Path("results/INTACT_PUSHT_S3072")
    ap.add_argument("--left", type=Path, default=base / "traced_seed0")
    ap.add_argument("--right", type=Path, default=base / "fast_seed0")
    ap.add_argument("--out", type=Path, default=Path("results/replays.json"))
    a = ap.parse_args()
    export(a.left, a.right, a.out)
