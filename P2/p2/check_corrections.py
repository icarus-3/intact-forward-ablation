"""Read-only check on a packaged recovery dataset. Preserve every file in MANIFEST.sha256."""

from common import OUT, ROOT, aliases, data, read, sha, harray
from gate import validate
import numpy as np


def check():
    gate = validate()
    ref = OUT / "recovery"
    rule = read(ref / "plan.json")
    assert rule["parent"] == gate
    assert all(sha(ROOT / "p2" / fn) == digest for fn, digest in rule["code"].items())
    parent = read(aliases(gate["tag"]) / str(gate["seed"]) / "fit.json")
    stats, z = data("corrected")
    assert stats["plan"] == sha(ref / "plan.json") and stats["parent_sha256"] == parent["data_sha256"]
    assert stats["goal_sha256"] == parent["goal_sha256"]
    scenes = read(ref / "scenes_train.json")["accepted"]
    src = {}
    for k in rule["kinds"]:
        folder = ref / "train" / gate["tag"] / k
        files = sorted(folder.glob("[0-9][0-9][0-9].json"))
        assert len(files) == stats["trials"][k]
        for f in files:
            x = read(f)
            s = scenes[int(f.stem)]
            assert x["seed"] == s["seed"] and x["first"] == s["image"] and x["actor"] == parent["weights"]
            assert x["kind"] == k and x["for_training"] and x["split"] == "train" and not x["script"]
            assert sha(f.with_suffix(".npz")) == x["trace"]
            if x["correction"]:
                assert x["effective"] and x["takeover_data"]["teacher_ok"]
                assert x["trace"] not in src
                src[x["trace"]] = f.with_suffix(".npz")
    seen = set()
    for i, r in enumerate(stats["corrections"]):
        assert r["source"] not in seen
        with np.load(src[r["source"]]) as p:
            tgt = p["expert_u"]
            assert harray(tgt) == r["expert_target_hash"] and len(tgt) == r["expert_steps"]
            ix = r["added_from"]
            np.testing.assert_array_equal(p["expert_frames"], z["rgb"][ix : ix + len(tgt) + 1])
            np.testing.assert_array_equal(z["commands"][ix : ix + len(tgt), 5], tgt)
            np.testing.assert_array_equal(z["commands"][ix, :5], p["expert_history"])
            np.testing.assert_array_equal(p["expert_history"], p["actions"][-5:])
            assert np.array_equal(z["index"][z["group"] == 40 + i], np.arange(ix, ix + len(tgt) - 34))
        seen.add(r["source"])
    assert seen == set(src)
    print("CHECKED RECOVERY", len(seen), stats["teacher_commands"], stats["data_sha256"], flush=True)


if __name__ == "__main__":
    check()
