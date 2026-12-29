"""Collect only real expert actions after each takeover and keep clean goal retrieval unchanged."""

import shutil
import numpy as np
from common import OUT, S1, ROOT, data, data_path, sha, read, write, harray
from pack_clean import command_windows, save_npz
from policy import limits
from rt_data import get_example
from gate import validate


def build():
    decision = validate()
    tag = decision["tag"]
    plan = read(OUT / "recovery/plan.json")
    assert plan["parent"] == decision
    assert all(sha(ROOT / "p2" / k) == v for k, v in plan["code"].items())
    scenes = read(OUT / "recovery/scenes_train.json")["accepted"]
    test = read(OUT / "recovery/scenes_test.json")["accepted"]
    assert not {s["seed"] for s in test} & {s["seed"] for s in scenes}
    base, z = data("s1")
    dest = data_path("corrected")
    dest.mkdir(parents=True, exist_ok=True)
    _, term = limits(z)
    bank = dict(np.load(S1 / "goals.npz"))
    cols = {k: [z[k]] for k in ["rgb", "commands", "index", "goal", "group"]}
    n = len(z["rgb"])
    seen = []
    successes = {}
    trials = {}
    for kind in plan["kinds"]:
        n_ok = 0
        for j, s in enumerate(scenes):
            if n_ok >= 12:
                break
            f = OUT / "recovery/train" / tag / kind / f"{j:03d}.json"
            a = read(f)
            assert (
                a["seed"] == s["seed"] and a["first"] == s["image"] and a["tag"] == tag and a["kind"] == kind
            )
            assert a["split"] == "train" and a["for_training"] and not a["script"]
            assert a["actor"] == read(OUT / "fit" / tag / "3072/fit.json")["weights"] and a["trace"] == sha(
                f.with_suffix(".npz")
            )
            if not a["correction"]:
                continue
            assert (
                a["effective"]
                and not a["native"]
                and a["takeover_data"]["teacher_ok"]
                and a["takeover_data"]["teacher_dual"]
            )
            assert a["event"]["at"] <= a["commands"] < a["event"]["at"] + 5 and a["commands"] % 5 == 0
            with np.load(f.with_suffix(".npz")) as d:
                b, _, _ = get_example(bank, d["first"])
                assert a["goal_idx"] == b and harray(bank["goals"][b]) == a["goal"]
                np.testing.assert_array_equal(bank["goals"][b], z["rgb"][term[b]])
                np.testing.assert_array_equal(d["expert_history"], d["actions"][-5:])
                np.testing.assert_array_equal(d["expert_x"][0], d["states"][-1])
                u = d["expert_u"]
                h = d["expert_history"]
                assert d["expert_x"][-1, 11] and not np.any(d["expert_x"][:-1, 11])
                t = len(u)
                assert t > 35 and d["expert_frames"].shape == (t + 1, 112, 112, 3)
                assert np.isfinite(u).all() and u.dtype == np.float32
                table = command_windows(u, h)
                np.testing.assert_array_equal(table[:-1, 5], u)
                row = np.arange(n, n + t - 34)
                cols["rgb"].append(d["expert_frames"])
                cols["commands"].append(table)
                cols["index"].append(row)
                cols["goal"].append(np.full_like(row, term[b]))
                cols["group"].append(np.full_like(row, 40 + len(seen)))
                seen.append(
                    dict(
                        kind=kind,
                        scene=s["seed"],
                        handoff=a["commands"],
                        source=a["trace"],
                        expert_steps=t,
                        expert_target_hash=harray(u),
                        added_from=n,
                        goal_idx=b,
                        strict=a["takeover_data"].get("teacher_held", False),
                        outside=int(np.sum((u < z["low"] - 1e-5) | (u > z["high"] + 1e-5))),
                    )
                )
                n += t + 1
                n_ok += 1
        successes[kind] = n_ok
        trials[kind] = len(list((OUT / "recovery/train" / tag / kind).glob("[0-9][0-9][0-9].json")))
        if not n_ok:
            raise ValueError("No corrections for " + kind)
    for k, v in cols.items():
        z[k] = np.concatenate(v)
    limits(z)
    assert len(z["rgb"]) == n and len(z["group"]) == len(z["index"])
    shutil.copy2(S1 / "goals.npz", dest / "goals.npz")
    save_npz(dest / "train.npz", **z)
    stats = {
        **base,
        "train_ids": base["train_ids"] + [f"{a['scene']}-{a['kind']}" for a in seen],
        "data_sha256": sha(dest / "train.npz"),
        "available": 40 + len(seen),
        "success": 40 + len(seen),
        "rows": n,
        "windows": len(z["index"]),
        "trials": trials,
        "added": successes,
        "corrections": seen,
        "teacher_commands": sum(a["expert_steps"] for a in seen),
        "clean_only_stats": True,
        "commands_outside": sum(a["outside"] for a in seen),
        "parent_sha256": base["data_sha256"],
        "plan": sha(OUT / "recovery/plan.json"),
    }
    write(dest / "data.json", stats)
    print("CORRECTIONS", successes, trials, stats["teacher_commands"], stats["commands_outside"], flush=True)


if __name__ == "__main__":
    build()
