"""Predeclare the pilot rules. Selection reads ONLY eight development scenes, before test."""

from common import OUT, TASK, P1, S1, aliases, read, sha, write, SEEDS
import argparse

RULES = dict(
    task=TASK,
    dev_seed=4002,
    test_seeds=SEEDS,
    local_seed=3072,
    dev_selection="max lexicographic (native count, sustained, grasp, closed contact, sum max grasp lift); tie -> earlier entry",
    lists={
        "ACT-ImageNet": ["act_img_abs", "act_img_rel"],
        "ACT": ["act_scratch_abs", "act_scratch_rel"],
        "DP": ["dp_abs", "dp_rel"],
        "ACT-ImageNet-long": ["act_img_abs64", "act_img_rel64"],
        "DP-long": ["dp_rel64"],
    },
    fixed_steps={"short": 1600, "long": 6400},
    batch=16,
    history=5,
    execute=5,
    native_limit=400,
    long_policy="Secondary diagnostics with larger budget, included separately, even if development performance falls.",
    normal_gate="A separately named ACT / DP cell must meet native >=25/50 AND beat the fixed mean controller AND be audited. Pilot working criterion, not a significance test.",
    pilot="A single training seed in the local trial. Existing P1 references retained for all 3 seeds. Repeats in cloud are optional.",
    scale="If normal gate passes, contrast fresh IK-40 vs nested IK-1000, source matched. Extra sizes only if material (>5 pp mean or >=10 pp one B/D cell) gain on pilot; no auto-launch of full curve.",
    recovery="If normal gate passes, collect separate expert corrections. Test on unseen seeds without teacher. Separate trigger, realised perturbation and recovery; untriggered trials stay in the denominator.",
)


def immutable(f, x):
    if f.exists():
        assert read(f) == x, f
    else:
        write(f, x)


def summarize(tag):
    d = aliases(tag) / "4002"
    s = read(d / "fit.json")
    assert s["exp"] == "s1" and s["seed"] == 4002 and s["batch"] == 16
    assert s["data_sha256"] == read(S1 / "data.json")["data_sha256"]
    assert sha(d / "weights.pt") == s["weights"]
    rows = []
    for i in range(8):
        f = d / "runs/dev" / f"{i:03d}.json"
        q = read(f)
        assert q["split"] == "dev" and q["index"] == i and q["trace"] == sha(f.with_suffix(".npz"))
        assert q["actor_sha256"] == s["weights"] and q["predictor_calls"] == q["supplied_prefix"] == 0
        rows.append(q)
    vals = [
        sum(x[k] for x in rows) for k in ("success", "sustained", "grasp", "contact_closed", "max_grasp_lift")
    ]
    return dict(
        tag=tag,
        dev_fit=sha(d / "fit.json"),
        score=vals,
        args=s["args"],
        resets=[x["initial_view_sha256"] for x in rows],
        traces=[x["trace"] for x in rows],
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["rules", "short", "long"])
    a = p.parse_args()
    cfg = OUT / "design.json"
    immutable(cfg, RULES)
    if a.mode == "rules":
        print("LOCK", sha(cfg))
        return
    for label, tags in RULES["lists"].items():
        if (a.mode == "long") != label.endswith("long"):
            continue
        dev = [summarize(k) for k in tags]
        assert all(v["resets"] == dev[0]["resets"] for v in dev)
        best = max(dev, key=lambda d: d["score"])
        tag = best["tag"]
        assert RULES["fixed_steps"][a.mode] == best["args"]["steps"]
        lock = dict(
            tag=tag,
            label=label,
            seeds=SEEDS,
            steps=best["args"]["steps"],
            data_sha256=sha(S1 / "train.npz"),
            dev=dev,
            recipe=best["args"],
            rules=sha(cfg),
            scenes=sha(P1 / TASK / "scenes/test.json"),
            goal_sha256=sha(S1 / "goals.npz"),
        )
        immutable(aliases(tag) / "protocol.json", lock)
        print(label, tag, best["score"])


if __name__ == "__main__":
    main()
