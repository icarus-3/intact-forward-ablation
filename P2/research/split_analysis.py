"""Validate each expert-assisted branch separately. No counts enter the main benchmark."""

from pathlib import Path
import numpy as np
from common import read, sha
from evidence import table
from probe_plan import OUTP
from finger_split import template, document, dims, CHOICES, HORIZON, FINGERS


def calculate(where):
    src = OUTP / "assistance"
    spec = document()
    assert spec == read(src / "plan.json")
    plan = sha(src / "plan.json")
    proofs = {}
    for branch in range(2):
        for pair in range(4):
            report = read(src / f"audit_{branch}_{pair}.json")
            assert (
                report["code"] == sha(Path(__file__).with_name("finger_audit.py")) and report["plan"] == plan
            )
            for r in report["items"]:
                name = (r["condition"], r["seed"])
                assert r["condition"] in CHOICES[2 * pair : 2 * pair + 2]
                assert r["seed"] in spec["seeds"][branch::2] and name not in proofs and r["physics"]
                proofs[name] = r
    assert len(proofs) == 8 * 7
    rows = []
    summaries = []
    for cond in CHOICES:
        actor = cond != "teacher"
        tag = f"ik_s5_{cond[0]}" if actor else None
        for seed in spec["seeds"]:
            path = src / cond / f"{seed}.npz"
            rec = read(path.with_suffix(".json"))
            proof = proofs[(cond, seed)]
            assert proof["checked"] == sha(path.with_suffix(".json"))
            assert rec["trace"] == proof["trace"] == sha(path) and rec["plan"] == plan
            assert rec["actor"] == (spec["agents"][cond[0]] if actor else None)
            assert rec["condition"] == cond and rec["seed"] == seed and rec["predictor_calls"] == 0
            original = OUTP / "ik" / f"{seed}.npz"
            assert sha(original) == rec["source"]
            with np.load(original) as z:
                teacher = template(z["actions"])
                reference = z["states"]
                first = z["rgb"][0]
            with np.load(path) as z:
                inputs, states, actions, hist, policy, cmd, touch, tail = (
                    z[k]
                    for k in ["views", "states", "actions", "prev", "policy", "commands", "touch", "tail"]
                )
            assert all(
                np.isfinite(x).all() for x in (inputs, states, actions, hist, policy, cmd, touch, tail)
            )
            t = len(actions)
            assert t == rec["steps"] == proof["commands"] and t <= HORIZON
            assert policy.shape == hist.shape == ((t + 4) // 5, 5, 14)
            assert proof["predictions"] == (len(policy) if actor else 0)
            assert inputs.shape == (len(policy), 112, 112, 3) and states.shape == (t + 1, 12)
            np.testing.assert_array_equal(inputs[0], first)
            np.testing.assert_array_equal(hist[0], np.tile(cmd[0], (5, 1)))
            np.testing.assert_array_equal(hist[1:].reshape(-1, 14), actions[: 5 * (len(policy) - 1)])
            np.testing.assert_array_equal(states[0], reference[0])
            out = policy.reshape(-1, 14)[:t].copy()
            out[:, dims(cond)] = teacher[:t, dims(cond)]
            np.testing.assert_array_equal(out, actions)
            if actor:
                # Same initial decision as the separate offline assay. This branch has no privileged target.
                with np.load(OUTP / "command" / (tag + ".npz")) as a:
                    np.testing.assert_array_equal(policy[0], a[f"{seed}_expert"][0])
                r = next(r for r in read(OUTP / "command" / (tag + ".json"))["rows"] if r["seed"] == seed)
                assert rec["goal"] == r["goal"]
            else:
                np.testing.assert_array_equal(states, reference)
            grip = np.all(cmd[:, FINGERS] < 0.2, axis=1)
            assert bool(grip.any()) == rec["grip"]
            native = grip & (states[:, 2] > 0.8)
            np.testing.assert_array_equal(states[:, 11].astype(bool), native)
            assert not native[:-1].any() and bool(native[-1]) == rec["success"]
            assert (t == HORIZON or native[-1]) and touch.shape == (t + 1, 2)
            if native[-1]:
                assert tail.shape == (126, 14)
                np.testing.assert_array_equal(tail[0, :12], states[-1])
                np.testing.assert_array_equal(tail[0, 12:], touch[-1])
                good = ((tail[:, 2] - states[0, 2]) >= 0.04) & np.all(tail[:, 12:] >= 1, axis=1)
                assert good[1:].sum() == rec["checked"]["supported_ticks"]
                held = bool(good[0] and good[-1] and good[1:].sum() >= 113)
            else:
                held = False
                assert not len(tail)
            assert held == rec["checked"]["held"]
            rows.append(
                dict(
                    condition=cond,
                    seed=seed,
                    steps=t,
                    grip=bool(grip.any()),
                    contact=bool(np.any(touch > 0)),
                    both=bool(np.any(np.all(touch > 0, axis=1))),
                    native=bool(native[-1]),
                    held=held,
                    policy_outputs=proof["predictions"],
                    expert_dimensions=len(dims(cond)),
                    source_sha256=rec["source"],
                    result_sha256=rec["trace"],
                )
            )
        vals = [item for item in rows if item["condition"] == cond]
        summaries.append(
            dict(
                condition=cond,
                n=len(vals),
                **{
                    k: sum(x[k] for x in vals)
                    for k in ("grip", "contact", "both", "native", "held", "policy_outputs")
                },
            )
        )
    assert len(rows) == 56 and summaries[0]["held"] == 8
    table(where / "assisted_trials.csv", rows)
    table(where / "assisted_summary.csv", summaries)
    return summaries
