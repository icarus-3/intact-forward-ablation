"""Post hoc diagnostics. Decompose the task without intervening on a trained policy."""

import numpy as np
from contrasts import LABELS, evaluate
from verify import validity
from locations import GEOMS, SOURCES


def events(records, d, success, demonstrations=None):
    # Earlier successes are not censored on these criteria. Each is necessary for an official hit.
    delta = records["states"][:, 1:, :] - d["target"][:, None, :]
    angle = np.abs((delta[:, :, 4] + np.pi) % (2 * np.pi) - np.pi)
    obj = np.linalg.norm(delta[:, :, 2:4], axis=-1)
    pusher = np.linalg.norm(delta[:, :, :2], axis=-1)
    joint = np.linalg.norm(delta[:, :, :4], axis=-1)
    passed = (joint < 20) & (angle < np.pi / 9)
    np.testing.assert_array_equal(passed.any(1), success)
    parts = dict(
        pusher=(pusher < 20).any(1),
        block=((obj < 20) & (angle < np.pi / 9)).any(1),
        joint_position=(joint < 20).any(1),
    )
    assert all(v[success].all() for v in parts.values())
    action_error = None
    if demonstrations is not None:
        n = int(demonstrations["train_n"])
        np.testing.assert_array_equal(demonstrations["state"][n:], d["initial"])
        command = records["actions"][:, 0, :].astype("float64")
        truth = demonstrations["actions"][n:, 0, :].astype("float64")
        action_error = np.abs(command - truth).mean(1)
        assert np.isfinite(action_error).all()
    return parts, action_error


def decompose(all_parts, cases, tests):
    output = {}
    rows = []
    effects = []
    for name, (data, mae) in all_parts.items():
        source, _ = SOURCES[name]
        c = cases[source]
        subsets = {name: np.ones(len(c["initial"]), bool)}
        if name not in GEOMS:
            subsets[name + "_motion"] = validity(c)
        if name == "novel":
            subsets["novel_no_match_motion"] = validity(c) & ~c["near"]
        for test, mask in subsets.items():
            n = int(mask.sum())
            assert n == tests[test]["n"]
            fields = {k: evaluate(y[mask].astype("float64"), c["cluster"][mask]) for k, y in data.items()}
            fields["success"] = tests[test]
            rows_for_test = {}
            for crit, res in fields.items():
                v = res["effects"]["F"]
                record = dict(condition=test, n=n, metric=crit, unit="percent")
                record.update({g: res["cells"][g]["effect"] for g in LABELS})
                record.update(forward_effect=v["effect"], low=v["low"], high=v["high"])
                rows.append(record)
                rows_for_test[crit] = dict(record, effects=res["effects"])
                for contrast, result in res["effects"].items():
                    effects.append(
                        dict(
                            condition=test,
                            n=n,
                            metric=crit,
                            contrast=contrast,
                            unit="percentage points",
                            **result,
                        )
                    )
            if mae is not None:
                record = dict(condition=test, n=n, metric="first_command_mae", unit="raw action MAE")
                record.update({g: float(mae[mask, j].mean()) for j, g in enumerate(LABELS)})
                rows.append(record)
                rows_for_test["first_command_mae"] = record
            output[test] = rows_for_test
    return output, rows, effects
