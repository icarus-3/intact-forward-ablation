"""Independent CPU replay of saved primitive commands, using no policy and no GPU."""

import argparse
import os
import time
import numpy as np
from design import GROUPS, RESULTS, digest, read, write
from locations import SOURCES, PROTOCOL


def check(folder, name, base=RESULTS):
    info = read(folder / "simulation" / (name + ".json"))
    p = folder / "traces" / (name + ".npz")
    source = base / "protocol" / (SOURCES[name][0] + ".npz")
    assert info["condition"] == name and info["group"] == folder.name
    assert info["trace_sha256"] == digest(p) and info["inputs_sha256"] == digest(source)
    assert 0 <= info["max_state_difference"] <= 1e-7
    assert info["hits"] == read(p.with_suffix(".json"))["success"]
    with np.load(p) as z:
        f = z["first"]
        assert info["trials"] == len(f)
        assert info["commands"] == int(np.where(f == 0, 50, f).sum())
    return info


def replay(group, name, repeat=False):
    from physics import reset

    folder = RESULTS / group
    file = folder / "simulation" / (name + ".json")
    if file.exists() and not repeat:
        check(folder, name)
        return
    path = folder / "traces" / (name + ".npz")
    src = SOURCES[name][0]
    protocol = PROTOCOL / (src + ".npz")
    stamp = read(path.with_suffix(".json"))
    assert digest(path) == stamp["trace_sha256"] and digest(protocol) == stamp["signatures"]["input_sha256"]
    with np.load(path) as d:
        actions, states, hit = d["actions"], d["states"], d["first"]
    with np.load(protocol) as d:
        start, target, seeds = d["initial"], d["target"], d["reset_seed"]
    np.testing.assert_array_equal(start, states[:, 0])
    tic = time.perf_counter()
    reproduced = np.full_like(states, np.nan)
    reproduced[:, 0] = start
    first = np.zeros_like(hit)
    n = 0
    for i, (s, g, seed) in enumerate(zip(start, target, seeds)):
        env = reset(src, s, g, seed)
        try:
            for j, action in enumerate(actions[i], 1):
                assert np.isfinite(action).all()
                obs, _, done, truncated, _ = env.step(action.copy())
                n += 1
                assert not truncated
                reproduced[i, j] = obs["state"]
                if done:
                    first[i] = j
                    break
        finally:
            env.close()
    np.testing.assert_array_equal(first, hit)
    np.testing.assert_allclose(reproduced, states, rtol=0, atol=1e-7, equal_nan=True)
    diff = float(np.nanmax(np.abs(reproduced - states)))
    took = time.perf_counter() - tic
    if file.exists():
        saved = check(folder, name)
        assert saved["commands"] == n and saved["hits"] == int((first > 0).sum())
        print("Repeat replay", group, name, n, "commands, max error", diff, flush=True)
        return
    write(
        file,
        dict(
            condition=name,
            group=group,
            trials=len(first),
            commands=n,
            hits=int((first > 0).sum()),
            trace_sha256=digest(path),
            inputs_sha256=digest(protocol),
            max_state_difference=diff,
            seconds=took,
        ),
    )
    check(folder, name)
    print(
        "Replayed",
        group,
        name,
        len(first),
        "episodes",
        n,
        "commands, max error",
        diff,
        "seconds",
        round(took, 1),
        flush=True,
    )


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("Checks must be enabled.")
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    parser = argparse.ArgumentParser()
    parser.add_argument("group", choices=GROUPS)
    parser.add_argument("tests", nargs="*")
    parser.add_argument(
        "--repeat",
        action="store_true",
        help="Repeat even if audit results exist, keeping evidence read-only.",
    )
    args = parser.parse_args()
    assert all(name in SOURCES for name in args.tests)
    for k in args.tests or SOURCES:
        replay(args.group, k, args.repeat)
