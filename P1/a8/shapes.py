"""Build control-independent, physically reachable, aligned new-object tests."""

import argparse
import gc
import time
import numpy as np
from physics import InvalidStart, reset, score
from locations import GEOMS, PROTOCOL
from cases import put, save_npz, load_case
from design import write, digest

COUNT = 600
GENERATOR = 20260425


def propose(rng):
    center = rng.uniform(168, 344, 2)
    theta = rng.uniform(0, 2 * np.pi)
    c, s = np.cos(theta), np.sin(theta)
    # Aim near the interior shared by all three shapes, with a random approach and small arc.
    entry = center + np.array([[c, -s], [s, c]]) @ rng.uniform([3, 5], [22, 26])
    phi = rng.uniform(0, 2 * np.pi)
    direction = np.array([np.cos(phi), np.sin(phi)])
    side = np.array([-direction[1], direction[0]])
    radius = rng.uniform(126, 150)
    agent = entry - radius * direction
    start = np.r_[agent, center, theta, 0.0, 0.0].astype(np.float64)
    path = radius + rng.uniform(-26, 18)
    n = int(rng.integers(17, 22))
    t = np.linspace(0, 1, n + 1)
    line = t[:, None] * path * direction + np.sin(np.pi * t[:, None]) * rng.uniform(-15, 15) * side
    back = np.linspace(0, 1, 25 - n + 1)[1:, None]
    tail = line[-1] + back * (-direction * rng.uniform(5, 45) + side * rng.uniform(-14, 14))
    # One open-loop sequence reused for all geometries. The policy never receives it.
    actions = (np.diff(np.concatenate([line, tail]), axis=0) / 44.0).astype(np.float32)
    assert actions.shape == (25, 2) and np.max(np.abs(actions)) <= 1
    return start, actions


def valid(world, first=False):
    px, py = world.agent.position
    if min(px, py) < 22 or max(px, py) > 489:
        return False
    for poly in world.block.shapes:
        bb = poly.cache_bb()
        if min(bb.left, bb.bottom) < 7.01 or max(bb.right, bb.top) > 503.99:
            return False
        if first and poly.point_query(world.agent.position).distance < 16.5:
            return False
    return True


def generate(start, actions, seed):
    result = {}
    for kind in GEOMS:
        world = reset(kind, start, start, seed)
        try:
            if not valid(world, True):
                return None
            before = world.render().copy()
            for a in actions:
                obs, _, _, trunc, _ = world.step(a.copy())
                if trunc or not valid(world):
                    return None
            target = obs["state"].copy()
            distance = np.linalg.norm(target[2:4] - start[2:4])
            if distance < 22 or distance > 125:
                return None
            result[kind] = (before, world.render().copy(), target)
        finally:
            world.close()
    return result


def build():
    t = time.perf_counter()
    rng = np.random.default_rng(GENERATOR)
    accepted = []
    records = {k: [] for k in GEOMS}
    attempts = 0
    while len(accepted) < COUNT:
        attempts += 1
        if attempts > 50000:
            raise ValueError("Insufficient matched cases")
        initial, actions = propose(rng)
        seed = 710000 + attempts
        if np.any(initial[:2] < 24) or np.any(initial[:2] > 487):
            continue
        try:
            case = generate(initial, actions, seed)
        except InvalidStart:
            continue
        if not case:
            continue
        for k, v in case.items():
            records[k].append(v)
        accepted.append((initial, actions, seed))
        if len(accepted) % 100 == 0:
            gc.collect()
            print(
                "Accepted",
                len(accepted),
                "of",
                attempts,
                "in",
                round(time.perf_counter() - t, 2),
                "s",
                flush=True,
            )
    starts, commands, seeds = map(np.stack, zip(*accepted))
    n = len(starts)
    for k in GEOMS:
        pixels, target_rgb, goals = map(np.stack, zip(*records[k]))
        put(
            k,
            pixels,
            target_rgb,
            starts,
            goals,
            np.zeros((n, 5, 2), np.float32),
            np.full(n, -1),
            np.zeros(n, dtype=int),
            np.arange(n),
            seeds,
            25,
        )
    save_npz(PROTOCOL / "witness.npz", actions=commands, reset_seed=seeds, initial=starts)
    write(
        PROTOCOL / "geometry.json",
        dict(
            shapes=GEOMS,
            number=n,
            attempts=attempts,
            seed=GENERATOR,
            rules="No initial contact. All 25 steps within arena. Final block displacement 22..125 in all shapes.",
            witness_sha256=digest(PROTOCOL / "witness.npz"),
        ),
    )
    print("Generated targets, s", round(time.perf_counter() - t, 2))


def verify():
    with np.load(PROTOCOL / "witness.npz") as data:
        initial, actions, seeds = data["initial"], data["actions"], data["reset_seed"]
    count = 0
    first = []
    for kind in GEOMS:
        data = load_case(kind)
        np.testing.assert_array_equal(initial, data["initial"])
        np.testing.assert_array_equal(seeds, data["reset_seed"])
        assert not score(initial, data["target"]).any()
        for i, (s, a, k, target) in enumerate(zip(initial, actions, seeds, data["target"])):
            world = reset(kind, s, target, k)
            try:
                assert valid(world, True)
                np.testing.assert_array_equal(world.render(), data["view"][i])
                hits = []
                for command in a:
                    obs, _, hit, trunc, _ = world.step(command.copy())
                    assert valid(world) and not trunc and bool(hit) == bool(score(obs["state"], target))
                    hits.append(hit)
                # The offline witness runs through step 25 even if there was an earlier hit.
                assert hits[24]
                first.append(int(np.argmax(hits)) + 1)
                np.testing.assert_allclose(obs["state"], target, atol=1e-7, rtol=0)
                np.testing.assert_array_equal(world.render(), data["goal"][i])
                count += 1
            finally:
                world.close()
        print("Independently verified", kind, len(initial), "reachable goals", flush=True)
    assert count == 3 * COUNT
    write(
        PROTOCOL / "geometry_replay.json",
        dict(
            verified=count,
            confirmed_step=25,
            first_hits=first,
            exact_RGB=True,
            target_state_atol=1e-7,
            mean_first_hit=float(np.mean(first)),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    verify() if parser.parse_args().verify else build()
