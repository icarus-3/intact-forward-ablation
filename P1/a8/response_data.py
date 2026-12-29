"""Physics-only labels. No policy, no network, no optimization, no success-rate evaluation."""

import time
import gc
import numpy as np
from stable_worldmodel.envs.pusht.env import PushT
from cases import save_npz
from locations import PROTOCOL
from design import digest, write


def build():
    with np.load(PROTOCOL / "probe_input.npz") as p:
        states = p["state"]
        tr = int(p["train_n"])
    t = time.perf_counter()
    commands = np.array([[0.25, 0], [-0.25, 0], [0, 0.25], [0, -0.25]], dtype="float32")
    sim = PushT()
    sim.reset(seed=814, options={"variation": []})
    results = np.empty((len(states), 4, 7))
    initial = np.empty_like(states)
    inside = np.ones(len(states), bool)
    for i, state in enumerate(states):
        for k, command in enumerate(commands):
            # Build a new Pymunk space so no contact history survives from any other intervention.
            sim._setup()
            sim._set_state(state.copy())
            sim._set_goal_state(state.copy())
            if k == 0:
                initial[i] = sim._get_obs()
            elif not np.array_equal(initial[i], sim._get_obs()):
                raise RuntimeError("Different initial states at the same pose")
            for step in range(5):
                obs, _, _, trunc, _ = sim.step(command.copy())
                assert not trunc
                x, y = obs["state"][:2]
                if min(x, y) < 21 or max(x, y) > 490:
                    inside[i] = False
            results[i, k] = obs["state"]
        if (i + 1) % 1000 == 0:
            gc.collect()
        if (i + 1) % 3000 == 0:
            print(i + 1, "initial states, s", round(time.perf_counter() - t, 1), flush=True)
    sim.close()
    assert np.isfinite(results).all()
    # Replay a fixed subset with newly constructed objects and reverse the order of commands.
    alt = PushT()
    alt.reset(seed=137, options={"variation": []})
    ids = np.random.default_rng(137).choice(len(states), 256, replace=False)
    for i in ids:
        for k in (3, 2, 1, 0):
            alt._setup()
            alt._set_state(states[i].copy())
            alt._set_goal_state(states[i].copy())
            np.testing.assert_array_equal(alt._get_obs(), initial[i])
            for j in range(5):
                alt.step(commands[k].copy())
            np.testing.assert_allclose(alt._get_obs(), results[i, k], atol=1e-7, rtol=0)
    alt.close()
    path = PROTOCOL / "responses.npz"
    save_npz(path, initial=initial, commands=commands, final=results, inside=inside, repeat_ids=ids)
    meta = dict(
        label_sha256=digest(path),
        probe_inputs=digest(PROTOCOL / "probe_input.npz"),
        train_n=int(inside[:tr].sum()),
        test_n=int(inside[tr:].sum()),
        total_states=len(states),
        replay_states=len(ids),
        commands_per_state=4,
        steps=5,
        repeated_final_state_tolerance=1e-7,
        seconds=time.perf_counter() - t,
    )
    write(PROTOCOL / "responses.json", meta)
    print(meta, flush=True)


if __name__ == "__main__":
    build()
