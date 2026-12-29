"""Common reset and scoring for the frozen one-block policy and independent witness replay."""

import numpy as np
from stable_worldmodel.envs.pusht.env import PushT
from locations import GEOMS


class InvalidStart(ValueError):
    """The simulator displaced the block while resolving a contact at reset."""


def reset(kind, start, goal, seed):
    world = PushT()
    if kind in GEOMS:
        idx = world.shapes.index(GEOMS[kind])
        # Use exactly the same contact-free initial state in the two setup calls.
        # This avoids random contacts in the simulator's auxiliary goal rendering.
        world.reset(
            seed=int(seed),
            options=dict(
                variation=[],
                variation_values={"block.shape": idx},
                state=start.copy(),
                goal_state=start.copy(),
            ),
        )
        assert world.variation_space["block"]["shape"].value == idx
        if not np.allclose(world._get_obs(), start, rtol=0, atol=1e-9):
            world.close()
            raise InvalidStart("Initial pose changed during reset")
    else:
        world.reset(seed=int(seed))
        world._set_state(start.copy())
    world._set_goal_state(goal.copy())
    return world


def score(state, target):
    d = np.asarray(state, dtype=np.float64) - np.asarray(target, dtype=np.float64)
    angle = np.abs((d[..., 4] + np.pi) % (2 * np.pi) - np.pi)
    dist = np.linalg.norm(d[..., :4], axis=-1)
    return (dist < 20) & (angle < np.pi / 9)
