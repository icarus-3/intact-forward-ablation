"""Training split only. Paired RGB examples after a real training-set drop and a clean grasp."""

import argparse, gc
import numpy as np
import torch
from common import OUT, TASK, sha, read, write, harray
from evaluate import Agent
from recovery import BASE, folder
from rt_adapter import make, rgb, qpos
from rt_data import get_example, resize
from rt_expert import measure, write_npz
from verify_grasp import sides
from disturb import eligible, intervene

DEST = OUT / "retry/train"


def replay(agent, f, drop):
    q = read(f)
    assert q["split"] == "train" and q["for_training"] and q["effective"] and q["actor"] == agent.identity
    assert q["trace"] == sha(f.with_suffix(".npz"))
    i = q["index"]
    dest = DEST / str(q["seed"]) / ("slip.json" if drop else "clean.json")
    if dest.exists():
        a = read(dest)
        assert (
            a["sha"] == sha(dest.with_suffix(".npz"))
            and a["source"] == q["trace"]
            and a["code"] == sha(__file__)
        )
        return
    env = make(TASK, q["seed"], False)
    try:
        agent.reset(i)
        first = rgb(env)
        assert harray(first) == q["first"]
        g, _, _ = get_example(agent.bank, first)
        goal = agent.bank["goals"][g]
        assert harray(goal) == q["goal"]
        prior = np.tile(qpos(env), (5, 1))
        ground = float(measure(env)[2])
        issued = []
        images = []
        history = []
        ticks = []
        states = []
        contacts = []
        event = None
        cut = q["commands"]

        def snap():
            images.append(resize(rgb(env)))
            history.append(prior)
            ticks.append(env.take_action_cnt)
            states.append(measure(env))
            contacts.append(sides(env))

        while not env.eval_success and env.take_action_cnt < min(cut + 45, 400):
            snap()
            batch = agent.predict(images[-1], goal, prior)
            for a in batch:
                env.take_action(a)
                issued.append(a)
                if drop and event is None and eligible(env, "slip", ground, env.take_action_cnt):
                    event, points = intervene(env, "slip", q["seed"], ground)
                    assert event == q["event"]
                if env.eval_success:
                    break
            prior = np.array(issued[-5:])
        snap()
        n = min(cut, len(issued))
        with np.load(f.with_suffix(".npz")) as src:
            np.testing.assert_array_equal(src["actions"][:n], issued[:n])
            if drop:
                assert len(issued) >= cut and event == q["event"]
                np.testing.assert_array_equal(src["event_series"], points)
                np.testing.assert_array_equal(src["expert_frames"][0], images[cut // 5])
        assert len(issued) == env.take_action_cnt
        save = dest.with_suffix(".npz")
        write_npz(
            save,
            images=images,
            history=history,
            ticks=ticks,
            states=states,
            contacts=contacts,
            actions=issued,
        )
        result = dict(
            seed=q["seed"],
            drop=drop,
            actor=agent.identity,
            source=q["trace"],
            edge=cut,
            code=sha(__file__),
            sha=sha(save),
            event=event,
            ticks=len(issued),
            native=bool(env.eval_success),
        )
        write(dest, result)
        print("VISUAL_TRAIN", q["seed"], int(drop), cut, len(issued), int(env.eval_success), flush=True)
    finally:
        env.close_env(clear_cache=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("start", type=int)
    p.add_argument("stop", type=int)
    a = p.parse_args()
    torch.set_num_threads(1)
    agent = Agent(BASE, 3072)
    inputs = [x for x in sorted(folder("train", BASE, "slip").glob("[0-9]*.json")) if read(x)["effective"]]
    assert len(inputs) == 12
    for f in inputs[a.start : a.stop]:
        for drop in (True, False):
            replay(agent, f, drop)
            gc.collect()
