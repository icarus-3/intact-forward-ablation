"""Lock all initial scene identities before evaluating policies. Only native UnStableError is skipped."""

import argparse, gc, resource
from rt_data import RESULTS, TASKS, sha, read, write, digest
from rt_adapter import make, rgb, demo_info
from rt_expert import measure


def prepare(task, split):
    first, count = {"dev": (200000, 8), "test": (100000, 50)}[split]
    path = RESULTS / task / "scenes" / (split + ".json")
    if path.exists():
        data = read(path)
        assert len(data["accepted"]) == count and data["first"] == first
        print("Existing", path, digest(path))
        return
    seeds = demo_info(task)[0]
    accepted = []
    rejected = []
    seed = first
    while len(accepted) < count:
        assert seed not in seeds
        try:
            env = make(task, seed, updates=False)
        except Exception as e:
            if (type(e).__module__, type(e).__name__) != ("envs.utils.create_actor", "UnStableError"):
                raise
            assert f"seed({seed})" in str(e)
            print("Invalid initialization", task, seed, str(e), flush=True)
            rejected.append(dict(seed=seed, exception=type(e).__name__, reason=str(e)))
        else:
            assert env.take_action_cnt == 0 and not env.eval_success
            frame = rgb(env)
            state = measure(env)
            accepted.append(
                dict(
                    index=len(accepted),
                    seed=seed,
                    initial_state_sha256=sha(state),
                    initial_view_sha256=sha(frame),
                )
            )
            env.close_env(clear_cache=False)
            del env
            print(
                "Stable",
                task,
                split,
                len(accepted),
                seed,
                "MiB",
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
                flush=True,
            )
        gc.collect()
        seed += 1
    assert sorted(e["seed"] for e in accepted + rejected) == list(range(first, seed))
    record = dict(
        task=task,
        split=split,
        first=first,
        accepted=accepted,
        rejected=rejected,
        sampling="first stable resets in order; official UnStableError only",
        policy_calls=0,
        expert_attempts=0,
    )
    write(path, record)
    print("Locked", task, split, count, len(rejected), digest(path), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=TASKS)
    p.add_argument("split", choices=["test", "dev"])
    a = p.parse_args()
    prepare(a.task, a.split)
