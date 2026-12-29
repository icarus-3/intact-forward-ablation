"""Run the locked 5-step feedback protocol. Never evaluate any forward predictor."""

import argparse
import gc
import time
import numpy as np
import torch
from cases import load_case, save_npz, as_sha
from physics import reset, score
from policy import Policy
from design import TRAIN, RESULTS, ROOT, GROUPS, read, write, digest
from locations import PROTOCOL, GEOMS, SOURCES, MAX, BATCH, DIM


def run_batch(policy, data, kind, offset, stop, cold):
    sl = slice(offset, stop)
    initial, goals, reset_seeds = [data[k][sl] for k in ("initial", "target", "reset_seed")]
    n = len(initial)
    envs = [reset(kind, s, target, seed) for s, target, seed in zip(initial, goals, reset_seeds)]
    history = data["history"][sl].copy()
    if cold:
        history.fill(0)
    states = np.full((n, MAX + 1, 7), np.nan, dtype="float64")
    acts = np.full((n, MAX, 2), np.nan, dtype="float32")
    histories = np.full((n, MAX // DIM, DIM, 2), np.nan, dtype="float32")
    active = np.zeros((n, MAX // DIM), bool)
    first = np.zeros(n, "int16")
    states[:, 0] = initial
    plans = []
    counts0 = policy.counts.copy()
    try:
        for t in range(0, MAX, DIM):
            alive = np.flatnonzero(first == 0)
            if not len(alive):
                break
            active[alive, t // DIM] = True
            histories[alive, t // DIM] = history[alive]
            if t == 0:
                view = data["view"][offset + alive]
                if kind in GEOMS:
                    np.testing.assert_array_equal(view, np.stack([env.render() for env in envs]))
            else:
                view = np.stack([envs[j].render() for j in alive])
            goal = data["goal"][offset + alive]
            # Only the current RGB, target RGB, and causal action history cross this boundary.
            block = policy(view, goal, history[alive])
            plans.append((offset, t, len(alive)))
            assert block.shape == (len(alive), DIM, 2)
            for j, commands in zip(alive, block):
                env = envs[j]
                for tick, command in enumerate(commands, t):
                    obs, _, done, truncated, _ = env.step(command.copy())
                    assert not truncated
                    acts[j, tick] = command
                    states[j, tick + 1] = obs["state"]
                    if done:
                        first[j] = tick + 1
                        break
                if first[j] == 0:
                    history[j] = commands
        matches = score(states[:, 1:], goals[:, None, :])
        np.testing.assert_array_equal(first, np.where(matches.any(1), matches.argmax(1) + 1, 0))
        used = np.arange(MAX)[None, :] < np.where(first > 0, first, MAX)[:, None]
        np.testing.assert_array_equal(np.isfinite(acts).all(-1), used)
        np.testing.assert_array_equal(np.isfinite(states[:, 1:]).all(-1), used)
        np.testing.assert_array_equal(active, used[:, ::DIM])
        counts = {key: policy.counts[key] - v for key, v in counts0.items()}
        assert counts["actor"] == counts["actor_core"] == len(plans)
        assert counts["actor_examples"] == int(active.sum())
        assert sum(counts[k] for k in ("predictor", "pred_proj", "solver", "prediction_core")) == 0
        return dict(
            actions=acts,
            states=states,
            histories=histories,
            active=active,
            first=first,
            plans=np.asarray(plans, dtype=np.int32),
        ), counts
    finally:
        for env in envs:
            env.close()


def evaluate(policy, folder, name):
    start = time.perf_counter()
    source, cold = SOURCES[name]
    out = folder / (name + ".json")
    trace = out.with_suffix(".npz")
    source_file = PROTOCOL / (source + ".npz")
    signatures = dict(
        model_sha256=policy.sha,
        input_sha256=digest(source_file),
        scale_sha256=digest(PROTOCOL / "scaler.json"),
        evaluator_sha256={
            p: digest(ROOT / "a8" / p)
            for p in ("roll.py", "physics.py", "policy.py", "cases.py", "locations.py")
        },
    )
    if out.exists():
        prior = read(out)
        assert prior["trace_sha256"] == digest(trace)
        assert prior["signatures"] == signatures
        print("Already verified", folder.name, name, prior["success"])
        return
    data = load_case(source)
    parts = []
    n = len(data["initial"])
    totals = {key: 0 for key in policy.counts}
    for off in range(0, n, BATCH):
        a, counts = run_batch(policy, data, source, off, min(off + BATCH, n), cold)
        for k, v in counts.items():
            totals[k] += v
        parts.append(a)
        if len(parts) % 5 == 0:
            gc.collect()
    t = {k: np.concatenate([x[k] for x in parts]) for k in parts[0]}
    save_npz(trace, **t)
    result = dict(
        signatures=signatures,
        source=source,
        name=name,
        n=n,
        success=int(np.count_nonzero(t["first"])),
        history_zero=cold,
        feedback_interval=DIM,
        maximum=MAX,
        counts=totals,
        original_parameters=policy.original_params,
        deployed_parameters=policy.control_params,
        device=torch.cuda.get_device_name() if policy.device.type == "cuda" else "cpu",
        observed_inputs=["current_rgb", "goal_rgb", "previous_5_primitive_actions"],
        trace_sha256=digest(trace),
        seconds=time.perf_counter() - start,
    )
    write(out, result)
    print(
        "SCORED",
        folder.name,
        name,
        result["success"],
        "/",
        n,
        "seconds",
        round(result["seconds"], 2),
        "decisions",
        totals["actor_examples"],
        "prediction calls",
        totals["predictor"],
        flush=True,
    )


def anchor(device):
    policy = Policy(ROOT / "model/pusht", device)
    data = load_case("p0")
    tic = time.perf_counter()
    actual, counts = run_batch(policy, data, "p0", 0, 100, False)
    print("Anchor batch elapsed", time.perf_counter() - tic, "hits", (actual["first"] > 0).sum(), counts)
    folder = ROOT / "results/a8_anchor/anchor_seed0"
    info = read(folder / "evaluation.txt.json")
    assert np.array_equal(data["episode"][:100], info["eval_episodes"])
    assert np.array_equal(data["start"][:100], info["eval_start_steps"])
    with np.load(folder / "trace.npz") as z:
        ref_actions = z["actions"].transpose(1, 0, 2)
        ref_states = z["states"].transpose(1, 0, 2)
        history = z["histories"].transpose(1, 0, 2, 3)
        hit = z["success"].T
        expected = np.where(hit.any(1), hit.argmax(1) + 1, 0)
        diff = np.abs(actual["actions"] - ref_actions)
        sdiff = np.abs(actual["states"] - ref_states)
        print("changed outcomes", ((expected > 0) != (actual["first"] > 0)).sum())
        print("max action differences", np.nanmax(diff, axis=(0, 2)).round(7))
        print("max state differences", np.nanmax(sdiff, axis=(0, 2)).round(7))
        print("changed time to hit", int(np.sum(expected != actual["first"])))
        np.testing.assert_array_equal(actual["histories"][:, 0], history[:, 0])
        np.testing.assert_array_equal(expected, actual["first"])
        mask = np.arange(50)[None, :] < np.where(expected > 0, expected, 50)[:, None]
        np.testing.assert_allclose(actual["actions"][mask], ref_actions[mask], atol=1e-6, rtol=0)
        np.testing.assert_array_equal(
            actual["states"][:, 1:][mask].astype(np.float32), ref_states[:, 1:][mask]
        )
        np.testing.assert_array_equal(
            actual["histories"][actual["active"]], history[:, ::5][actual["active"]]
        )
        meta = dict(
            checkpoint=policy.sha,
            comparison="p0/eval_variant.py --blocks 1 --first-block, grouped, seed 0",
            n=100,
            success=int((expected > 0).sum()),
            max_action_error=float(np.nanmax(diff)),
            float32_states_equal=True,
            first_hit_equal=True,
            counts=counts,
            trace_sha256=digest(folder / "trace.npz"),
            commands=int(mask.sum()),
            reference_actions_sha256=as_sha(ref_actions[mask]),
            actual_actions_sha256=as_sha(actual["actions"][mask]),
        )
        write(PROTOCOL / "anchor.json", meta)
    print("Anchor matches the upstream simulator", flush=True)


def run_group(group, names, device):
    path = TRAIN / group
    assert (path / "COMPLETE.json").exists()
    policy = Policy(path / "exports/pusht", device)
    for k in names:
        evaluate(policy, RESULTS / group / "traces", k)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("group", choices=[*GROUPS, "anchor"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--tests", nargs="+", choices=SOURCES, default=list(SOURCES))
    args = parser.parse_args()
    if args.group == "anchor":
        anchor(args.device)
    else:
        run_group(args.group, args.tests, args.device)
