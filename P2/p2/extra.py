"""One DAgger-style supervised update and an equal-steps clean continued-training control."""

import argparse, time, json
import torch, numpy as np
from common import ROOT, OUT, aliases, read, write, sha, torch_hash, harray, metadata, data, order, TASK
from policy import Learner, limits, minibatches, tensors
from gate import validate
from lock import immutable


def pairs(z, seed, steps, batch, mixed, stats):
    assert batch == 16
    ids = order(len(z["group"][z["group"] < 40]), seed + 8711, steps, batch)
    begin, end, goal, _ = minibatches(z, ids, seed + 8711)
    assert (z["group"][ids] < 40).all()
    if mixed:
        # Every update keeps exactly 8 matched clean samples. The remaining 8 are expert labels.
        # Four new samples cover whole corrected trajectories and four focus on the onset.
        rng = np.random.default_rng(seed + 42031)
        lo, hi = limits(z)
        kinds = ["move", "bump", "slip"]
        loc = rng.integers(0, 3, (steps, 8))
        for number, k in enumerate(kinds):
            possible = [40 + j for j, v in enumerate(stats["corrections"]) if v["kind"] == k]
            ep = rng.choice(possible, size=(steps, 8))
            offset = rng.random((steps, 8))
            length = hi[ep] - lo[ep] - 4
            length[:, 4:] = np.minimum(length[:, 4:], 10)
            ix = lo[ep] + (length * offset).astype(int)
            ix[:, 7] = lo[ep[:, 7]]
            g = np.array([hi[v["goal_idx"]] for v in stats["corrections"]])[ep - 40]
            mask = loc == number
            for arr, new in zip((begin, end, goal), (ix, hi[ep], g)):
                arr[:, 8:][mask] = new[mask]
        assert (begin[:, 8:] >= lo[40]).all() and (begin[:, :8] < lo[40]).all()
    assert (begin + 5 <= end).all()
    return begin, end, goal


def fit(mixed):
    p = validate()
    cfg = read(OUT / "recovery/plan.json")
    assert p == cfg["parent"]
    tag = "extra_recovery" if mixed else "extra_clean"
    dataset = "corrected" if mixed else "s1"
    steps, batch, lr, seed = cfg["steps"], cfg["batch"], cfg["adamw_lr"], cfg["seed"]
    out = aliases(tag) / str(seed)
    out.mkdir(parents=True, exist_ok=True)
    parent = aliases(p["tag"]) / str(seed)
    parent_cfg = read(parent / "fit.json")
    assert parent_cfg["weights"] == sha(parent / "weights.pt")
    stats, z = data(dataset)
    assert parent_cfg["goal_sha256"] == stats["goal_sha256"]
    if mixed:
        assert (
            stats["plan"] == sha(OUT / "recovery/plan.json")
            and stats["parent_sha256"] == parent_cfg["data_sha256"]
        )
    start, stop, goal = pairs(z, seed, steps, batch, mixed, stats)
    chosen = np.stack([start, stop, goal])
    torch.manual_seed(seed + 42031)
    net = Learner("act", "relative", parent_cfg["scale"])
    net.load_state_dict(torch.load(parent / "weights.pt", map_location="cpu", weights_only=True))
    params = list(net.parameters())
    spec = dict(
        task=TASK,
        group=tag,
        seed=seed,
        exp=dataset,
        parent=parent_cfg["weights"],
        parent_steps=parent_cfg["steps"],
        plan=sha(OUT / "recovery/plan.json"),
        init=torch_hash(net),
        steps=steps,
        batch=batch,
        lr=lr,
        kind="relative",
        family="act",
        args=dict(ddim=16, pretrained=True, aggregate=mixed),
        data_sha256=stats["data_sha256"],
        goal_sha256=stats["goal_sha256"],
        order=harray(chosen),
        paired_first_half=harray(chosen[:, :, :8]),
        scale=parent_cfg["scale"],
        parameters=sum(q.numel() for q in params),
        code={
            name: sha(ROOT / "p2" / name) for name in ["policy.py", "upstream.py", "extra.py", "aggregate.py"]
        },
    )
    if mixed:
        ctrl = read(aliases("extra_clean") / str(seed) / "setup.json")
        for k in [
            "paired_first_half",
            "init",
            "parameters",
            "parent",
            "batch",
            "steps",
            "seed",
            "lr",
            "plan",
            "scale",
        ]:
            assert ctrl[k] == spec[k]
    immutable(out / "setup.json", spec)
    if (out / "fit.json").exists():
        assert sha(out / "weights.pt") == read(out / "fit.json")["weights"]
        print("Complete", tag)
        return
    net.to("cuda").train()
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4, fused=True)
    t = time.time()
    with (out / "metrics.jsonl").open("w") as log:
        for j in range(steps):
            optimizer.zero_grad(set_to_none=True)
            inputs = [v.to("cuda") for v in tensors(z, start[j], stop[j], goal[j], net.horizon)]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, mae, kl = net.loss(*inputs)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            if j == 0 or (j + 1) % 100 == 0 or j == steps - 1:
                a = [float(x.detach()) for x in [loss, mae, kl, norm]]
                assert np.isfinite(a).all() and a[-1] > 0
                v = dict(step=j + 1, loss=a[0], mae=a[1], kl=a[2], norm=a[3], seconds=time.time() - t)
                print(json.dumps(v), file=log, flush=True)
                print("CORRECT", tag, j + 1, round(v["loss"], 5), round(v["seconds"], 2), flush=True)
    net.eval()
    with torch.inference_mode():
        u = net.act5(*inputs[:2]).cpu()
    net.cpu()
    torch.save(net.state_dict(), out / "weights.pt")
    check = Learner("act", "relative", parent_cfg["scale"]).eval()
    check.load_state_dict(torch.load(out / "weights.pt", map_location="cpu", weights_only=True))
    with torch.inference_mode():
        v = check.act5(*[x.cpu() for x in inputs[:2]])
    assert torch.isfinite(v).all() and torch_hash(check) == torch_hash(net) != spec["init"]
    err = float((u - v).abs().max())
    write(
        out / "fit.json",
        dict(
            **spec,
            weights=sha(out / "weights.pt"),
            history=sha(out / "metrics.jsonl"),
            seconds=time.time() - t,
            gpu_cpu_absmax=err,
            apparatus=metadata(),
        ),
    )
    print("UPDATED", tag, err, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["clean", "mix"])
    fit(p.parse_args().mode == "mix")
