"""Finite ACT and Diffusion Policy fits on one device, no use of held or test outcomes."""

import argparse, time, json, math, copy
import torch, numpy as np
from common import data, order, harray, sha, aliases, metadata, write, read, torch_hash, P1, TASK, ROOT
from upstream import PINS
from policy import Learner, scale, minibatches, noise_sequence, tensors


def rank_folder(tag, seed):
    return aliases(tag) / str(seed)


def train(a):
    folder = rank_folder(a.tag, a.seed)
    folder.mkdir(parents=True, exist_ok=True)
    recipe = {k: v for k, v in vars(a).items() if k != "device"}
    if (folder / "fit.json").exists():
        old = read(folder / "fit.json")
        assert old["args"] == recipe and old["weights"] == sha(folder / "weights.pt")
        print("Already complete", a.tag, a.seed)
        return
    s, z = data(a.dataset)
    inputs = scale(z, a.family, a.kind)
    torch.manual_seed(a.seed)
    m = Learner(a.family, a.kind, inputs, a.pretrained, a.ddim)
    init = torch_hash(m)
    p = list(m.parameters())
    m.to(a.device).train()
    is_act = a.family == "act"
    target = copy.deepcopy(m).eval().requires_grad_(False) if not is_act else m
    lr = a.lr or (1.0e-5 if is_act else 1.0e-4)
    if is_act:
        groups = [
            {"params": [v for k, v in m.named_parameters() if ("model.backbone." in k) == b], "lr": lr}
            for b in (False, True)
        ]
        opt = torch.optim.AdamW(groups, lr=lr, weight_decay=1e-4, fused=a.device == "cuda")
    else:
        opt = torch.optim.AdamW(p, lr=lr, betas=(0.95, 0.999), weight_decay=1e-6, fused=a.device == "cuda")
    ids = order(len(z["index"]), a.seed, a.steps, a.batch)
    begin, stop, goal, sub = minibatches(z, ids, a.seed)
    if a.dataset == "s1" and a.seed in (3072, 3073, 3074) and a.steps == 1600 and a.batch == 16:
        for g in "BD":
            source = P1 / TASK / "clean" / str(a.seed) / g / "settings.json"
            assert read(source)["order"] == harray(ids) and read(source)["data_sha256"] == s["data_sha256"]
    settings = dict(
        task=TASK,
        args=recipe,
        seed=a.seed,
        group=a.tag,
        exp=a.dataset,
        init=init,
        family=a.family,
        kind=a.kind,
        steps=a.steps,
        batch=a.batch,
        learning_rate=lr,
        scale=inputs,
        actor_horizon=m.horizon,
        data_sha256=s["data_sha256"],
        goal_sha256=s["goal_sha256"],
        windows=len(z["index"]),
        order=harray(ids),
        suborder=sub,
        train_episodes=len(s["train_ids"]),
        parameters=sum(v.numel() for v in p),
        horizon_exec=5,
        input=["current_rgb", "goal_rgb", "previous_5_commands"],
        optimizer="AdamW",
        ema=not is_act,
        code={k: sha(ROOT / "p2" / k) for k in ("upstream.py", "policy.py", "train_base.py", "common.py")},
        vendors=PINS,
        apparatus=metadata(),
    )
    write(folder / "setup.json", settings)
    print(
        "START", a.tag, a.seed, a.steps, a.batch, settings["parameters"], init, settings["order"], flush=True
    )
    t = time.perf_counter()
    with (folder / "metrics.jsonl").open("w") as fp:
        for j in range(a.steps):
            if not is_act:
                warm = min(240, max(1, a.steps // 8))
                mult = (
                    (j + 1) / warm
                    if j < warm
                    else (1 + math.cos(math.pi * (j - warm) / (a.steps - warm))) * 0.5
                )
                opt.param_groups[0]["lr"] = lr * mult
            opt.zero_grad(set_to_none=True)
            sample = tensors(z, begin[j], stop[j], goal[j], m.horizon)
            sample = [u.to(a.device, non_blocking=True) for u in sample]
            with torch.autocast(a.device, dtype=torch.bfloat16, enabled=(a.device == "cuda" and not a.fp32)):
                loss, recon, kl = m.loss(*sample)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(p, 1.0)
            if j == 0:
                branches = {}
                for k, b in m.model.named_children():
                    branches[k] = sum(
                        v.grad.float().norm().item() for v in b.parameters() if v.grad is not None
                    )
                assert sum(branches.values()) > 0 and all(np.isfinite(v) for v in branches.values())
                print("gradients", branches)
            opt.step()
            if not is_act:
                # Power-law exponential moving average of the denoiser and the image encoder.
                with torch.no_grad():
                    rate = max((1 + j) ** (-0.75), 1e-4)
                    torch._foreach_lerp_(list(target.parameters()), p, rate)
            if j == 0 or (j + 1) % 100 == 0 or j == a.steps - 1:
                v = [float(x.detach()) for x in (loss, recon, kl, grad_norm)]
                if not np.isfinite(v).all():
                    raise ValueError(v)
                record = dict(
                    step=j + 1,
                    seconds=time.perf_counter() - t,
                    loss=v[0],
                    primary=v[1],
                    kl=v[2],
                    gradient=v[3],
                    lr=opt.param_groups[0]["lr"],
                    vram=torch.cuda.max_memory_reserved() / 2**20 if a.device == "cuda" else 0,
                )
                fp.write(json.dumps(record) + "\n")
                fp.flush()
                print(
                    "FIT",
                    a.tag,
                    a.seed,
                    j + 1,
                    round(v[0], 6),
                    round(record["seconds"], 2),
                    round(record["vram"]),
                    flush=True,
                )
    duration = time.perf_counter() - t
    del opt
    target.eval()
    val = tensors(z, begin[0], stop[0], goal[0], m.horizon)
    noise = torch.cat([noise_sequence(a.seed, i, 0) for i in range(a.batch)])
    with torch.inference_mode():
        out = target.act5(val[0].to(a.device), val[1].to(a.device), noise.to(a.device)).cpu()
        assert tuple(out.shape) == (a.batch, 5, 14) and torch.isfinite(out).all()
    temp = folder / "weights.part"
    torch.save(target.cpu().state_dict(), temp)
    temp.replace(folder / "weights.pt")
    # Class created without any initialization checkpoint at inference.
    test = Learner(a.family, a.kind, inputs, False, a.ddim)
    test.load_state_dict(
        torch.load(folder / "weights.pt", map_location="cpu", weights_only=True), strict=True
    )
    test.eval()
    assert torch_hash(target) == torch_hash(test)
    with torch.inference_mode():
        y = test.act5(val[0], val[1], noise)
        y2 = test.act5(val[0], val[1], noise)
        torch.testing.assert_close(y, y2, rtol=0, atol=0)
        assert torch.isfinite(y).all()
    error = float((out - y).abs().max())
    export = dict(
        weights=sha(folder / "weights.pt"),
        history=sha(folder / "metrics.jsonl"),
        seconds=duration,
        gpu_cpu_absmax=error,
        smoke_batch=harray(y.numpy()),
        grads=branches,
        stats=record,
    )
    write(folder / "fit.json", dict(**settings, **export))
    print("FINISHED", a.tag, a.seed, round(duration, 1), "cross device", error, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("family", choices=["act", "diffusion"])
    parser.add_argument("kind", choices=["absolute", "relative"])
    parser.add_argument("seed", type=int)
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument("--dataset", default="s1")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--ddim", type=int, default=16)
    parser.add_argument("--lr", type=float)
    torch.set_num_threads(1)
    train(parser.parse_args())
