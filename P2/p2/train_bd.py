"""Matched B/D, using P1's unmodified loss, model, codec, schedule and actor export."""

import argparse, time, json
from pathlib import Path
from common import ROOT, aliases, P1, TASK, SEEDS, read, write, sha as digest, data, metadata
from rt_joint import Codec, components, config, export, hash_weights, grad_norms, learning_rate, SIZE, sha
from tiny import build
import numpy as np
import torch


def run(a):
    from omegaconf import OmegaConf
    from module import SIGReg

    torch.set_num_threads(2)
    task = TASK
    folder = aliases(a.tag) / str(a.seed)
    folder.mkdir(exist_ok=True, parents=True)
    if (folder / "fit.json").exists():
        prior = read(folder / "fit.json")
        assert prior["exp"] == a.exp and prior["group"] == a.tag and prior["condition"] == a.group
        assert prior["seed"] == a.seed and prior["steps"] == a.steps and prior["batch"] == a.batch
        assert prior["kind"] == a.kind and prior["schedule"]["lr"] == a.lr
        assert (
            digest(folder / "weights.pt") == prior["weights"]
            and digest(folder / "actor.pt") == prior["export"]["actor_sha256"]
        )
        print("Already complete", folder)
        return
    stats, z = data(a.exp)
    rgb, cmd, idx, goal = [z[k] for k in ("rgb", "commands", "index", "goal")]
    assert len(idx) == len(goal) == stats["windows"] and np.isfinite(cmd).all()
    if a.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(a.cap, device=0)
    else:
        assert a.steps <= 8
    m = build(a.seed)
    init = hash_weights(m.state_dict())
    if a.seed in (3072, 3073, 3074):
        ref = read(P1 / TASK / "clean" / str(a.seed) / a.group / "settings.json")
        assert init == ref["init"], (init, ref["init"])
    m = m.to(a.device).train()
    codec = Codec(stats, a.kind).to(a.device)
    OmegaConf.save(config(), folder / "config.yaml")
    params = list(m.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-3, fused=(a.device == "cuda"))
    reg = SIGReg(knots=17, num_proj=1024).to(a.device)
    schedule = {"lr": a.lr, "warmup_fraction": 0.05, "scheduler": "cosine"}
    # Shuffle full windows, cycling through independent permutations as needed.
    rng = np.random.default_rng(a.seed)
    order = np.concatenate(
        [rng.permutation(len(idx)) for _ in range((a.steps * a.batch + len(idx) - 1) // len(idx))]
    )[: a.steps * a.batch].reshape(a.steps, a.batch)
    Fwd = int(a.group == "D")
    setup = dict(
        task=task,
        seed=a.seed,
        group=a.tag,
        family="bd",
        condition=a.group,
        kind=a.kind,
        exp=a.exp,
        steps=a.steps,
        batch=a.batch,
        init=init,
        order=sha(order),
        parameters=sum(p.numel() for p in params),
        schedule=schedule,
        prediction_weight=Fwd,
        local_weight=0.1,
        goal_weight=0.05,
        sigreg_weight=0.015,
        sadl_weight=0.0,
        data_sha256=stats["data_sha256"],
        goal_sha256=stats["goal_sha256"],
        model_config=digest(folder / "config.yaml"),
        trainer=digest(Path(__file__)),
        core=digest(ROOT / "p1/rt_joint.py"),
        tiny=digest(ROOT / "p2/tiny.py"),
        train_episodes=len(stats["train_ids"]),
        windows=len(idx),
        device=a.device,
        frames=8,
        chunk=5,
        size=SIZE,
    )
    if a.exp == "s1" and a.seed in SEEDS and a.steps == 1600 and a.batch == 16:
        assert setup["order"] == ref["order"] and setup["data_sha256"] == ref["data_sha256"]
    if a.group == "D" and a.tag.endswith("_D"):
        pair = aliases(a.tag[:-1] + "B") / str(a.seed) / "settings.json"
        if pair.exists():
            expected = read(pair)
            assert setup == dict(expected, group=a.tag, condition=a.group, prediction_weight=Fwd)
    write(folder / "settings.json", setup)
    print("RUN", setup, flush=True)
    start = time.perf_counter()
    audits = []
    with (folder / "metrics.jsonl").open("w") as f:
        for step, ids in enumerate(order):
            lr = learning_rate(schedule, step, a.steps)
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            frames = idx[ids, None] + np.arange(8) * 5
            images = torch.from_numpy(rgb[np.column_stack((frames, goal[ids])).ravel()]).to(a.device)
            control = torch.from_numpy(cmd[frames]).to(a.device)
            with torch.autocast(a.device, dtype=torch.bfloat16, enabled=(a.device == "cuda")):
                raw = m.encoder(codec.pixels(images), interpolate_pos_encoding=True).last_hidden_state[:, 0]
                z = m.projector(raw).reshape(a.batch, 9, 192)
                codes = z[:, :8]
                forward, ln, gn, lm, gm = components(m, codes, z[:, 8], control, codec)
            torch.manual_seed(a.seed + step + 1_000_000)
            sig = reg(codes.float().transpose(0, 1))
            loss = (forward if Fwd else 0.0) + 0.1 * ln + 0.05 * gn + 0.015 * sig
            loss.backward()
            if step in (0, a.steps - 1):
                g = grad_norms(m)
                assert all(
                    np.isfinite(v) and (v > 0) == (n not in ["pred_proj", "predictor"] or bool(Fwd))
                    for n, v in g.items()
                ), g
                audits.append(dict(step=step + 1, gradients=g))
            grad = torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            if step in (0, a.steps - 1) or (step + 1) % 50 == 0:
                vals = [float(q.detach()) for q in (loss, forward, ln, gn, lm, gm, sig, grad)]
                assert np.isfinite(vals).all()
                row = dict(
                    step=step + 1,
                    lr=lr,
                    seconds=time.perf_counter() - start,
                    loss=vals[0],
                    forward=vals[1],
                    local=vals[2],
                    goal=vals[3],
                    local_mae=vals[4],
                    goal_mae=vals[5],
                    sigreg=vals[6],
                    gradient=vals[7],
                    memory_mib=torch.cuda.max_memory_reserved() / 2**20 if a.device == "cuda" else 0,
                )
                f.write(json.dumps(row) + "\n")
                f.flush()
                print("TRAIN", task, a.seed, a.group, row, flush=True)
    elapsed = time.perf_counter() - start
    torch.save({k: v.detach().cpu() for k, v in m.state_dict().items()}, folder / "weights.pt")
    del opt
    deploy = export(m, codec, folder, rgb, cmd, idx, goal)
    info = dict(
        **setup,
        apparatus=metadata(),
        export=deploy,
        seconds=elapsed,
        metrics=digest(folder / "metrics.jsonl"),
        weights=digest(folder / "weights.pt"),
        audits=audits,
    )
    write(folder / "fit.json", info)
    print("FIT", task, a.seed, a.group, elapsed, deploy, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("exp")
    p.add_argument("group", choices=["B", "D"])
    p.add_argument("seed", type=int)
    p.add_argument("--steps", type=int, default=1600)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--kind", choices=["relative", "absolute"], default="relative")
    p.add_argument("--lr", type=float, default=0.0005)
    p.add_argument("--cap", type=float, default=0.50)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    run(p.parse_args())
