"""One supplementary pair of full-precision ViT feature banks.
The fit function below is checked against frozen.fit in precision_check.py.
Changes are restricted to the immutable cache path, output path and metadata check.
"""

import argparse
import gc
from pathlib import Path
import time
import shutil
import json
import torch
import numpy as np
import frozen_cache as cache
from frozen import (
    N,
    STEPS,
    ROOT,
    NFRAMES,
    NAMES,
    read,
    write,
    digest,
    orig,
    cache_path,
    subhash,
    learning_rate,
    build,
    conf,
    Windows,
    actor_losses,
    blocked,
    audit_gradients,
)

P1 = ROOT / "results/p1/sanity/precision"
cache.CACHE = ROOT / ".cache/p1/cls-fp32"


def fit(seed, group, mode, smoke=0, device="cuda"):
    from module import SIGReg

    if device == "cuda":
        # Re-learning the projector also differentiates SIGReg. The primary arm only needs
        # the original, smaller allowance. Both arms leave the joint training job intact.
        torch.cuda.set_per_process_memory_fraction(0.11 if mode == "frozen_h" else 0.084, 0)
        torch.cuda.reset_peak_memory_stats()
    assert device == "cuda" or smoke
    src = orig(seed, group)
    dst = P1 / mode / str(seed) / group if not smoke else ROOT / "smoke/p1" / mode / str(seed) / group
    tr = dst / "train"
    tr.mkdir(parents=True, exist_ok=True)
    done = tr / "frozen.json"
    if done.exists() and not smoke:
        assert read(done)["model_sha256"] == digest(dst / "model/weights_epoch_1.pt")
        print("Verified refit", seed, group, mode, flush=True)
        return
    windows = Windows(seed, read(src / "action_stats.json"), "cpu")
    if not smoke:
        path, meta = cache_path(seed, group)
        assert meta and meta["frames"] == NFRAMES and meta["autocast"] == "float32"
        h = np.load(path, mmap_mode="r")
        write(tr / "features.json", meta)
    else:
        h = np.random.default_rng(seed).normal(size=(20001, 192)).astype("float32")
    m, setup = build(seed, group, mode, device)
    if not smoke:
        assert setup["original"]["encoder"] == meta["encoder_sha256"]
        assert setup["original"]["projector"] == meta["projector_sha256"]
    m.predictor.register_forward_pre_hook(blocked)
    m.pred_proj.register_forward_pre_hook(blocked)

    def ensure_actor(module, args, kwargs):
        if kwargs.get("actor") is not True:
            raise RuntimeError("Shared predictor path disallowed")

    m.shared_core.register_forward_pre_hook(ensure_actor, with_kwargs=True)
    assert not m.encoder.training and m.projector.training == (mode == "frozen_h")
    train = [p for p in m.parameters() if p.requires_grad]
    config = conf("B", 5)
    optim = torch.optim.AdamW(
        train, lr=config["lr"], weight_decay=config["weight_decay"], fused=(device == "cuda")
    )
    regularizer = SIGReg(knots=17, num_proj=1024).to(device)
    t = time.perf_counter()
    rows = []
    checks = []
    steps = smoke or STEPS
    print(
        "TRAIN",
        mode,
        seed,
        group,
        "parameters",
        setup["parameters"],
        "fresh",
        setup["actor_init_sha256"],
        flush=True,
    )
    # The cached array is mapped on CPU. The card only needs the current batch of
    # 256 x 8 x 192 features, leaving room for the independent end-to-end runs.
    with (tr / "metrics.jsonl").open("w") as log:
        for step in range(steps):
            lr = learning_rate(config, step, STEPS)
            optim.param_groups[0]["lr"] = lr
            frames, action, prev = windows.step(step)
            idx = frames.numpy()
            hfeat = torch.from_numpy(h[idx % len(h) if smoke else idx]).to(device)
            action, prev = action.to(device), prev.to(device)
            optim.zero_grad(set_to_none=True)
            # Evaluation-mode projector with immutable BN statistics for the primary arm.
            z = m.projector(hfeat.flatten(0, 1)).reshape_as(hfeat)
            assert z.requires_grad == (mode == "frozen_h")
            with torch.autocast(device, dtype=torch.bfloat16, enabled=(device == "cuda")):
                task, metrics = actor_losses(m, z, action, prev)
            # Under frozen z this term is constant wrt all trainable weights.
            # Under frozen h it also regularizes the new visual projector.
            torch.manual_seed(seed + 1_000_000 + step)
            reg = regularizer(z.float().transpose(0, 1))
            loss = task + 0.015 * reg
            loss.backward()
            if step in (0, steps - 1):
                checks.append(dict(step=step + 1, gradients=audit_gradients(m, setup)))
            grad = torch.nn.utils.clip_grad_norm_(train, config["grad_clip"])
            optim.step()
            if step in (0, steps - 1) or (step + 1) % 50 == 0:
                stats = [float(q.detach()) for q in (loss, task, reg, grad, *metrics)]
                assert np.isfinite(stats).all()
                rec = dict(
                    step=step + 1,
                    lr=lr,
                    loss=stats[0],
                    task=stats[1],
                    sigreg=stats[2],
                    gradient=stats[3],
                    local_nll=stats[4],
                    goal_nll=stats[5],
                    local_mae=stats[6],
                    goal_mae=stats[7],
                    seconds=time.perf_counter() - t,
                    seen=min((step + 1) * 256, N),
                )
                rows.append(rec)
                log.write(json.dumps(rec) + "\n")
                log.flush()
                if step in (0, steps - 1) or (step + 1) % 500 == 0:
                    print(
                        "ACTOR",
                        mode,
                        seed,
                        group,
                        step + 1,
                        round(stats[7], 5),
                        round(rec["seconds"], 2),
                        round(torch.cuda.max_memory_reserved() / 2**20) if device == "cuda" else 0,
                        flush=True,
                    )
    elapsed = time.perf_counter() - t
    state = {k: v.detach().cpu() for k, v in m.state_dict().items()}
    assert all(torch.isfinite(v).all() for v in state.values())
    final = {k: subhash(state, [k]) for k in NAMES}
    for k in NAMES:
        assert (final[k] != setup["initial"][k]) == (k in setup["trainable"]), k
    model = dst / "model"
    model.mkdir(parents=True, exist_ok=True)
    for file in ["config.yaml", "config.json", "action_stats.json", "eval_scaler.json"]:
        shutil.copyfile(src / file, model / file)
    torch.save(state, model / "weights_epoch_1.pt")
    result = dict(
        **setup,
        **windows.meta,
        steps=steps,
        seconds=elapsed,
        final=final,
        loss=dict(local=0.1, goal=0.05, forward=0.0, sigreg=0.015, sadl=0.0),
        seen=rows[-1]["seen"],
        checks=checks,
        source_code_sha256=digest(Path(__file__)),
        model_sha256=digest(model / "weights_epoch_1.pt"),
        metrics_sha256=digest(tr / "metrics.jsonl"),
        evaluation_heads_reset=True,
        history="raw_zero_then_zscore",
        smoke=bool(smoke),
        peak_gpu_mib=torch.cuda.max_memory_reserved() / 2**20 if device == "cuda" else None,
    )
    if not smoke:
        assert result["seen"] == N
        other = dst.parent / ("D" if group == "B" else "B") / "train/frozen.json"
        if other.exists():
            ref = read(other)
            for k in [
                "actor_seed",
                "actor_init_sha256",
                "trainable",
                "copied",
                "effective_order_sha256",
                "steps",
                "parameters",
                "loss",
            ]:
                assert ref[k] == result[k], k
            for k in result["trainable"]:
                assert ref["initial"][k] == result["initial"][k]
    write(done, result)
    print("REFIT COMPLETE", mode, seed, group, result["model_sha256"], flush=True)
    del m
    gc.collect()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["cache", "fit", "check", "score", "replay"])
    parser.add_argument("g", choices=["B", "D"])
    args = parser.parse_args()
    s, g = 3072, args.g
    mode = "frozen"
    if args.phase == "cache":
        torch.cuda.set_per_process_memory_fraction(0.070, 0)
        assert not torch.backends.cuda.matmul.allow_tf32
        torch.cuda.reset_peak_memory_stats()
        cache.extract(s, g, 100, "cuda", False, 1200, 0)
        print("CUDA peak per bank", torch.cuda.max_memory_reserved() / 2**20, flush=True)
    elif args.phase == "check":
        import cache_review

        (P1 / "sanity").mkdir(parents=True, exist_ok=True)
        cache_review.P1 = P1
        cache_review.run(s, g)
    elif args.phase == "fit":
        fit(s, g, mode)
    else:
        import assess

        assess.P1 = P1
        if args.phase == "score":
            assess.run(s, g, ["novel"], mode)
        else:
            assess.replay(s, g, ["novel"], mode)


if __name__ == "__main__":
    main()
