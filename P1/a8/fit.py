"""Fit one factorial cell. Patch the verified loss and its logger in memory. Keep the original repo intact."""

import argparse
import hashlib
import sys
from design import ROOT, TRAIN, GROUPS, BASE, HELD, ENGINE, conf, digest, read, write


def launch(args):
    import numpy as np
    import torch

    src = ROOT / "SADL/src"
    sys.path.insert(0, str(src))
    import train_mixed as tm
    import engine
    from omegaconf import OmegaConf

    assert digest(src / "engine.py") == ENGINE
    assert (
        digest(src / "train_mixed.py") == "f1c6b57c4a43997d539b37570b63827d3dac5543eadeaeb421f0909543d1497e"
    )
    folder = TRAIN / args.group
    data = ROOT / "grouped/train.h5"
    c = conf(args.group, args.workers)
    if args.check:
        folder = ROOT / "smoke" / ("gate-" + args.group + "-" + args.mode)
        data = ROOT / "smoke/datasets/pusht_expert_train.h5"
        c.update(train_fraction=0.9, log_every=1)
    else:
        assert digest(ROOT / "grouped/episodes.json") == digest(ROOT / "evidence/episodes.json")
        assert digest(ROOT / "grouped/episode_groups.npy") == digest(ROOT / "evidence/episode_groups.npy")
    folder.mkdir(parents=True, exist_ok=True)
    c["a8_memory"] = args.mode
    assert c["epochs"] == 1 and c["global_batch"] == 256 and c["sigreg_weight"] == 0.015
    files = {
        "matrix.json": {BASE: c},
        "manifest.json": {
            "pusht": {"train": str(data.resolve(strict=True)), "evaluation": str(data.resolve())}
        },
    }
    for name, value in files.items():
        file = folder / name
        if file.exists():
            assert read(file) == value, file
        else:
            write(file, value)
    if (folder / "COMPLETE.json").exists():
        print("Already complete", args.group)
        return
    if args.mode == "retain":
        from memory_mode import retain

        retain()
    old_configure = tm.configure

    def configure(*inputs):
        cfgs, ds, meta, models = old_configure(*inputs)
        cfg = cfgs[0]
        assert (cfg.loss.forward_weight, cfg.loss.intent.local_weight, cfg.loss.intent.goal_weight) == (
            1.0,
            0.1,
            0.05,
        )
        cfg.loss.forward_weight = 1.0 * c["a8_forward"]
        cfg.loss.intent.local_weight = 0.1 * c["a8_local"]
        OmegaConf.save(cfg, folder / "pusht_resolved.yaml", resolve=True)
        return cfgs, ds, meta, models

    tm.configure = configure

    # Keep identical diagnostics, batch normalization populations and RNG draws in all groups.
    # Branches without a loss coefficient are excluded from backprop, not merely logged as zero.
    source = (src / "engine.py").read_text()
    old = "loss = pred + cfg.loss.intent.local_weight * local_nll + cfg.loss.intent.goal_weight * goal_nll"
    new = """if self._audit_next:
            self._audit_parts = (pred, local_nll, goal_nll)
            for t in self._audit_parts:
                t.retain_grad()
        loss = ((pred if cfg.loss.forward_weight else 0.)
                + (cfg.loss.intent.local_weight * local_nll if cfg.loss.intent.local_weight else 0.)
                + cfg.loss.intent.goal_weight * goal_nll)"""
    log = "sum(values[0] + model.cfgs[i].loss.intent.local_weight * values[1]"
    fixed = "sum(model.cfgs[i].loss.forward_weight * values[0] + model.cfgs[i].loss.intent.local_weight * values[1]"
    assert source.count(old) == source.count(log) == 1
    source = source.replace(old, new).replace(log, fixed)
    # Log the actual scalar used for backward before its separate diagnostic reconstruction.
    needle = "diagnostics['task_loss'] = data_loss"
    assert source.count(needle) == 1
    source = source.replace(needle, "diagnostics['loss_backprop'] = loss.detach()\n    " + needle)
    exec(compile(source, "a8_verified_engine", "exec"), engine.__dict__)
    tm.MixedModel = engine.MixedModel
    tm.MixedModel._audit_next = True

    def audited(model, batches, step, *, log_spectrum):
        audit = model._audit_next
        target = model.models[0]
        if audit:
            # Hash the actual initialized parameters, before the first optimizer step.
            info = hashlib.sha256()
            for k, v in target.named_parameters():
                info.update(k.encode())
                info.update(v.detach().cpu().contiguous().numpy().tobytes())
            if not args.check:
                rec = read(HELD / "training.json")
                assert digest(folder / "global_order.npy") == rec["order_sha256"]
                assert digest(folder / "splits/pusht_train.npy") == rec["train_sha256"]
            assert model.regularizer.output_weight == 0.015
            assert model.regularizer.bridge_weight == c["sadl_weight"]
        metrics = engine.backward_step(model, batches, step, log_spectrum=log_spectrum)
        if audit:
            weights = []
            for term in model._audit_parts:
                actual = torch.zeros_like(term) if term.grad is None else term.grad
                scaled = actual * len(term)
                assert (scaled == scaled[0]).all()
                weights.append(float(scaled[0]))
            np.testing.assert_allclose(
                weights, [c["a8_forward"], 0.1 * c["a8_local"], 0.05], atol=1e-7, rtol=0
            )

            def grad_norm(module):
                return float(
                    sum((t.grad.float() ** 2).sum() for t in module.parameters() if t.grad is not None) ** 0.5
                )

            norms = {
                name: grad_norm(getattr(target, name))
                for name in (
                    "predictor",
                    "pred_proj",
                    "intent_actor",
                    "shared_core",
                    "encoder",
                    "projector",
                    "action_encoder",
                )
            }
            assert all(
                (v > 0) == (k not in ["predictor", "pred_proj"] or bool(c["a8_forward"]))
                for k, v in norms.items()
            )
            result = dict(
                group=args.group,
                step=step + 1,
                parameters_sha256=info.hexdigest(),
                gradient_coefficients=weights,
                gradient_norms=norms,
                sigreg=model.regularizer.output_weight,
                sadl=model.regularizer.bridge_weight,
                engine_sha256=ENGINE,
                adapted_sha256=hashlib.sha256(source.encode()).hexdigest(),
                device=torch.cuda.get_device_name(0),
            )
            write(folder / f"audit_{step + 1}.json", result)
            print("Verified active losses and gradients", result, flush=True)
            model._audit_next = False
            del model._audit_parts
        return metrics

    tm.backward_step = audited
    tm.run(
        argparse.Namespace(
            matrix=folder / "matrix.json",
            cell=BASE,
            datasets=folder / "manifest.json",
            output=folder,
            resume=(folder / "last.ckpt").is_file(),
            restart_unstarted=True,
            temporal_causal_bn=False,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("group", choices=GROUPS)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--workers", type=int, default=9)
    parser.add_argument("--mode", choices=("retain", "original"), default="retain")
    launch(parser.parse_args())
