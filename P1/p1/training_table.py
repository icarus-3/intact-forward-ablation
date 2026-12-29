"""Cross-check the replicated training contracts, apparatus and transfer boundary."""

import argparse, json
from pathlib import Path
import numpy as np
from check_push import P1, SEEDS, GROUPS, original, read, write, digest, N, STEPS
from metrics import OUT, table


def audit(allow_partial=False):
    sanity = read(P1 / "sanity/freeze_reference.json")
    assert sanity["source"] == digest(Path(__file__).with_name("frozen.py"))
    assert sanity["upstream_windows"] == 78
    start = set()
    for k, obj in sanity["controls"].items():
        assert obj["max_error"] < 1.0e-6
        start.add(obj["initial"])
        assert (
            obj["gradients"]["encoder"] == obj["gradients"]["predictor"] == obj["gradients"]["pred_proj"] == 0
        )
        assert (obj["gradients"]["projector"] > 0) == k.startswith("frozen_h")
    assert len(start) == 1
    runs = []
    init = {}
    schedule = {}
    erank = {}
    vision = []
    nofwd = {}
    pools = {}
    all_order = {}
    for s in SEEDS:
        for g, bits in GROUPS.items():
            folder = original(s, g) / "train"
            if allow_partial and not (folder / "training.json").is_file():
                continue
            meta = read(folder / "training.json")
            first = read(folder / "audit_1.json")
            setup = read(folder / "effective_model.json")
            sequence = tuple(meta[k] for k in ["order_sha256", "train_sha256"])
            assert all_order.setdefault(s, sequence) == sequence
            assert init.setdefault(s, first["parameters_sha256"]) == first["parameters_sha256"]
            assert setup["parameters"] == 8961346
            if not bits[0]:
                assert (
                    nofwd.setdefault(s, meta["predictor_parameters_sha256"])
                    == meta["predictor_parameters_sha256"]
                )
            erank[str(s) + g] = {"h": meta["h_effective_rank"], "z": meta["z_effective_rank"]}
            runs.append(
                dict(
                    seed=s,
                    group=g,
                    mode="joint",
                    forward=bits[0],
                    local=bits[1],
                    sadl=bits[2],
                    windows=N,
                    steps=STEPS,
                    training_device=first["device"],
                    initial=init[s],
                    duration_s=meta["seconds"],
                    h_rank=meta["h_effective_rank"],
                    z_rank=meta["z_effective_rank"],
                    samples_s=meta["windows_per_second"],
                    memory_gib=meta["peak_gib"],
                    goal_mae_begin=meta["goal_mae_begin"],
                    goal_mae_end=meta["goal_mae_end"],
                    order=sequence[0],
                    train=sequence[1],
                    weights=meta["model_sha256"],
                )
            )
        for g in "BD":
            for mode in ("frozen", "frozen_h"):
                folder = P1 / mode / str(s) / g / "train"
                if allow_partial and not (folder / "frozen.json").is_file():
                    continue
                vf = read(folder / "features.json")
                fit = read(folder / "frozen.json")
                assert fit["source_code_sha256"] == sanity["source"]
                r = fit["actor_init_sha256"]
                assert pools.setdefault(s, r) == r
                if s == 3072:
                    assert r in start
                    for k, v in sanity["window_order"].items():
                        assert fit[k] == v
                assert schedule.setdefault(s, fit["effective_order_sha256"]) == fit["effective_order_sha256"]
                assert (fit["order_sha256"], fit["train_sha256"]) == all_order[s]
                errors = [e["z_error"] for e in vf["checks"]]
                assert len(errors) > 40 and np.isfinite(errors).all() and max(errors) < 0.25
                assert vf["shape"] == [2097164, 192] and vf["autocast"] == "bf16" and vf["device"] == "cpu"
                if mode == "frozen":
                    vision.append(
                        dict(
                            seed=s,
                            group=g,
                            elapsed=vf["seconds"],
                            frames=vf["frames"],
                            mean_drift=float(np.mean(errors)),
                            max_drift=max(errors),
                            checks=len(errors),
                            frames_checked=sum(row["n"] for row in vf["checks"]),
                            digest=vf["sha256"],
                        )
                    )
                rows = [json.loads(x) for x in (folder / "metrics.jsonl").read_text().splitlines()]
                runs.append(
                    dict(
                        seed=s,
                        group=g,
                        mode=mode,
                        forward=0,
                        local=1,
                        sadl=0,
                        windows=N,
                        steps=STEPS,
                        training_device="RTX 4070 Ti SUPER",
                        initial=r,
                        duration_s=fit["seconds"],
                        samples_s=(N / fit["seconds"]),
                        memory_gib=fit["peak_gpu_mib"] / 1024,
                        goal_mae_begin=float(np.mean([k["goal_mae"] for k in rows[:10]])),
                        goal_mae_end=float(np.mean([k["goal_mae"] for k in rows[-10:]])),
                        order=fit["order_sha256"],
                        train=fit["train_sha256"],
                        weights=fit["model_sha256"],
                    )
                )
    for d in (all_order, init, pools, schedule):
        assert len(set(d.values())) == len(d)
    assert len(set(v["weights"] for v in runs)) == len(runs)
    if not allow_partial:
        assert len(runs) == 36 and len(vision) == 6 and len(init) == len(nofwd) == len(pools) == len(SEEDS)
    info = dict(
        training=runs,
        cache=vision,
        raw_window_equivalence=sanity["upstream_windows"],
        max_nll_error=max(e["max_error"] for e in sanity["controls"].values()),
        rank=erank,
        distinct_joint_init=len(init),
        distinct_actor_init=len(pools),
        distinct_orders=len(all_order),
    )
    table("training.csv", runs)
    table("cache.csv", vision)
    write(OUT / "training.json", info)
    print(
        "Verified",
        len(runs),
        "training records,",
        len(vision),
        "frozen sources,",
        len(init),
        "distinct initializations",
    )
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--partial", action="store_true")
    audit(p.parse_args().partial)
