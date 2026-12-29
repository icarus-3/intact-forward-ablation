"""Supplementary check for the effect of ridge shrinkage with identical features.
Each map uses the same train-only split and penalty as the cross-model mapping.
Only the primary condition is evaluated. No parameter updates or predictor.
"""

from __future__ import annotations
import argparse, hashlib, json, gc
import numpy as np
from check_push import (
    A8,
    CROSS,
    base,
    digest,
    write,
    read,
    as_sha,
    SEEDS,
    verify,
    SharedProtocol,
    check_sim,
    align_math,
)
from cases import save_npz
from metrics import OUT, stats, table


def make(seed, g):
    path = CROSS / str(seed) / "alignment"
    meta = read(path / "fit.json")
    assert digest(CROSS / "split.npz") == meta["split_sha256"]
    assert digest(path / "paired_z.npz") == meta["z_sha256"]
    with np.load(CROSS / "split.npz") as split:
        val = split["val"]
        assert not set(split["group"][~val]) & set(split["group"][val])
    with np.load(path / "paired_z.npz") as f:
        z = f[g]
    w, tau = align_math.fit(z[~val], z[~val])
    scores = align_math.score(z[val], z[val], w)
    return w, dict(
        tau=tau,
        fit=int((~val).sum()),
        train_validation=int(val.sum()),
        source=meta["z_sha256"],
        scores=scores,
    )


def run(seed):
    import torch
    import exchange, roll, views

    torch.cuda.set_per_process_memory_fraction(0.075, 0)
    assert not torch.backends.cuda.matmul.allow_tf32
    roll.load_case = views.restore
    for g in "BD":
        d = exchange.stage(seed) / (g + g + "_self")
        d.mkdir(exist_ok=True)
        w, info = make(seed, g)
        p = exchange.Pair(seed, g + g, False)
        p.mat = torch.tensor(w, device="cuda")
        config = dict(p.manifest, aligned=True, map_sha256=as_sha(w), experiment="self_ridge")
        del config["policy_sha256"]
        p.sha = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
        if (d / "policy.json").exists():
            assert read(d / "policy.json") == dict(config, policy_sha256=p.sha)
        save_npz(d / "matrix.npz", W=w)
        write(d / "fit.json", info)
        write(d / "policy.json", dict(config, policy_sha256=p.sha))
        roll.evaluate(p, d / "traces", "novel")
        p.unchanged()
        if p.taps["z_examples"]:
            write(d / "calls.json", dict(p.taps, trace_sha256=digest(d / "traces/novel.npz")))
        del p
        gc.collect()
        torch.cuda.empty_cache()


def replay(seed):
    import physics_audit

    physics_audit.RESULTS = CROSS / str(seed)
    for g in "BD":
        physics_audit.replay(g + g + "_self", "novel")


def check(seeds):
    cases, _ = verify.protocol(A8)
    r = []
    arrays = {k: [] for k in "BD"}
    for s in seeds:
        for g in "BD":
            d = CROSS / str(s) / (g + g + "_self")
            w, info = make(s, g)
            h = read(d / "fit.json")
            for k in info["scores"]:
                assert np.isclose(h["scores"][k], info["scores"][k], rtol=1e-6)
            assert info["source"] == h["source"] and np.isclose(h["tau"], info["tau"])
            with np.load(d / "matrix.npz") as f:
                matrix = f["W"]
                np.testing.assert_allclose(w, matrix, rtol=1e-4, atol=3e-6)
            spec = read(d / "policy.json")
            key = spec.pop("policy_sha256")
            assert key == hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
            native = read(CROSS / str(s) / (g + g + ".json"))
            del native["policy_sha256"]
            assert spec == dict(native, aligned=True, map_sha256=as_sha(matrix), experiment="self_ridge")
            hits, n = verify.trace(SharedProtocol(d.parent), d.name, "novel", cases, key)
            sim = check_sim(d, "novel", base=A8)
            call = read(d / "calls.json")
            assert call["trace_sha256"] == digest(d / "traces/novel.npz")
            assert call["z_examples"] == call["aligned_examples"] == n * 2
            assert (
                call["encoder"] == call["projector"] == read(d / "traces/novel.json")["counts"]["actor"] * 2
            )
            raw = base(s) / g
            assert read(raw / "traces/novel.json")["signatures"]["model_sha256"] == spec["actor_model"]
            with np.load(raw / "traces/novel.npz") as f:
                ref = f["first"]
            arrays[g].append((ref > 0, hits > 0))
            r.append(
                dict(
                    seed=s,
                    group=g,
                    n=len(ref),
                    native=int((ref > 0).sum()),
                    mapped=int((hits > 0).sum()),
                    blocks=n,
                    changed=int(((hits > 0) != (ref > 0)).sum()),
                    commands=sim["commands"],
                    max_error=sim["max_state_difference"],
                    r2=info["scores"]["r2"],
                    displacement=info["scores"]["displacement_skill"],
                )
            )
    result = {}
    for g, values in arrays.items():
        a, b = np.array(values).transpose(1, 0, 2)
        cmp = stats(dict(B=a, D=b), cases["novel"]["cluster"], seeds)
        result[g] = dict(native=cmp["rates"]["B"], mapped=cmp["rates"]["D"], effect=cmp["effects"]["D-B"])
    table("ridge_control.csv", r)
    write(OUT / "ridge_control.json", dict(seeds=seeds, source="novel", checks=r, results=result))
    print("Self ridge", [(g, x["effect"]["by_seed"]) for g, x in result.items()])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("operation", choices=["run", "replay", "check"])
    p.add_argument("seeds", type=int, nargs="*")
    a = p.parse_args()
    ss = a.seeds or SEEDS
    assert set(ss) <= set(SEEDS)
    if a.operation == "check":
        check(ss)
    else:
        for s in ss:
            (run if a.operation == "run" else replay)(s)
