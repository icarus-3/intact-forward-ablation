"""Paired precision sensitivity. Revalidate weights, train-only banks, paired actions and full physics traces."""

from __future__ import annotations
import argparse
import ast
from pathlib import Path
import numpy as np
import check_push as cp
from check_push import A8, P1, CROSS, digest, read, write, verify, check_sim, SharedProtocol
from cache_review import score
from metrics import stats, table, OUT, SOURCES

HERE = Path(__file__).resolve().parent
EXTRA = P1 / "sanity/precision"


def code_check():
    def body(src):
        t = ast.parse(src)
        return ast.dump(next(n for n in t.body if isinstance(n, ast.FunctionDef) and n.name == "fit"))

    primary = HERE / "frozen.py"
    replica = HERE / "precision_fit.py"
    assert digest(primary) == "968d0a51069c4b902371f0008d033fd1b7761cfbf570026e355675e859a55b77"
    src = primary.read_text()
    assert src.count('meta["autocast"] == "bf16"') == 1
    assert body(src.replace('meta["autocast"] == "bf16"', 'meta["autocast"] == "float32"')) == body(
        replica.read_text()
    )


def energy(base, g, data, seed):
    q = base / f"sanity/cache_{seed}{g}.npz"
    r = read(q.with_suffix(".json"))
    assert r["source_cache"] == data["sha256"] and r["energies"] == digest(q)
    assert r["model"] == data["model_sha256"] and r["sample_size"] == 67468
    assert r["split"] == digest(CROSS / "split.npz")
    z = CROSS / str(seed) / "alignment/paired_z.npz"
    assert r["z"] == digest(z)
    with np.load(q) as f, np.load(z) as target:
        assert all(a.shape == (16867,) for a in f.values())
        x = target[g].astype("float64").reshape(16867, 4, 192)
        for name, u in [("z", x), ("diff", np.diff(x, axis=1))]:
            np.testing.assert_allclose(np.sum(u * u, axis=(1, 2)), f[name + "_scale"], rtol=1e-8)
        out = score(f)
        for k, v in out.items():
            assert np.isclose(r[k], v)
    return out


def one(root, g, source, cases, seed):
    test = root / "frozen" / str(seed) / g
    old = cp.P1
    try:
        cp.P1 = root
        metadata = cp.check_frozen(seed, g, "frozen", source)
    finally:
        cp.P1 = old
    bank = read(test / "train/features.json")
    bank_type, hardware = ("bf16", "cpu") if root == P1 else ("float32", "cuda")
    assert (bank["autocast"], bank["device"]) == (bank_type, hardware)
    assert bank["extractor"] == digest(HERE / "frozen_cache.py")
    assert metadata["source_code_sha256"] == digest(
        HERE / ("frozen.py" if root == P1 else "precision_fit.py")
    )
    if root == EXTRA:
        assert bank["batch"] == 100 and bank["shape"] == [2097164, 192]
        assert len(bank["checks"]) >= 80 and max(t["z_error"] for t in bank["checks"]) < 1e-4
    errors = energy(root, g, bank, seed)
    trace = read(test / "traces/novel.json")
    assert "4070" in trace["device"] and trace["deployed_parameters"] == 8131522
    first, blocks = verify.trace(SharedProtocol(test.parent), g, "novel", cases, metadata["model_sha256"])
    phys = check_sim(test, "novel", base=A8)
    assert phys["max_state_difference"] == 0 and len(first) == 1818
    x = dict(
        seed=seed,
        group=g,
        bank=bank_type,
        device=hardware,
        training_frames=bank["frames"],
        **errors,
        trials=len(first),
        hits=int(np.sum(first > 0)),
        blocks=blocks,
        actions=phys["commands"],
        replay_error=phys["max_state_difference"],
        model=metadata["model_sha256"],
        feature_hash=bank["sha256"],
        actor_init=metadata["actor_init_sha256"],
    )
    return metadata, first, x


def run(seeds):
    code_check()
    cases, _ = verify.protocol(A8)
    root = cases[SOURCES["novel"][0]]
    records = []
    cells = {}
    original_cells = {}
    for seed in seeds:
        initial = None
        for g in "BD":
            original, _ = cp.train(seed, g)
            joint, _ = verify.trace(
                SharedProtocol(cp.base(seed)), g, "novel", cases, original["model_sha256"]
            )
            original_cells.setdefault(g, []).append(joint > 0)
            a, u, p = one(P1, g, original, cases, seed)
            b, v, q = one(EXTRA, g, original, cases, seed)
            for key in [
                "seed",
                "group",
                "mode",
                "actor_seed",
                "actor_init_sha256",
                "initial",
                "original",
                "source_sha256",
                "steps",
                "parameters",
                "train_sha256",
                "order_sha256",
                "effective_order_sha256",
                "starts_sha256",
                "loss",
                "copied",
                "trainable",
            ]:
                assert a[key] == b[key], key
            if initial is None:
                initial = a["actor_init_sha256"]
            assert initial == b["actor_init_sha256"]
            assert p["feature_hash"] != q["feature_hash"]
            cells.setdefault(g, []).append(u > 0)
            cells.setdefault("frozen_" + g, []).append(v > 0)
            records += [p, q]
    r = stats({k: np.stack(v) for k, v in cells.items()}, root["cluster"], seeds)
    x = r["effects"]
    # Use identical scene draws for the FP32 vs. original joint-training gap.
    joint_cells = cells | original_cells
    high = stats({k: np.stack(v) for k, v in joint_cells.items()}, root["cluster"], seeds)
    assert np.isclose(high["effects"]["frozen_D-B"]["mean"], x["frozen_D-B"]["mean"])
    result = dict(
        seeds=seeds,
        rates=r["rates"],
        n=r["n"],
        groups=r["clusters"],
        records=records,
        original=x["D-B"],
        fp32=x["frozen_D-B"],
        difference=x["frozen_change"],
        B_change=x["frozen_B-native"],
        D_change=x["frozen_D-native"],
        joint=high["effects"]["D-B"],
        fp32_minus_joint=high["effects"]["frozen_change"],
    )
    assert r["n"] == 1818 and r["clusters"] == 18
    table("precision_pair.csv", records)
    write(OUT / "precision_pair.json", result)
    print(
        "Feature precision check",
        [(q["seed"], q["group"], q["bank"], round(q["z_relative_l2"], 7), q["hits"]) for q in records],
    )
    print(
        "FP32 vs BF16 frozen gaps",
        [
            (k, [round(result[k][v], 3) for v in ("mean", "lo", "hi")])
            for k in ("original", "fp32", "difference")
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=cp.SEEDS)
    args = parser.parse_args()
    assert args.seeds == cp.SEEDS[: len(args.seeds)]
    run(args.seeds)
