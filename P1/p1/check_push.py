"""Offline checks of the scientific records, requiring only NumPy.
A --partial invocation checks every finished condition in a running replication.
"""

import argparse
import json
import hashlib
import io
import sys
import math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "a8"))
from design import read, write, digest, STEPS, N, ENGINE, conf, GROUPS
from cases import as_sha
from physics_audit import check as check_sim
import verify
import align_math

A8 = ROOT / "results/a8"
P1 = ROOT / "results/p1"
CROSS = P1 / "transfer"
SEEDS = [3072, 3073, 3074]
SIX = ["novel", "cold", "standard", "short", "elbow", "far"]
ACT = ["action_encoder", "shared_core", "intent_actor"]
ENC = ["encoder", "projector"]


def base(seed):
    return P1 / "baseline" / str(seed) if seed == 3072 else P1 / str(seed)


def original(seed, group):
    return (A8 if seed == 3072 else base(seed)) / group


def raw_hash(arr):
    b = io.BytesIO()
    np.save(b, arr)
    return hashlib.sha256(b.getvalue()).hexdigest()


class SharedProtocol:
    def __init__(self, path):
        self.path = path

    def __truediv__(self, part):
        return (A8 if str(part).split("/")[0] == "protocol" else self.path) / part


def train(seed, g):
    folder = original(seed, g)
    if seed == 3072:
        return verify.training(A8, g)
    f, l, s = GROUPS[g]
    model = folder / "model"
    tr = folder / "train"
    c = read(tr / "contract.json")
    assert c == dict(conf(g, 5), a8_memory="original", seed=seed, id=f"INTACT_PUSHT_S{seed}")
    m = read(tr / "training.json")
    audit = read(tr / "audit_1.json")
    assert audit["engine_sha256"] == ENGINE and audit["step"] == 1 and audit["group"] == g
    assert audit["sadl"] == s * 0.01 and audit["sigreg"] == 0.015
    np.testing.assert_allclose(audit["gradient_coefficients"], [f, l * 0.1, 0.05], atol=1e-7, rtol=0)
    for k, v in audit["gradient_norms"].items():
        assert (v > 0) == (k not in ("pred_proj", "predictor") or bool(f))
    actual = read(tr / "effective_model.json")
    assert actual["actual_sadl_weight"] == 0.01 * s and actual["actual_sigreg_weight"] == 0.015
    assert actual["parameters"] == m["parameters"] == 8961346
    assert actual["frames"] == 8 and actual["frameskip"] == 5 and actual["history"] == 3
    assert actual["execution"]["encoder"]["replay"] == "attention"
    assert m["seed"] == seed and m["group"] == g
    cfg = read(tr / "loss.json")
    assert [
        cfg["forward_weight"],
        cfg["intent"]["local_weight"],
        cfg["intent"]["goal_weight"],
        cfg["sigreg"]["weight"],
    ] == [f, 0.1 * l, 0.05, 0.015]
    assert m["metrics_sha256"] == digest(tr / "metrics.jsonl") and m["model_sha256"] == digest(
        model / "weights_epoch_1.pt"
    )
    assert read(model / "eval_scaler.json") == read(A8 / "protocol/scaler.json")
    assert read(model / "config.json") == read(A8 / "B/model/config.json")
    assert read(model / "action_stats.json") == read(A8 / "B/model/action_stats.json")
    assert all(digest(ROOT / "a8" / k) == v for k, v in m["software"].items())
    expected = read(tr / "expected.json")
    order = np.random.default_rng(seed).permutation(N)
    assert m["order_sha256"] == expected["order_sha256"] == raw_hash(order)
    assert m["train_sha256"] == expected["train_sha256"] and expected["seed"] == seed
    done = read(tr / "COMPLETE.json")
    limit = read(tr / "budget.json")
    assert done["cell"] == f"INTACT_PUSHT_S{seed}"
    assert done["optimizer_steps"] == limit["optimizer_steps"] == STEPS == 5623
    assert done["total_windows"] == limit["total_windows"] == limit["unique_train_windows"] == N == 1439351
    assert limit["warmup_steps"] == 56 and limit["terminal_schedule_lr"] == 0
    first = read(tr / "first_batch_rank0.json")[0]
    j = m["batch_record_position"]
    assert first["sample_ids"] == order[j : j + 256].tolist() and first["task_ids"] == [0] * 256
    rows = [json.loads(x) for x in (tr / "metrics.jsonl").read_text().splitlines()]
    assert [x["step"] for x in rows] == [1] + list(range(50, STEPS, 50)) + [STEPS]
    for r in rows:
        step = r["step"]
        assert r["task_windows"] == [min(N, 256 * step)] and r["steps"] == STEPS
        assert (
            r["task_counts"]
            == r["regularizer_min_group_windows"]
            == r["regularizer_max_group_windows"]
            == min(256, N - 256 * (step - 1))
        )
        assert all(math.isfinite(x) for x in r.values() if isinstance(x, (int, float)))
        pred, local, goal, lmae, gmae = r["task_metrics"]["pusht"]
        target = f * pred + 0.1 * l * local + 0.05 * goal
        bridge = 0.01 * s * r["capacity_gap"] ** 2
        assert np.isfinite([lmae, gmae, target, bridge]).all()
        total = target + bridge + 0.015 * r["sigreg_loss"]
        np.testing.assert_allclose(
            [r["task_loss"], r["rvp_loss"], r["loss_backprop"], r["loss"]],
            [target, bridge, total, total],
            rtol=0,
            atol=3e-6,
        )
        assert abs(r["lr"] - lr(step - 1)) < 1e-12
    return m, audit


def lr(i):
    return 0.0005 * i / 56 if i < 56 else 0.00025 * (1 + math.cos(math.pi * (i - 56) / (STEPS - 56)))


def check_frozen(seed, g, mode, src):
    folder = P1 / mode / str(seed) / g
    tr = folder / "train"
    z = read(tr / "features.json")
    r = read(tr / "frozen.json")
    assert (
        r["group"] == z["group"] == g and r["seed"] == z["seed"] == seed and r["actor_seed"] == seed + 10000
    )
    assert r["mode"] == mode and not r["smoke"]
    assert not any(z["control_calls"].values()) and z["frames"] == 2097164
    assert z["episodes_sha256"] == digest(A8 / "protocol/episodes.json")
    assert r["source_sha256"] == z["model_sha256"] == src["model_sha256"]
    assert r["steps"] == 5623 and r["seen"] == N
    assert r["loss"] == dict(local=0.1, goal=0.05, forward=0.0, sigreg=0.015, sadl=0.0)
    assert r["order_sha256"] == src["order_sha256"] and r["train_sha256"] == src["train_sha256"]
    assert r["trainable"] == (ACT if mode == "frozen" else ACT + ["projector"])
    assert r["copied"] == (ENC if mode == "frozen" else ["encoder"])
    assert r["model_sha256"] == digest(folder / "model/weights_epoch_1.pt")
    assert r["metrics_sha256"] == digest(tr / "metrics.jsonl")
    assert (
        r["initial"]["encoder"] == z["encoder_sha256"] and r["original"]["projector"] == z["projector_sha256"]
    )
    for k, v in r["initial"].items():
        assert (v != r["final"][k]) == (k in r["trainable"]), k
        assert (v == r["original"][k]) == (k in r["copied"]), k
        for check in r["checks"]:
            assert (check["gradients"][k] > 0) == (k in r["trainable"])
    assert [x["step"] for x in r["checks"]] == [1, STEPS]
    rows = [json.loads(x) for x in (tr / "metrics.jsonl").read_text().splitlines()]
    assert [x["step"] for x in rows] == [1] + list(range(50, STEPS, 50)) + [STEPS]
    for x in rows:
        assert np.isfinite(list(x.values())).all()
        assert abs(x["lr"] - lr(x["step"] - 1)) < 1e-12 and x["seen"] == min(N, x["step"] * 256)
        assert abs(x["loss"] - (0.1 * x["local_nll"] + 0.05 * x["goal_nll"] + 0.015 * x["sigreg"])) < 2e-6
    return r


def matched_split():
    m = read(CROSS / "split.json")
    p = A8 / "protocol"
    assert digest(CROSS / "split.npz") == m["split_sha256"]
    assert digest(p / "episodes.json") == m["partition_sha256"]
    split = dict(np.load(CROSS / "split.npz", allow_pickle=False))
    parts = read(p / "episodes.json")["splits"]
    tr = np.array(parts["train"])
    te = np.array(parts["test"])
    groups = np.load(p / "episode_groups.npy")
    lens = np.load(p / "episode_lengths.npy")[tr].astype("int64")
    r = np.random.default_rng(48570)
    validation = np.sort(r.permutation(np.unique(groups[tr]))[:17])
    times = np.vstack([np.sort(r.choice(n, 4, replace=False)) for n in lens])
    offset = lens.cumsum() - lens
    np.testing.assert_array_equal(split["episode"], np.repeat(tr, 4))
    np.testing.assert_array_equal(split["within"], times.ravel())
    np.testing.assert_array_equal(split["index"], (times + offset[:, None]).ravel())
    np.testing.assert_array_equal(split["group"], groups[split["episode"]])
    np.testing.assert_array_equal(split["val"], np.isin(split["group"], validation))
    assert (np.diff(split["index"]) > 0).all()
    assert not set(groups[te]) & set(split["group"])
    assert split["val"].sum() == 6868 and (~split["val"]).sum() == 60600
    return split


def alignment(seed, meta, split):
    path = CROSS / str(seed) / "alignment"
    f = read(path / "fit.json")
    assert f["split_sha256"] == digest(CROSS / "split.npz")
    assert not f["intercept"] and not f["labels_used"] and f["seed"] == seed
    assert f["fit"] == 60600 and f["validation"] == 6868
    assert f["models"] == {k: meta[k]["model_sha256"] for k in "BD"}
    assert f["z_sha256"] == digest(path / "paired_z.npz") and f["map_sha256"] == digest(path / "maps.npz")
    z = dict(np.load(path / "paired_z.npz"))
    matrices = dict(np.load(path / "maps.npz"))
    recomputed, checks = align_math.build(z, split)
    for key, w in matrices.items():
        np.testing.assert_allclose(w, recomputed[key], atol=1e-6, rtol=1e-6)
        for name, x in checks[key].items():
            np.testing.assert_allclose(x, f["checks"][key][name], rtol=1e-6, atol=1e-7)
    return matrices


def exchange(seed, pair, meta, maps):
    p = CROSS / str(seed)
    native = {k: read(p / (k + k + ".json")) for k in "BD"}
    vis, act = pair[:2]
    for g, info in native.items():
        assert (
            info["actor_model"] == info["encoder_model"] == meta[g]["model_sha256"] == info["policy_sha256"]
        )
        assert info["pair"] == g + g and not info["aligned"]
    policy = read(p / pair / "policy.json")
    h = policy.pop("policy_sha256")
    assert hashlib.sha256(json.dumps(policy, sort_keys=True).encode()).hexdigest() == h
    assert policy["pair"] == pair[:2] and policy["finetuning_steps"] == 0 and policy["seed"] == seed
    assert (
        policy["actor"] == act
        and policy["encoder"] == vis
        and policy["actor_model"] == meta[act]["model_sha256"]
    )
    assert policy["encoder_model"] == meta[vis]["model_sha256"]
    assert set(policy["modules"]) == set(ENC + ACT) and len(policy["buffers"]) == 3
    assert {k.split(".")[-1] for k in policy["buffers"]} == {
        "running_mean",
        "running_var",
        "num_batches_tracked",
    }
    for k, v in policy["modules"].items():
        assert v == native[vis if k in ENC else act]["modules"][k]
    assert policy["aligned"] == pair.endswith("_lin")
    assert policy["map_sha256"] == (as_sha(maps[pair[:2]]) if policy["aligned"] else None)
    return h


def verify_push(partial=False, save=True):
    assert __debug__
    cases, _ = verify.protocol(A8)
    split = matched_split()
    data = {}
    stats = []
    counts = dict(tests=0, trials=0, blocks=0, actions=0, max_replay_error=0.0, prediction_calls=0)

    def inspect(seed, label, folder, name, key, swapped=False):
        if partial and not (folder / "simulation" / (name + ".json")).exists():
            return
        record = read(folder / "traces" / (name + ".json"))
        assert "4070" in record["device"] and record["deployed_parameters"] == 8131522
        first, total = verify.trace(SharedProtocol(folder.parent), folder.name, name, cases, key)
        sim = check_sim(folder, name, base=A8)
        if swapped:
            call = read(folder / "calls" / (name + ".json"))
            assert call["trace_sha256"] == record["trace_sha256"]
            assert call["projector"] == call["encoder"] == 2 * record["counts"]["actor"]
            assert call["z_examples"] == 2 * total
            assert call["aligned_examples"] == (2 * total if label.endswith("_lin") else 0)
        spec = f"{seed}/{label}/{name}"
        assert spec not in data
        data[spec] = first
        counts["tests"] += 1
        counts["trials"] += len(first)
        counts["blocks"] += total
        counts["actions"] += sim["commands"]
        counts["max_replay_error"] = max(counts["max_replay_error"], sim["max_state_difference"])
        stats.append(
            dict(
                seed=seed,
                label=label,
                condition=name,
                n=len(first),
                hits=int((first > 0).sum()),
                blocks=total,
                commands=sim["commands"],
                model=key,
            )
        )

    for seed in SEEDS:
        meta = {}
        match = {}
        for g in GROUPS:
            if partial and not (original(seed, g) / "train/training.json").exists():
                continue
            m, a = train(seed, g)
            meta[g] = m
            for k in ("order_sha256", "train_sha256"):
                assert match.setdefault(k, m[k]) == m[k]
            for k in ("parameters_sha256", "adapted_sha256", "device"):
                assert match.setdefault(k, a[k]) == a[k]
            folder = base(seed) / g
            tests = SIX if g in "BD" else (["novel", "cold", "far"] if g == "E" else ["novel"])
            for name in tests:
                inspect(seed, g, folder, name, m["model_sha256"])
        for mode in ["frozen", "frozen_h"]:
            same = {}
            for g in "BD":
                f = P1 / mode / str(seed) / g
                if partial and not (f / "train/frozen.json").exists():
                    continue
                info = check_frozen(seed, g, mode, meta[g])
                for k in ["actor_init_sha256", "effective_order_sha256", "actor_seed", "steps", "parameters"]:
                    assert same.setdefault(k, info[k]) == info[k]
                for k in info["trainable"]:
                    assert same.setdefault(k, info["initial"][k]) == info["initial"][k]
                for name in SIX if mode == "frozen" else ["novel"]:
                    inspect(seed, mode + "_" + g, f, name, info["model_sha256"])
        maps = {}
        if not partial or (CROSS / str(seed) / "alignment/fit.json").exists():
            maps = alignment(seed, meta, split)
        for pair in ["BD", "DB", "BD_lin", "DB_lin"]:
            folder = CROSS / str(seed) / pair
            if partial and not (folder / "policy.json").exists():
                continue
            key = exchange(seed, pair, meta, maps)
            for name in SIX:
                inspect(seed, pair, folder, name, key, True)
    print("PushT verified", counts, flush=True)
    if save:
        folder = P1 / "summary"
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(folder / "first.npz", **data)
        write(folder / "push.json", dict(totals=counts, summary=stats))
    return data, stats, cases


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--partial", action="store_true")
    p.add_argument("--no-save", action="store_true")
    a = p.parse_args()
    verify_push(a.partial, not a.no_save)
