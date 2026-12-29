"""Read-only CPU feature extraction for the separate, exploratory masked test. No action output."""

import argparse, gc
from pathlib import Path
import numpy as np
import torch
from probe_plan import check, OUTP, SOURCE, ENCODERS, FUTURE
from common import ROOT, sha, harray, data_path, read, write, aliases
from rt_joint import Codec, hash_weights
from tiny import build


def store(f, **kwargs):
    tmp = f.with_suffix(".partial")
    with tmp.open("wb") as o:
        np.savez_compressed(o, **kwargs)
    tmp.replace(f)


def starts():
    base = ROOT / "data/p2/source/clean"
    d = read(data_path("ik_s5") / "data.json")
    ids = d["train_ids"]
    assert len(ids) == 1000
    x = []
    y = []
    for i, seed in enumerate(ids):
        f = base / f"{seed}.npz"
        q = read(f.with_suffix(".json"))
        assert sha(f) == d["digests"][i] == q["sha256"]
        with np.load(f) as z:
            np.testing.assert_array_equal(z["states"][0, :7], q["first_xyzq"])
            x.append(z["rgb"][0].copy())
            y.append(z["states"][0, :2].copy())
    return np.stack(x), np.stack(y), np.array(ids)


def validation(p):
    pack = {}
    qlist = []
    for source in ("teacher", "act"):
        trials = []
        if source == "teacher":
            paths = [OUTP / "ik" / f"{seed}.json" for seed in p["holdout"]]
        else:
            paths = [aliases(SOURCE) / "3072/runs/test" / f"{i:03}.json" for i in range(50)]
        for f in paths:
            r = read(f)
            if source == "teacher" and not r["success"]:
                continue
            sig = sha(f.with_suffix(".npz"))
            with np.load(f.with_suffix(".npz")) as z:
                if source == "teacher":
                    assert sig == r["sha256"] and r["collector"] == sha(ROOT / "p2/collect.py")
                    assert r["ik"] == sha(ROOT / "p2/ik.py")
                    views = z["rgb"][::5].copy()
                    u = z["actions"][: (len(views) - 1) * 5].reshape(-1, 5, 14)
                else:
                    assert r["trace"] == sig and r["actor_sha256"] == p["fit"][SOURCE]
                    views = z["views"]
                    u = z["blocks"][:-1]
                    np.testing.assert_array_equal(u.reshape(-1, 14), z["actions"][: len(u) * 5])
                assert len(views) == len(u) + 1 and len(views) >= 4
                xy = z["states"][0, :2].copy()
                trials.append((r["seed"], xy, views, u))
                qlist.append(
                    dict(
                        source=source,
                        seed=r["seed"],
                        views=len(views),
                        trace=sig,
                        model=r["model"],
                        initial=harray(views[0]),
                    )
                )
        assert len(trials) > 1
        pack[source] = trials
    return pack, qlist


def stack(rows):
    starts = np.cumsum([0] + [len(x[2]) for x in rows])
    views = np.concatenate([r[2] for r in rows])
    query = []
    commands = []
    for t in range(2, max(len(row[3]) for row in rows)):
        active = [i for i, r in enumerate(rows) if len(r[3]) > t]
        if len(active) < 2:
            continue
        for i, j in zip(active, active[1:] + active[:1], strict=True):
            block = rows[i][3][t - 2 : t + 1]
            other = rows[j][3][t - 2 : t + 1]
            assert i != j and block.shape == other.shape == (3, 5, 14)
            query.append([rows[i][0], rows[j][0], t, int(starts[i] + t)])
            commands.append(np.stack((block, other)))
    return views, np.array(query, dtype=np.int64), np.array(commands, dtype=np.float32)


def code(m, c, x):
    vals = []
    for raw in torch.from_numpy(x).split(48):
        y = m.encoder(c.pixels(raw), interpolate_pos_encoding=True).last_hidden_state[:, 0]
        vals.append(m.projector(y))
    z = torch.cat(vals, 0)
    assert z.shape == (len(x), 192) and torch.isfinite(z).all()
    return z


def dynamics(m, c, images, query, commands):
    target = code(m, c, images)
    s = torch.from_numpy(query[:, 3])
    current = target[s[:, None] + torch.tensor([-2, -1, 0])[None]]
    enc = c.normalize(torch.from_numpy(commands)).reshape(-1, 3, 70)
    emb = m.action_encoder(enc)
    z = current[:, None].expand(-1, 2, -1, -1).reshape(-1, 3, 192)
    predictions = []
    for x, a in zip(z.split(64), emb.split(64), strict=True):
        p = m.predictor(x, a)
        predictions.append(m.pred_proj(p.flatten(0, 1)).reshape_as(p)[:, -1])
    pred = torch.cat(predictions).reshape(len(s), 2, 192)
    assert torch.isfinite(pred).all()
    target_now = target[s]
    return dict(
        query=query,
        current=target_now.numpy(),
        future=target[s + 1].numpy(),
        predicted=pred[:, 0].numpy(),
        swapped=pred[:, 1].numpy(),
        commands=commands,
        trajectory_z=target.numpy(),
    )


@torch.inference_mode()
def run(dest):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    plan = check()
    assert not torch.cuda.is_available()
    dest.mkdir(parents=True, exist_ok=True)
    assert not any(dest.iterdir()), "Specify a new, empty output folder."
    x, y, ids = starts()
    v, manifest = validation(plan)
    yval = np.stack([a[1] for a in v["act"]])
    xval = np.stack([a[2][0] for a in v["act"]])
    assert not set(ids).intersection(r["seed"] for r in manifest)
    assert len({r["seed"] for r in manifest}) == len(manifest)
    assert not set(harray(t) for t in x).intersection(r["initial"] for r in manifest)
    X = np.concatenate([x, xval], axis=0)
    assert X.shape == (1050, 112, 112, 3)
    store(dest / "resets.npz", rgb=X, xy=np.vstack([y, yval]), seed=np.r_[ids, [a[0] for a in v["act"]]])
    inputs = {k: stack(r) for k, r in v.items()}
    ref = read(aliases("ik_s1_B") / "3072/fit.json")["init"]
    print("PROBE INPUTS", [(k, len(a[0]), len(a[1])) for k, a in inputs.items()], flush=True)
    for tag in ENCODERS:
        m = build(3072)
        assert hash_weights(m.state_dict()) == ref
        ds = "ik_s1"
        if tag != "untrained":
            folder = aliases(tag) / "3072"
            fit = read(folder / "fit.json")
            ds = fit["exp"]
            assert sha(folder / "weights.pt") == fit["weights"] == plan["fit"][tag]
            assert fit["init"] == ref and fit["export"]["predictor_calls"] == 0
            m.load_state_dict(
                torch.load(folder / "weights.pt", weights_only=True, map_location="cpu"), strict=True
            )
        m.eval().requires_grad_(False)
        before = hash_weights(m.state_dict())
        codec = Codec(read(data_path(ds) / "data.json"), "relative").eval()
        z = code(m, codec, X)
        store(dest / (tag + ".npz"), z=z.numpy())
        if tag in FUTURE:
            for k, items in inputs.items():
                r = dynamics(m, codec, *items)
                if k == "act":
                    idx = np.cumsum([0] + [len(a[2]) for a in v["act"]])[:-1]
                    np.testing.assert_allclose(r["trajectory_z"][idx], z[-50:].numpy(), atol=1e-4, rtol=1e-4)
                store(dest / (tag + "_" + k + ".npz"), **r)
        assert hash_weights(m.state_dict()) == before
        print("FROZEN", tag, flush=True)
        del m
        gc.collect()
    write(
        dest / "index.json",
        dict(
            plan=sha(OUTP / "plan.json"),
            script=sha(Path(__file__)),
            model_init=ref,
            inputs=manifest,
            files={f.name: sha(f) for f in sorted(dest.glob("*.npz"))},
        ),
    )
    print("OFFLINE FEATURES COMPLETE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    run(ap.parse_args().out)
