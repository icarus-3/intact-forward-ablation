"""Zero-tuning encoder/actor grafts for B/D plus optional train-only linear Z calibration."""

import argparse
import time
import gc
import hashlib
import json
import numpy as np
import torch
import h5py
from frozen_cache import orig, P1, PROTOCOL, read, write, digest, subhash
from align_frames import BASE, TARGET
from cases import save_npz, as_sha
from align_math import build
from locations import SOURCES
from policy import Policy
import roll
import views

TESTS = ("novel", "cold", "standard", "short", "elbow", "far")
ENC = ("encoder", "projector")
ACT = ("shared_core", "action_encoder", "intent_actor")


def parent(seed):
    return P1 / "baseline" / str(seed) if seed == 3072 else P1 / str(seed)


def stage(seed):
    folder = BASE / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / "protocol").exists():
        (folder / "protocol").symlink_to(PROTOCOL, target_is_directory=True)
    assert (folder / "protocol").resolve() == PROTOCOL
    return folder


@torch.inference_mode()
def features(seed):
    dest = stage(seed) / "alignment"
    dest.mkdir(parents=True, exist_ok=True)
    frame_info = read(BASE / "split.json")
    assert (
        digest(BASE / "split.npz") == frame_info["split_sha256"]
        and digest(TARGET) == frame_info["frames_sha256"]
    )
    assert digest(PROTOCOL / "episodes.json") == frame_info["partition_sha256"]
    split = dict(np.load(BASE / "split.npz"))
    models = {g: digest(orig(seed, g) / "weights_epoch_1.pt") for g in "BD"}
    if (dest / "fit.json").exists():
        result = read(dest / "fit.json")
        assert result["models"] == models and result["map_sha256"] == digest(dest / "maps.npz")
        assert (
            result["z_sha256"] == digest(dest / "paired_z.npz")
            and result["split_sha256"] == frame_info["split_sha256"]
        )
        print("Verified alignment", seed, result["checks"])
        return
    tic = time.perf_counter()
    if not (dest / "paired_z.npz").exists():
        ps = {g: Policy(orig(seed, g), "cuda") for g in "BD"}
        z = {g: [] for g in ps}
        with h5py.File(TARGET, "r") as f:
            for field in split:
                np.testing.assert_array_equal(f[field][:], split[field])
            n = len(split["index"])
            for i in range(0, n, 100):
                pix = ps["B"].images(f["frames"][i : i + 100])
                for g, p in ps.items():
                    v = p.model.encode({"pixels": pix})["emb"][:, 0]
                    assert v.dtype == torch.float and v.shape == (len(pix), 192)
                    z[g].append(v.cpu().numpy())
                if i % 10000 == 0:
                    print("Paired train frames", seed, i, round(time.perf_counter() - tic, 1), flush=True)
        for g, p in ps.items():
            assert not any(p.counts.values())
        z = {g: np.concatenate(xs) for g, xs in z.items()}
        assert all(np.isfinite(v).all() and v.shape == (67468, 192) for v in z.values())
        save_npz(dest / "paired_z.npz", **z)
    else:
        z = dict(np.load(dest / "paired_z.npz"))
    w, checks = build(z, split)
    save_npz(dest / "maps.npz", **w)
    result = dict(
        seed=seed,
        checks=checks,
        models=models,
        fit=60600,
        validation=6868,
        dimension=192,
        intercept=False,
        map_sha256=digest(dest / "maps.npz"),
        z_sha256=digest(dest / "paired_z.npz"),
        split_sha256=frame_info["split_sha256"],
        elapsed=time.perf_counter() - tic,
        labels_used=False,
        estimator="ridge, 0.001 x mean eigenvalue, through origin",
    )
    write(dest / "fit.json", result)
    print("FIT", seed, checks, flush=True)


class Pair:
    """Policy is unchanged after the strict load except for encoder + projector and a fixed Z map."""

    def __init__(self, seed, pair, aligned):
        vis, act = pair
        self.p = Policy(orig(seed, act), "cuda")
        m = self.p.model
        state = m.state_dict()
        assert {k.split(".")[0] for k in state} == set(ENC + ACT)
        donor = orig(seed, vis)
        recipient = orig(seed, act)
        for name in ("config.yaml", "action_stats.json", "eval_scaler.json"):
            assert (
                read(donor / name) == read(recipient / name)
                if name.endswith(".json")
                else digest(donor / name) == digest(recipient / name)
            )
        d = torch.load(donor / "weights_epoch_1.pt", weights_only=True, map_location="cpu")
        c = torch.load(recipient / "weights_epoch_1.pt", weights_only=True, map_location="cpu")
        assert not m.training and not any(q.requires_grad for q in m.parameters())
        if vis != act:
            for name in ENC:
                prefix = name + "."
                getattr(m, name).load_state_dict(
                    {k[len(prefix) :]: v for k, v in d.items() if k.startswith(prefix)}, strict=True
                )
        assert all(not q.training for q in m.modules())
        checks = {k: subhash(m.state_dict(), [k]) for k in ENC + ACT}
        assert all(checks[k] == subhash(d if k in ENC else c, [k]) for k in ENC + ACT)
        bn = [
            k
            for k in d
            if k.startswith("projector.")
            and k.endswith(("running_mean", "running_var", "num_batches_tracked"))
        ]
        assert len(bn) == 3 and all(torch.equal(m.state_dict()[k].cpu(), d[k]) for k in bn)
        self.mat = None
        self.manifest = dict(
            seed=seed,
            pair=pair,
            encoder=vis,
            actor=act,
            aligned=aligned,
            encoder_model=digest(donor / "weights_epoch_1.pt"),
            actor_model=self.p.sha,
            modules=checks,
            buffers=bn,
            map_sha256=None,
            finetuning_steps=0,
            normalization="fixed eval BN",
        )
        if aligned:
            assert vis != act
            path = stage(seed) / "alignment"
            fit = read(path / "fit.json")
            assert fit["map_sha256"] == digest(path / "maps.npz")
            assert (
                fit["models"][vis] == self.manifest["encoder_model"]
                and fit["models"][act] == self.manifest["actor_model"]
            )
            mat = np.load(path / "maps.npz")[pair]
            self.mat = torch.from_numpy(mat).to("cuda")
            self.manifest["map_sha256"] = as_sha(mat)
        self.device = self.p.device
        self.sha = (
            self.p.sha
            if vis == act
            else hashlib.sha256(json.dumps(self.manifest, sort_keys=True).encode()).hexdigest()
        )
        self.manifest["policy_sha256"] = self.sha
        self.counts = self.p.counts
        self.original_params, self.control_params = self.p.original_params, self.p.control_params
        self.taps = {"encoder": 0, "projector": 0, "z_examples": 0, "aligned_examples": 0}

        def enc(mod, inputs, output):
            self.taps["encoder"] += 1

        def proj(mod, inputs, out):
            self.taps["projector"] += 1
            self.taps["z_examples"] += len(out)
            assert out.ndim == 2 and out.shape[-1] == 192 and not torch.is_grad_enabled()
            if self.mat is not None:
                self.taps["aligned_examples"] += len(out)
                return out @ self.mat

        m.encoder.register_forward_hook(enc)
        m.projector.register_forward_hook(proj)

    def __call__(self, view, goal, history):
        a = self.taps.copy()
        cmd = self.p(view, goal, history)
        assert self.taps["encoder"] - a["encoder"] == self.taps["projector"] - a["projector"] == 2
        assert self.taps["z_examples"] - a["z_examples"] == len(view) * 2
        assert self.taps["aligned_examples"] - a["aligned_examples"] == (
            len(view) * 2 if self.mat is not None else 0
        )
        return cmd

    def unchanged(self):
        state = self.p.model.state_dict()
        assert {k: subhash(state, [k]) for k in ENC + ACT} == self.manifest["modules"]
        assert (
            self.counts["predictor"]
            == self.counts["prediction_core"]
            == self.counts["pred_proj"]
            == self.counts["solver"]
            == 0
        )


def test(seed, pair, aligned, names):
    dest = stage(seed)
    native = pair[0] == pair[1]
    folder = parent(seed) / pair[0] if native else dest / (pair + ("_lin" if aligned else ""))
    manifest = dest / (pair + ".json") if native else folder / "policy.json"
    p = Pair(seed, pair, aligned)
    if manifest.exists():
        assert read(manifest) == p.manifest
    write(manifest, p.manifest)
    for name in names:
        path = folder / "traces" / (name + ".json")
        predir = dest / ("control_" + pair) if native else folder
        evidence = predir / "calls" / (name + ".json")
        before = p.taps.copy()
        roll.evaluate(p, folder / "traces", name)
        info = read(path)
        if p.taps["projector"] == before["projector"]:
            if not native:
                assert evidence.exists()
            continue
        calls = {k: v - before[k] for k, v in p.taps.items()}
        assert calls["encoder"] == calls["projector"] == 2 * info["counts"]["actor"]
        assert calls["z_examples"] == 2 * info["counts"]["actor_examples"]
        assert calls["aligned_examples"] == calls["z_examples"] * int(aligned)
        write(evidence, dict(trace_sha256=info["trace_sha256"], **calls))
    p.unchanged()
    print("Evaluated", seed, pair, aligned, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int)
    parser.add_argument("case", choices=["BB", "DD", "BD", "DB", "BD_lin", "DB_lin", "fit"])
    parser.add_argument("names", nargs="*")
    parser.add_argument("--replay", action="store_true")
    a = parser.parse_args()
    names = a.names or list(TESTS)
    assert set(names) <= set(SOURCES)
    if a.replay:
        import physics_audit

        native = a.case in ("BB", "DD")
        physics_audit.RESULTS = parent(a.seed) if native else stage(a.seed)
        for k in names:
            physics_audit.replay(a.case[0] if native else a.case, k)
        return
    torch.cuda.set_per_process_memory_fraction(0.075, 0)
    assert not torch.backends.cuda.matmul.allow_tf32
    roll.load_case = views.restore
    if a.case == "fit":
        features(a.seed)
    else:
        test(a.seed, a.case[:2], a.case.endswith("_lin"), names)
        gc.collect()


if __name__ == "__main__":
    main()
