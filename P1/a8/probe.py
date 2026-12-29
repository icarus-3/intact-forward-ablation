"""Offline frozen-feature diagnostic. No controller or predictor call, no model update."""

import argparse
import time
import numpy as np
import torch
from design import ROOT, TRAIN, RESULTS, GROUPS, write, digest
from locations import CACHE, PROTOCOL, GEOMS
from policy import Policy
from cases import load_case, save_npz, as_sha
from responses import add_statistics, measure
from probe_math import score, summarize, validate, test_ridge


@torch.inference_mode()
def encode(policy, frames):
    assert not policy.model.training
    parts = []
    for i in range(0, len(frames), 128):
        obs = policy.model.encode({"pixels": policy.images(frames[i : i + 128])})
        parts.append(torch.cat([obs["h_cls"][:, 0], obs["emb"][:, 0]], dim=-1).cpu().numpy())
    v = np.concatenate(parts)
    assert np.isfinite(v).all() and v.shape == (len(frames), 384)
    return v


def probe(group):
    tic = time.perf_counter()
    test_ridge()
    check = group == "anchor"
    path = ROOT / "model/pusht" if check else TRAIN / group / "exports/pusht"
    out = ROOT / "results/a8_anchor" if check else RESULTS / group
    if not check:
        assert (TRAIN / group / "COMPLETE.json").exists()
    net = Policy(path)
    cache = np.load(CACHE / "probe-current.npy", mmap_mode="r")
    with np.load(PROTOCOL / "probe_input.npz") as file:
        data = dict(file)
    assert data["rgb_sha256"].item() == as_sha(cache)
    features = encode(net, cache)
    readout = summarize(features, data)
    print("Encoded", len(features), "T images. Seconds:", round(time.perf_counter() - tic, 2), flush=True)
    geo = {}
    for k in GEOMS:
        scene = load_case(k)
        geo[k] = scene["initial"]
        readout["geom_" + k] = encode(net, scene["view"])
    assert not any(net.counts.values())
    add_statistics(readout, data, features, PROTOCOL)
    validate(readout, data)
    file = out / "moments.npz"
    save_npz(file, **readout)
    scores = score(readout, data, geo)
    sensitivity = {str(reg): score(readout, data, geo, reg=reg) for reg in (0.0001, 0.01)}
    write(
        out / "probe.json",
        dict(
            scores=scores,
            response=measure(readout, data, PROTOCOL),
            response_source_sha256=digest(PROTOCOL / "responses.npz"),
            sensitivity=sensitivity,
            model_sha256=net.sha,
            source_sha256=digest(PROTOCOL / "probe_input.npz"),
            moments_sha256=digest(file),
            train_n=int(data["train_n"]),
            test_n=len(readout["held"]),
            group=group,
            calls=net.counts,
            seconds=time.perf_counter() - tic,
        ),
    )
    print(
        "Frozen probes",
        group,
        "s",
        round(time.perf_counter() - tic, 2),
        {
            k: round(scores[k], 5)
            for k in (
                "h_now",
                "z_now",
                "hist_5",
                "hist_z_5",
                "hist_25",
                "hist_z_25",
                "hist_cmd_5",
                "hist_cmd_z_5",
                "hist_cmd_25",
                "hist_cmd_z_25",
            )
        },
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("group", choices=[*GROUPS, "anchor"])
    probe(parser.parse_args().group)
