"""Use completed chunks of the first episodes only to test the runtime before the full file arrives."""

from pathlib import Path

import h5py
import hdf5plugin

out = Path("smoke/datasets/pusht_expert_train.h5")
out.parent.mkdir(parents=True, exist_ok=True)
src = Path("hf/datasets") / out.name
if not src.exists():
    src = src.with_suffix(".h5.partial")
if src.suffix == ".partial":
    assert all((src.parent / ".ranges" / f"{i * (32 << 20)}.ok").exists() for i in range(6))
N = 48
with h5py.File(src, "r") as f, h5py.File(out, "w", libver="latest") as g:
    n = int(f["ep_offset"][N])
    assert n == f["ep_len"][:N].sum() < 7500
    for k, v in f.items():
        limit = N if k in ("ep_len", "ep_offset") else n
        if k == "pixels":
            d = g.create_dataset(
                k,
                shape=(n, *v.shape[1:]),
                chunks=v.chunks,
                dtype=v.dtype,
                **hdf5plugin.Blosc(cname="lz4", clevel=5, shuffle=hdf5plugin.Blosc.SHUFFLE),
            )
            for i in range(0, n, 100):
                d[i : min(i + 100, n)] = v[i : min(i + 100, n)]
        else:
            g.create_dataset(k, data=v[:limit])
    print("SMOKE ONLY", N, n, out)
