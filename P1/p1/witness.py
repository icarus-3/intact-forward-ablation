"""One complete batch per combination, re-scored from image pixels and exact saved weights.
The recomposition uses revisit.load, independent of the swap implementation in exchange.py.
"""

import gc
import argparse
import numpy as np
from revisit import load, SEEDS, DIRECT, torch, recheck
from check_push import P1, read, write, digest
from cases import as_sha


def run(seed, more):
    assert torch.cuda.is_available()
    torch.cuda.set_per_process_memory_fraction(0.075, 0)
    torch.set_num_threads(1)
    d = recheck.restore("novel")
    entries = []
    for g in list(DIRECT) + (["frozen_B", "frozen_D"] if more else []):
        f, model = load(seed, g, "cuda")
        metadata = read(f / "traces/novel.json")
        ref = f / "traces/novel.npz"
        assert digest(ref) == metadata["trace_sha256"] and metadata["signatures"]["model_sha256"] == model.sha
        current, count = recheck.run_batch(model, d, "novel", 0, 100, False)
        assert count["prediction_core"] == count["pred_proj"] == count["predictor"] == count["solver"] == 0
        h = {}
        with np.load(ref) as old:
            for key in ["actions", "states", "histories", "active", "first"]:
                assert np.array_equal(old[key][:100], current[key], equal_nan=True), (g, key)
                h[key] = as_sha(current[key])
        record = dict(
            label=g,
            seed=seed,
            offset=0,
            n=100,
            condition="novel",
            trace=metadata["trace_sha256"],
            model=model.sha,
            success=int((current["first"] > 0).sum()),
            count=count,
            exact=h,
        )
        entries.append(record)
        print("EXACT", seed, g, record["success"], count["actor_examples"], flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    path = P1 / "sanity" / ("recheck_" + str(seed) + ("_full" if more else "") + ".json")
    write(path, entries)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("seed", choices=SEEDS, type=int)
    p.add_argument("--frozen", action="store_true")
    a = p.parse_args()
    run(a.seed, a.frozen)
