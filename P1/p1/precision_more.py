"""Apply the same fixed FP32 sensitivity protocol to the two additional paired seeds."""

import argparse
import torch
from precision_fit import P1, cache, fit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["cache", "fit", "check", "score", "replay"])
    parser.add_argument("g", choices=["B", "D"])
    parser.add_argument("seed", type=int, choices=[3073, 3074])
    args = parser.parse_args()
    s, g = args.seed, args.g
    mode = "frozen"
    if args.phase == "cache":
        torch.cuda.set_per_process_memory_fraction(0.070, 0)
        assert not torch.backends.cuda.matmul.allow_tf32
        torch.cuda.reset_peak_memory_stats()
        cache.extract(s, g, 100, "cuda", False, 1200, 0)
        print("CUDA peak per bank", torch.cuda.max_memory_reserved() / 2**20, flush=True)
    elif args.phase == "check":
        import cache_review

        (P1 / "sanity").mkdir(parents=True, exist_ok=True)
        cache_review.P1 = P1
        cache_review.run(s, g)
    elif args.phase == "fit":
        fit(s, g, mode)
    else:
        import assess

        assess.P1 = P1
        if args.phase == "score":
            assess.run(s, g, ["novel"], mode)
        else:
            assess.replay(s, g, ["novel"], mode)


if __name__ == "__main__":
    main()
