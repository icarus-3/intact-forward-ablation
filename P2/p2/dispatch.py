"""Explicitly selected jobs only. One independently initialized cell per GPU process, no DDP."""

from pathlib import Path
import argparse, concurrent.futures as cf, os, sys, subprocess, shlex, time
from common import ROOT, OUT, SEEDS, read, write, sha, data_path, aliases
from match import selected
from budget import CELLS


def build(phase, seeds):
    jobs = []
    for seed in seeds:
        if phase == "short":
            for x in selected("short"):
                tag = x["tag"]
                jobs.append((tag, seed, ["match", "short", str(seed), "--only", tag]))
        elif phase == "official":
            for tag in CELLS:
                jobs.append((tag, seed, ["budget", "fit", str(seed), "--only", tag]))
            for x in selected("long"):
                tag = x["tag"]
                jobs.append((tag, seed, ["match", "long", str(seed), "--only", tag]))
        else:
            sizes = {"endpoints": [(5, 1000), (1, 40)], "middle": [(4, 500), (3, 250), (2, 100)]}[phase]
            for k, n in sizes:
                for g in "BD":
                    tag = f"ik_s{k}_{g}"
                    jobs.append((tag, seed, ["scale", "fit", str(seed), "--n", str(n), "--group", g]))
    assert len(set((a, b) for a, b, c in jobs)) == len(jobs)
    return jobs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["short", "official", "endpoints", "middle"])
    p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=[3073, 3074])
    p.add_argument("--cards", type=int, default=4)
    p.add_argument("--workers", type=int, default=8, help="simulation processes per evaluated model")
    p.add_argument("--concurrent", type=int, default=2, help="models evaluated at once")
    p.add_argument("--run", choices=["preview", "train", "evaluate"], default="preview")
    a = p.parse_args()
    assert 1 <= a.cards <= 16 and 1 <= a.workers <= 32 and 1 <= a.concurrent <= 6
    jobs = build(a.phase, a.seeds)
    for i, (tag, seed, args) in enumerate(jobs):
        print(
            f"wave {i // a.cards + 1} | logical GPU {i % a.cards} | {tag} seed {seed} | python -m {shlex.join(args)}"
        )
    if a.run == "preview":
        return
    assert os.environ.get("P2_PORTABLE") == "1" and Path.cwd() == ROOT
    if a.run == "evaluate" and not (ROOT / "runtime/bin/python").is_file():
        raise SystemExit(
            "Evaluation requires the full offline package. Transfer weights with handoff before evaluating."
        )
    if a.phase in ("middle", "endpoints"):
        from gate import validate

        validate()
        for tag, _, _ in jobs:
            ds = data_path(tag.rsplit("_", 1)[0])
            if not (ds / "data.json").is_file():
                raise FileNotFoundError(f"Prepare {ds.name} using pack_clean with the source archive first.")
    run = OUT / "dispatch" / f"{a.phase}-{a.run}-{time.time_ns()}"
    run.mkdir(parents=True)
    caps = {}
    if a.run == "train":
        import torch

        assert torch.cuda.device_count() >= a.cards and torch.version.cuda == "12.8"
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", None)
        physical = (
            visible.split(",") if visible is not None else list(map(str, range(torch.cuda.device_count())))
        )
        assert len(set(physical[: a.cards])) == a.cards and len(physical) >= a.cards
        caps = {i: physical[i] for i in range(a.cards)}
    else:
        for tag, seed, _ in jobs:
            assert (aliases(tag) / str(seed) / "fit.json").is_file(), (tag, seed)
        assert a.workers * a.concurrent <= max(1, len(os.sched_getaffinity(0)))

    def call(idx):
        tag, seed, args = jobs[idx]
        name = f"{tag}-{seed}"
        env = os.environ.copy()
        slot = idx % a.cards
        if a.run == "train":
            env["CUDA_VISIBLE_DEVICES"] = caps[slot]
            cmd = [sys.executable, "-m", *args]
        else:
            cmd = ["bash", "p2/play.sh", tag, str(seed), "test", str(a.workers)]
        t = time.monotonic()
        print("START", name, flush=True)
        with (run / f"{name}.log").open("w") as fp:
            job = subprocess.run(cmd, stdout=fp, stderr=subprocess.STDOUT, env=env)
            job.check_returncode()
            if a.run == "evaluate":
                subprocess.run(
                    [sys.executable, "-m", "retained", tag, str(seed), "--workers", str(a.workers)],
                    stdout=fp,
                    stderr=subprocess.STDOUT,
                    env=env,
                    check=True,
                )
        d = aliases(tag) / str(seed)
        s = read(d / "fit.json")
        assert s["group"] == tag and s["seed"] == seed and sha(d / "weights.pt") == s["weights"]
        if s["family"] == "bd":
            assert s["export"]["actor_sha256"] == sha(d / "actor.pt")
        if a.run == "evaluate":
            from resume_eval import complete

            complete(tag, seed)
        result = dict(
            tag=tag,
            seed=seed,
            seconds=time.monotonic() - t,
            fit=sha(d / "fit.json"),
            gpu_slot=slot if caps else None,
        )
        if a.run == "evaluate":
            evidence = OUT / "hold" / tag / str(seed) / "summary.json"
            report = read(evidence)
            result.update(
                native=report["native"],
                held=report["verified"],
                contact_check=sha(evidence),
                episodes=report["n"],
            )
        write(run / (name + ".json"), result)
        print("COMPLETE", name, round(result["seconds"], 1), flush=True)
        return result

    # Per-wave assignment prevents two models sharing a CUDA slot, even if durations differ.
    width = a.cards if a.run == "train" else a.concurrent
    done = []
    with cf.ThreadPoolExecutor(max_workers=width) as pool:
        for i in range(0, len(jobs), width):
            batch = [pool.submit(call, j) for j in range(i, min(i + width, len(jobs)))]
            done.extend(x.result() for x in batch)
    if a.run == "evaluate" and a.phase in ("endpoints", "official"):
        for s in a.seeds:
            subprocess.run(
                [sys.executable, "-m", "scale" if a.phase == "endpoints" else "budget", "compare", str(s)],
                check=True,
            )
    if a.run == "evaluate":
        subprocess.run([sys.executable, "-m", "evidence", a.phase, "--seeds", *map(str, a.seeds)], check=True)
    write(run / "complete.json", dict(phase=a.phase, run=a.run, results=done))
    print("FINISHED", len(done), "logs in", run)


if __name__ == "__main__":
    main()
