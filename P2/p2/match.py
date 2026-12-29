"""Execute preselected cells with the same sample order as the 40-demo B/D controls."""

import argparse, subprocess, sys
from common import OUT, read, SEEDS, sha, aliases


def selected(mode):
    rules = read(OUT / "design.json")
    for label, tags in rules["lists"].items():
        if (mode == "long") != label.endswith("long"):
            continue
        candidates = [aliases(t) / "protocol.json" for t in tags if (aliases(t) / "protocol.json").is_file()]
        assert len(candidates) == 1
        lock = read(candidates[0])
        assert lock["rules"] == sha(OUT / "design.json") and lock["label"] == label
        yield lock


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["short", "long"])
    p.add_argument("seed", type=int, choices=SEEDS)
    p.add_argument("--list", action="store_true")
    p.add_argument("--only")
    a = p.parse_args()
    for lock in selected(a.mode):
        tag = lock["tag"]
        if a.only and tag != a.only:
            continue
        if a.list:
            print(tag)
            continue
        recipe = lock["recipe"].copy()
        recipe["seed"] = a.seed
        cmd = [
            sys.executable,
            "-m",
            "train_base",
            tag,
            recipe["family"],
            recipe["kind"],
            str(a.seed),
            "--steps",
            str(recipe["steps"]),
        ]
        if recipe["pretrained"]:
            cmd.append("--pretrained")
        subprocess.run(cmd, check=True)
        assert read(aliases(tag) / str(a.seed) / "fit.json")["args"] == recipe


if __name__ == "__main__":
    main()
