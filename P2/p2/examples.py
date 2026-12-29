"""Deterministic examples from fully audited test runs, selected after scoring, never for training."""

import argparse
from types import SimpleNamespace
from common import OUT, read, sha
from recovery import BASE, CLEAN, MIX
from lock import immutable

# The local P1 tree also has a different witness module.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from witness import film


def choices(tag, kind):
    f = OUT / "recovery/audit" / tag / (kind + ".json")
    check = read(f)
    assert check["n"] == 16 and len(check["reruns"])
    trials = [i for i in check["rows"] if i["effective"]]
    selected = {}
    if trials:
        first = next((i for i in trials if i["strict"]), None)
        if kind == "slip" or not first:
            selected[trials[0]["index"]] = "first effective perturbation"
        if first:
            selected.setdefault(first["index"], "first strict recovery")
    immutable(
        OUT / "witness" / "selection" / f"{tag}_{kind}.json",
        dict(
            actor=tag,
            kind=kind,
            audit=sha(f),
            effective=len(trials),
            first_indices={str(i): v for i, v in selected.items()},
        ),
    )
    return selected


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag", choices=[BASE, CLEAN, MIX])
    p.add_argument("kind", choices=["move", "bump", "slip"])
    a = p.parse_args()
    for ix in choices(a.tag, a.kind):
        film(SimpleNamespace(tag=a.tag, split="test", kind=a.kind, index=ix))
