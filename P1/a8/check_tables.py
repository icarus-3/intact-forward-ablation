"""Independent check of paired estimates against the portable CSVs, using Python's standard library."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from math import exp, isclose, log


def direct(rates):
    a, b, c, d, e, f, g, h = [rates[g] for g in "ABCDEFGH"]
    return dict(
        F=((c - a) + (d - b) + (h - f) + (e - g)) / 4,
        L=((b - a) + (d - c) + (g - f) + (e - h)) / 4,
        S=((f - a) + (g - b) + (h - c) + (e - d)) / 4,
        FL=((d - b) - (c - a) + (e - g) - (h - f)) / 2,
        FS=((h - f) - (c - a) + (e - g) - (d - b)) / 2,
        LS=((g - f) - (b - a) + (e - h) - (d - c)) / 2,
        FLS=(e - g - h + f) - (d - b - c + a),
        excess=(e - a) - (c - a) - (b - a) - (f - a),
    )


def subsets(row):
    kind = row["condition"]
    needs = row["must_move_block"] == "1"
    yield kind
    if needs and kind not in ("standard", "elbow", "short"):
        yield kind + "_motion"
    if kind == "novel":
        if not needs:
            yield "novel_no_motion_required"
        if row["near_train_pair"] == "0":
            yield "novel_no_match"
            if needs:
                yield "novel_no_match_motion"
        else:
            assert row["near_train_pair"] == "1"
            yield "novel_matched"


def matches(x, y):
    assert isclose(float(x), float(y), abs_tol=1e-8, rel_tol=1e-8), (x, y)


def verify(folder):
    if not __debug__:
        raise RuntimeError("Leave assertions enabled.")

    def records(name):
        with (folder / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
            yield from csv.DictReader(f)

    info = json.loads((folder / "results.json").read_text())
    counts = info["counts"]
    assert counts["predictor_calls"] == 0
    n = commands = decisions = 0
    outcomes = defaultdict(lambda: defaultdict(dict))
    components = defaultdict(float)
    identity = {}
    for row in records("episodes"):
        g = row["group"]
        n += 1
        t = int(row["first_hit"])
        w = int(row["steps"])
        assert 0 <= t <= 50 and w == (t or 50) and int(row["success"]) == int(t != 0)
        assert int(row["decisions"]) == (w + 4) // 5
        commands += w
        decisions += (w + 4) // 5
        ix = (row["condition"], row["row"])
        key = tuple(
            row[k]
            for k in (
                "cluster",
                "episode",
                "t",
                "goal_offset",
                "reset_seed",
                "history_zero",
                "must_move_block",
                "near_train_pair",
            )
        )
        assert identity.setdefault(ix, key) == key
        for label in subsets(row):
            for part in ("pusher", "block", "joint_position"):
                x = int(row["ever_" + part])
                assert x in (0, 1) and x >= int(row["success"])
                components[label, part, g] += x
            if row["first_command_mae"]:
                components[label, "first_command_mae", g] += float(row["first_command_mae"])
            slot = outcomes[label][g]
            identifier = (row["cluster"], row["row"])
            assert identifier not in slot
            slot[identifier] = t
    assert (
        n == counts["trials"] == 91920 and commands == counts["commands"] and decisions == counts["decisions"]
    )
    assert len(identity) == counts["cases_per_model"] == 11490 and len(outcomes) == 21
    full = {}
    for row in records("cells"):
        k, g = row["condition"], row["group"]
        result = outcomes[k][g]
        assert result.keys() == outcomes[k]["A"].keys() and len(result) == int(row["n"])
        assert len(set(c for c, i in result)) == int(row["clusters"])
        tags = tuple(int(row[key]) for key in ("forward", "local", "sadl"))
        assert tags == tuple(info["protocol"]["groups"][g])
        won = sum(bool(t) for t in result.values())
        assert won == int(row["success"]) == info["conditions"][k]["cells"][g]["hit"]
        assert int(row["by_step_25"]) == sum(0 < t <= 25 for t in result.values())
        matches(row["mean_steps_capped_50"], sum(t or 50 for t in result.values()) / len(result))
        rate = 100 * won / len(result)
        matches(row["percent"], rate)
        full.setdefault(k, {})[g] = rate
    assert len(full) == 21
    split_parts = {}
    for row in records("components"):
        k, metric = row["condition"], row["metric"]
        split_parts[k, metric] = {g: float(row[g]) for g in "ABCDEFGH"}
        scale = 1 if metric == "first_command_mae" else 100
        for g in "ABCDEFGH":
            if metric == "success":
                matches(row[g], full[k][g])
            else:
                matches(row[g], scale * components[k, metric, g] / len(outcomes[k][g]))
        if scale == 100:
            matches(row["forward_effect"], direct({g: float(row[g]) for g in "ABCDEFGH"})["F"])
    for row in records("component_effects"):
        k, metric, term = row["condition"], row["metric"], row["contrast"]
        rates = split_parts[k, metric]
        expected = direct(rates)
        if term in expected:
            matches(row["effect"], expected[term])
        if "-" in term:
            matches(row["effect"], rates[term[0]] - rates[term[-1]])
    contrasts = {}
    for k, rates in full.items():
        contrasts[k] = direct(rates)
    for row in records("effects"):
        k, term = row["condition"], row["contrast"]
        matches(info["conditions"][k]["effects"][term]["effect"], row["effect"])
        if k not in contrasts:
            continue
        if term in contrasts[k]:
            matches(row["effect"], contrasts[k][term])
        if "-" in term:
            left, right = term.split("-")
            matches(row["effect"], full[k][left] - full[k][right])
            a, b = outcomes[k][left], outcomes[k][right]
            assert int(row["gain"]) == sum(bool(a[i]) and not b[i] for i in a)
            assert int(row["drop"]) == sum(bool(b[i]) and not a[i] for i in b)
    for sheet in ("clusters", "progress"):
        for row in records(sheet):
            k = row["condition"]
            rates = {}
            for g, res in outcomes[k].items():
                if sheet == "clusters":
                    values = [t for (c, _), t in res.items() if c == row["cluster"]]
                    wins = sum(bool(t) for t in values)
                else:
                    values = res.values()
                    limit = int(row["by_step"])
                    wins = sum(0 < t <= limit for t in values)
                assert len(values) == int(row["n"]) and wins == int(row[g + "_success"])
                rates[g] = 100 * wins / len(values)
            for term, x in direct(rates).items():
                if term != "excess":
                    matches(row[term], x)
    features = {row["group"]: row for row in records("frozen")}
    assert set(features) == set("ABCDEFGH")
    for row in records("frozen_effects"):
        metric = row["probe"]
        rates = {g: float(features[g][metric]) for g in features}
        term = row["contrast"]
        check = direct(rates)
        if term in check:
            matches(row["effect"], check[term])
        if "-" in term:
            matches(row["effect"], rates[term[0]] - rates[term[-1]])
    spectra = defaultdict(list)
    for row in records("spectrum"):
        spectra[row["group"], row["split"], row["layer"]].append(row)
    assert len(spectra) == 32
    for (g, split, layer), rows in spectra.items():
        stats = info["spectra"][g][split + "_" + layer]
        eig = [float(row["eigenvalue"]) for row in rows]
        assert len(eig) == 192 and eig == sorted(eig, reverse=True) and min(eig) >= 0
        weights = [v / sum(eig) for v in eig]
        rank = exp(-sum(w * log(w) for w in weights if w))
        matches(rank, stats["effective_rank"])
        matches(weights[0], stats["top_fraction"])
        for i, row in enumerate(rows):
            assert int(row["component"]) == i + 1 and int(row["n"]) == stats["n"]
            matches(row["fraction"], weights[i])
            matches(row["centered_energy_fraction"], stats["centered_energy_fraction"])
            matches(row["effective_rank"], rank)
    train = list(records("training"))
    assert len(train) == 8 and {r["seed"] for r in train} == {"3072"}
    assert len({r["model_sha256"] for r in train}) == 8
    print("Verified", n, "recorded trials in", len(full), "conditions and subsets.")
    print("Primary estimates in percentage points", {k: round(x, 3) for k, x in contrasts["novel"].items()})


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "folder",
        type=Path,
        nargs="?",
        default=here if (here / "cells.csv").exists() else here.parent / "summary",
    )
    verify(parser.parse_args().folder)
