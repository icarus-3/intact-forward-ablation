"""Compute the fixed 2^3 comparisons, including transfer and representation diagnostics."""

import argparse
import csv
from pathlib import Path
import numpy as np
from design import GROUPS, ROOT, RESULTS, read, write
from locations import SOURCES, GEOMS
from contrasts import (
    CONTRASTS,
    LABELS,
    DRAWS,
    BS_SEED,
    boot_rates,
    contrast_stats,
    evaluate,
    probe_contrasts,
    unequal_gap,
    test as test_contrasts,
)
from verify import verify, validity, arrays
from probe_math import score
from responses import measure
from intent_probe import confirm
from components import events, decompose
from pose_control import pose_control
from spectrum import spectrum


def csv_file(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def raw_outcomes(base, output, cases, probe_data):
    actual = {}
    all_parts = {}
    with (output / "episodes.csv").open("w", encoding="utf-8-sig", newline="") as dest:
        w = csv.writer(dest)
        w.writerow(
            [
                "group",
                "condition",
                "row",
                "cluster",
                "episode",
                "t",
                "goal_offset",
                "reset_seed",
                "history_zero",
                "must_move_block",
                "near_train_pair",
                "ever_pusher",
                "ever_block",
                "ever_joint_position",
                "first_command_mae",
                "success",
                "first_hit",
                "steps",
                "decisions",
                "final_joint_distance",
                "final_angle_degrees",
            ]
        )
        counts = commands = forwards = 0
        for name, (src, cold) in SOURCES.items():
            d = cases[src]
            motion = validity(d)
            values = []
            components = {}
            mae = []
            for g in LABELS:
                file = base / g / "traces" / name
                info = read(file.with_suffix(".json"))
                counts += info["counts"]["actor_examples"]
                forwards += info["counts"]["predictor"]
                with np.load(file.with_suffix(".npz")) as records:
                    first = records["first"]
                    length = np.where(first > 0, first, 50)
                    last = records["states"][np.arange(len(length)), length]
                    delta = last - d["target"]
                    distance = np.sqrt((delta[:, :4] ** 2).sum(1))
                    angle = np.rad2deg(np.abs((delta[:, 4] + np.pi) % (2 * np.pi) - np.pi))
                    extra, error = events(
                        records, d, first > 0, probe_data if name in ("novel", "cold", "far") else None
                    )
                    for k, arr in extra.items():
                        components.setdefault(k, []).append(arr)
                    if error is not None:
                        mae.append(error)
                values.append(first)
                commands += int(length.sum())
                for i, hit in enumerate(first):
                    w.writerow(
                        [
                            g,
                            name,
                            i,
                            d["cluster"][i],
                            d["episode"][i],
                            d["start"][i],
                            int(d["horizon"]),
                            d["reset_seed"][i],
                            int(cold),
                            int(motion[i]),
                            int(d["near"][i]) if "near" in d else "",
                            int(extra["pusher"][i]),
                            int(extra["block"][i]),
                            int(extra["joint_position"][i]),
                            float(error[i]) if error is not None else "",
                            int(hit > 0),
                            hit,
                            length[i],
                            (length[i] + 4) // 5,
                            round(distance[i], 6),
                            round(angle[i], 6),
                        ]
                    )
            actual[name] = np.column_stack(values)
            all_parts[name] = (
                {k: np.column_stack(x) for k, x in components.items()},
                np.column_stack(mae) if mae else None,
            )
    assert counts == sum(int(((np.where(a == 0, 50, a) + 4) // 5).sum()) for a in actual.values())
    return (
        actual,
        all_parts,
        dict(
            decisions=counts,
            commands=commands,
            predictor_calls=forwards,
            trials=sum(x.size for x in actual.values()),
            cases_per_model=sum(len(x) for x in actual.values()),
        ),
    )


def task_effects(actual, cases):
    results = {}
    success = {name: (v > 0).astype("float64") for name, v in actual.items()}
    for name, y in success.items():
        d = cases[SOURCES[name][0]]
        clusters = d["cluster"]

        def summarize_subset(key, keep):
            results[key] = evaluate(y[keep], clusters[keep])
            for i, g in enumerate(LABELS):
                first = actual[name][keep, i]
                results[key]["cells"][g].update(
                    by25=int(((first > 0) & (first <= 25)).sum()),
                    mean_steps=float(np.where(first > 0, first, 50).mean()),
                )

        summarize_subset(name, slice(None))
        if name in ("novel", "cold", "origin", "seen", "far", "p0", "p0cold"):
            part = validity(d)
            summarize_subset(name + "_motion", part)
            if name == "novel":
                summarize_subset("novel_no_motion_required", ~part)
                novel = ~d["near"]
                summarize_subset("novel_no_match", novel)
                summarize_subset("novel_matched", ~novel)
                summarize_subset("novel_no_match_motion", part & novel)
    for name, x, y in [
        ("far_minus_novel", "far", "novel"),
        ("cold_minus_novel", "cold", "novel"),
        ("short_minus_standard", "short", "standard"),
        ("elbow_minus_standard", "elbow", "standard"),
    ]:
        d = cases[SOURCES[x][0]]
        other = cases[SOURCES[y][0]]
        np.testing.assert_array_equal(d["initial"], other["initial"])
        np.testing.assert_array_equal(d["reset_seed"], other["reset_seed"])
        results[name] = contrast_stats(boot_rates(success[x] - success[y], d["cluster"]))
    unseen = (success["short"] + success["elbow"]) / 2
    k = cases["standard"]["cluster"]
    results["new_shapes"] = contrast_stats(boot_rates(unseen, k))
    results["shape_transfer_delta"] = contrast_stats(boot_rates(unseen - success["standard"], k))
    results["novel_minus_seen"] = unequal_gap(
        success["novel"], success["seen"], cases["novel"]["cluster"], cases["seen"]["cluster"]
    )
    # The training-reference gap is descriptive. The two initial-state populations differ.
    return results


def group_checks(actual, cases, output, tasks):
    """Show the contributing clusters and time course. No additional control runs."""
    from contrasts import EFFECTS

    clusters = []
    timings = []
    endpoints = {}
    for name, outcome in actual.items():
        d = cases[SOURCES[name][0]]
        masks = {name: np.ones(len(outcome), bool)}
        if name not in GEOMS:
            masks[name + "_motion"] = validity(d)
        if name == "novel":
            masks.update(
                novel_no_match=~d["near"],
                novel_no_match_motion=validity(d) & ~d["near"],
                novel_matched=d["near"],
                novel_no_motion_required=~validity(d),
            )
        for test, mask in masks.items():
            ids = d["cluster"][mask]
            first = outcome[mask]
            result = tasks[test]
            assert len(first) == result["n"]

            def describe(ok):
                rates = 100.0 * ok.mean(axis=0)
                row = {"n": len(ok)}
                row.update({g + "_success": int(v) for g, v in zip(LABELS, ok.sum(0))})
                row.update({k: float(CONTRASTS[k] @ rates) for k in EFFECTS})
                return row

            strata = [
                dict(condition=test, cluster=int(c), **describe(first[ids == c] > 0)) for c in np.unique(ids)
            ]
            clusters.extend(strata)
            assert len(strata) == result["clusters"]
            f = np.array([x["F"] for x in strata])
            flow = []
            for t in range(5, 51, 5):
                row = describe((first > 0) & (first <= t))
                timings.append(dict(condition=test, by_step=t, **row))
                flow.append(dict(step=t, **row))
            for k in EFFECTS:
                avg = np.average([p[k] for p in strata], weights=[p["n"] for p in strata])
                assert abs(avg - result["effects"][k]["effect"]) < 1e-8
                assert abs(flow[-1][k] - avg) < 1e-8
            for g in LABELS:
                assert flow[-1][g + "_success"] == result["cells"][g]["hit"]
                assert flow[4][g + "_success"] == result["cells"][g]["by25"]
            endpoints[test] = dict(
                fwd_positive=int((f > 1e-8).sum()),
                fwd_negative=int((f < -1e-8).sum()),
                fwd_tied=int((np.abs(f) <= 1e-8).sum()),
                fwd_positive_by_pair={
                    key: sum(a[key[0] + "_success"] > a[key[2] + "_success"] for a in strata)
                    for key in ("C-A", "D-B", "H-F", "E-G")
                },
                median=float(np.median(f)),
                trajectory=flow,
            )
    assert set(endpoints) == {key for key, value in tasks.items() if "n" in value}
    csv_file(output / "clusters.csv", clusters)
    csv_file(output / "progress.csv", timings)
    return endpoints


def representation(base, cases, pd):
    collected = {}
    observed = {}
    expert = {}
    pose = cases["novel"]["cluster"]
    geometry = {k: cases[k]["initial"] for k in GEOMS}
    scores = {}
    regions = {}
    response_mask = None
    for label in LABELS:
        folder = base / label
        m = arrays(folder / "moments.npz")
        raw = read(folder / "probe.json")
        v, errors = score(m, pd, geometry, return_errors=True)
        slopes, resp, ind = measure(m, pd, base / "protocol", return_errors=True)
        pose_control(m, pd, base / "protocol", v, errors, slopes, resp, ind)
        act, action_errors = confirm(base, label, pd, m)
        for key, value in action_errors.items():
            expert.setdefault(key, []).append(value)
        if response_mask is None:
            response_mask = ind
        np.testing.assert_array_equal(response_mask, ind)
        scores[label] = dict(**v, **act, **{"counter_" + k: x for k, x in slopes.items()})
        for name in [
            "h_now",
            "z_now",
            "h_5",
            "h_25",
            "z_5",
            "z_25",
            "hist_h_5",
            "hist_h_25",
            "hist_z_5",
            "hist_z_25",
            "hist_pose_z_5",
            "hist_pose_z_25",
            "hist_cmd_z_5",
            "hist_cmd_z_25",
            "hist_cmd_h_5",
            "hist_cmd_h_25",
        ]:
            collected.setdefault(name, []).append(errors[name])
        for name in ["h", "z", "hist_h", "hist_z", "hist_pose_z"]:
            observed.setdefault("counter_" + name, []).append(resp[name])
        extra = read(folder / "intent.json")["scores"]
        for coef, perf in raw["sensitivity"].items():
            regions.setdefault(coef, {}).update({label: dict(**perf, **extra[coef])})
    summary = {key: probe_contrasts(cases_errors, pose) for key, cases_errors in collected.items()}
    summary.update({key: probe_contrasts(err, pose) for key, err in expert.items()})
    summary.update(
        {key: probe_contrasts(cases_errors, pose[response_mask]) for key, cases_errors in observed.items()}
    )
    for key, res in summary.items():
        for label in LABELS:
            np.testing.assert_allclose(res["cells"][label]["effect"], scores[label][key], atol=1e-9)
    return dict(values=scores, effects=summary, sensitivity=regions)


def summaries(base, output):
    test_contrasts()
    cases, data = verify(base, LABELS)
    output.mkdir(exist_ok=True, parents=True)
    actual, all_parts, counts = raw_outcomes(base, output, cases, data)
    print("Summary counts", counts)
    tasks = task_effects(actual, cases)
    components, component_rows, component_effects = decompose(all_parts, cases, tasks)
    csv_file(output / "components.csv", component_rows)
    csv_file(output / "component_effects.csv", component_effects)
    contributions = group_checks(actual, cases, output, tasks)
    probes = representation(base, cases, data)
    spectra = {}
    eigenvalues = []
    for label in LABELS:
        spectra[label], vals = spectrum(arrays(base / label / "moments.npz"))
        eigenvalues.extend(dict(group=label, **v) for v in vals)
    csv_file(output / "spectrum.csv", eigenvalues)
    training = {label: read(base / label / "train/training.json") for label in LABELS}
    deployed = {
        read(base / g / "traces" / f"{name}.json")["deployed_parameters"] for g in LABELS for name in SOURCES
    }
    assert len(deployed) == 1
    counts.update(deployed_parameters=int(next(iter(deployed))))
    records = [read(base / g / "simulation" / (k + ".json")) for g in LABELS for k in SOURCES]
    assert sum(r["commands"] for r in records) == counts["commands"]
    counts.update(
        physics_replays=sum(r["trials"] for r in records),
        max_state_error=max(r["max_state_difference"] for r in records),
    )
    timing = base / "protocol/timing.json"
    clock = read(timing) if timing.is_file() else None
    if clock:
        stages = clock["stages"]
        assert "".join(t["group"] for t in stages) == "EAHBDFCG"
        for t in stages:
            assert t["train_loop_s"] == training[t["group"]]["seconds"]
            assert t["train_end_utc"] - t["start_utc"] == t["train_process_s"]
            assert t["assessment_end_utc"] - t["assessment_start_utc"] == t["assessment_s"]
        assert clock["elapsed_s"] == stages[-1]["assessment_end_utc"] - stages[0]["start_utc"]
        csv_file(output / "timing.csv", stages)
    result = dict(
        protocol=dict(
            groups=GROUPS,
            seed=3072,
            resamples=DRAWS,
            bootstrap_seed=BS_SEED,
            contrasts={k: v.tolist() for k, v in CONTRASTS.items()},
        ),
        counts=counts,
        training=training,
        timing=clock,
        conditions=tasks,
        components=components,
        contributions=contributions,
        probes=probes,
        spectra=spectra,
        performance=read(base / "protocol/speed.json"),
        geometry=read(base / "protocol/geometry.json"),
        controlled=read(base / "protocol/responses.json"),
        overlap=read(base / "protocol/overlap.json"),
    )
    csv_file(
        output / "cells.csv",
        [
            dict(
                group=g,
                forward=GROUPS[g][0],
                local=GROUPS[g][1],
                sadl=GROUPS[g][2],
                condition=name,
                n=entry["n"],
                clusters=entry["clusters"],
                success=row["hit"],
                percent=row["effect"],
                lo95=row["low"],
                hi95=row["high"],
                by_step_25=row.get("by25", ""),
                mean_steps_capped_50=row.get("mean_steps", ""),
            )
            for name, entry in tasks.items()
            if "n" in entry
            for g, row in entry["cells"].items()
        ],
    )
    csv_file(
        output / "effects.csv",
        [
            dict(condition=name, contrast=k, unit="percentage points", **row)
            for name, entry in tasks.items()
            for k, row in entry["effects"].items()
        ],
    )
    csv_file(output / "frozen.csv", [dict(group=g, **probes["values"][g]) for g in LABELS])
    csv_file(
        output / "frozen_effects.csv",
        [
            dict(probe=name, contrast=k, unit="R2", **row)
            for name, entry in probes["effects"].items()
            for k, row in entry["effects"].items()
        ],
    )
    csv_file(output / "training.csv", [training[g] for g in LABELS])
    write(output / "results.json", result)
    print(
        "Primary effects",
        [(k, round(tasks["novel"]["effects"][k]["effect"], 3)) for k in list(CONTRASTS)[:7]],
    )
    print("Wrote summary and CSV files", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=RESULTS)
    parser.add_argument("--out", type=Path, default=ROOT / "summary")
    a = parser.parse_args()
    summaries(a.data, a.out)
