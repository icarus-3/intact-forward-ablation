"""Describe compute and denominators. Do not use diagnostics for any model selection."""

import math, json
import numpy as np
from common import read, aliases, sha
from evidence import table, interval


def compute(models, where):
    metrics = []
    for k, m in models.items():
        if k in ("B", "P", "D") or not (m["steps"] == 6400 and m["train_seed"] == 3072):
            continue
        run = aliases(k) / "3072"
        fit = read(run / "fit.json")
        env = fit["apparatus"]
        log = run / "metrics.jsonl"
        assert sha(log) == fit.get("metrics", fit.get("history"))
        values = [json.loads(x) for x in log.read_text().splitlines()]
        assert values[0]["step"] == 1 and values[-1]["step"] == 6400
        timings = [read(run / f"runs/test/{i:03}.json") for i in range(50)]
        measured = [float(x["seconds"]) for x in timings]
        times = [float(x["median_inference_ms"]) for x in timings]
        reserve = max(x.get("memory_mib", x.get("vram")) for x in values)
        assert fit["seconds"] > 0 and 0 < reserve < 16 * 1024 and min(times) > 0
        metrics.append(
            dict(
                model=k,
                seed=m["train_seed"],
                data=m["dataset"],
                demonstrations=m["demonstrations"],
                steps=fit["steps"],
                batch=fit["batch"],
                python=env["python"],
                pytorch=env["torch"],
                gpu=env["gpu"],
                training_seconds=round(fit["seconds"], 2),
                peak_reserved_mib=reserve,
                episodes=50,
                episode_sum_s=round(sum(measured), 2),
                median_episode_s=round(float(np.median(measured)), 2),
                episode_median_inference_ms=round(float(np.median(times)), 3),
                commands=sum(q["commands"] for q in timings),
            )
        )
    table(where / "compute.csv", metrics)
    return metrics


def exact(x, y):
    m = x + y
    return min(1.0, 2 * sum(math.comb(m, j) for j in range(min(x, y) + 1)) / 2**m)


def supplemental(stats, where):
    rows = stats["retry_rows"]
    match = stats["retry"]["matched"]
    clean_groups = []
    for arm in ["unchanged", "visual", "timer"]:
        allr = [r for r in rows if r["arm"] == arm and r["kind"] == "slip"]
        eligible = [x for x in allr if x["effective"]]
        pair = [x for x in eligible if x["seed"] in {r["seed"] for r in match}]
        assert [x["grounded_retry"] for x in pair] == [x[arm] for x in match]
        for category, items in (("attempted", allr), ("effective", eligible), ("matched", pair)):
            yes = sum(x["grounded_retry"] for x in items)
            anyheld = sum(x["held"] for x in items)
            elapsed = [r["decision_delay"] for r in items if r["effective_detection"]]
            lower, upper = interval(yes, len(items))
            clean_groups.append(
                dict(
                    arm=arm,
                    denominator=category,
                    n=len(items),
                    held=anyheld,
                    active_retry_held=yes,
                    ran_early=sum(
                        x["event_at"] is not None and x["retry"] is not None and x["retry"] < x["event_at"]
                        for x in items
                    ),
                    detected_after=sum(x["effective_detection"] for x in items),
                    median_delay_commands=float(np.median(elapsed)) if elapsed else None,
                    held_without_active_retry=anyheld - yes,
                    wilson_lower=lower,
                    wilson_upper=upper,
                )
            )
    table(where / "retry_denominators.csv", clean_groups)
    contrasts = []

    def contrast(topic, method, control, first_only, other_only, n):
        assert 0 <= first_only + other_only <= n and n
        contrasts.append(
            dict(
                topic=topic,
                method=method,
                control=control,
                n=n,
                only_method=first_only,
                only_control=other_only,
                concordant=n - first_only - other_only,
                change_pp=round((first_only - other_only) * 100 / n, 3),
                mcnemar_two_sided=exact(first_only, other_only),
            )
        )

    def paired(b, a, one, two, topic):
        assert len(a) == len(b) and len(a) > 0
        contrast(
            topic,
            one,
            two,
            sum(x and not y for x, y in zip(b, a, strict=True)),
            sum(y and not x for x, y in zip(b, a, strict=True)),
            len(a),
        )

    for arm, control in (("visual", "unchanged"), ("timer", "unchanged"), ("visual", "timer")):
        paired([x[arm] for x in match], [x[control] for x in match], arm, control, "active_matched")
    for r in stats["probes"]["visual"]:
        contrast(
            "feedback_" + r["kind"],
            "live",
            "clean_recording",
            r["only_realtime"],
            r["only_recorded"],
            r["eligible"],
        )
    for r in stats["interventions"]["paired"]:
        contrast("branch_" + r["kind"], "corrected", "continued", r["only_mix"], r["only_clean"], r["n"])
    for kind in ("move", "clean", "bump", "slip"):
        conditions = {}
        for tag in ("act_img_rel64", "extra_clean", "extra_recovery"):
            q = [r for r in stats["observed"] if r["tag"] == tag and r["kind"] == kind]
            assert len(q) == 16
            conditions[tag] = q
        for tag, control in (("extra_recovery", "extra_clean"), ("extra_recovery", "act_img_rel64")):
            x, y = conditions[tag], conditions[control]
            assert [r["seed"] for r in x] == [r["seed"] for r in y]
            field = "held" if kind == "clean" else "strict"
            paired([r[field] for r in x], [r[field] for r in y], tag, control, "all_attempts_" + kind)
    table(where / "disturbance_pairs.csv", contrasts)
    from common import OUT
    from retry_filter import visual, score, STATS

    model = read(STATS)
    observation = []
    for path in sorted((OUT / "sensor_pair/release").glob("*.npz")):
        with np.load(path) as release, np.load(path.parent.parent / "stay" / path.name) as stay:
            result = dict(index=int(path.stem))
            for name, source in (("release", release), ("stay", stay)):
                u = source["trace"][-1]
                value = score(visual(source["end"]), model)
                result[name + "_end_touch"] = bool(u[10] > 0)
                result[name + "_end_table"] = bool(u[-1])
                result[name + "_end_alarm"] = bool(value is not None and value > model["cut"])
            observation.append(result)
    assert len(observation) == stats["sensor"]["eligible"]
    table(where / "sensor_end.csv", observation)
    sensor_total = {k: sum(r[k] for r in observation) for k in observation[0] if k != "index"}
    return dict(retry_detail=clean_groups, matched_tests=contrasts, sensor_total=sensor_total)
