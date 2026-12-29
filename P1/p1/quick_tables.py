"""Short Chinese result tables. The raw CSV files contain the full-precision estimates."""

from check_push import read, SEEDS, GROUPS, SIX
from metrics import OUT, table

TESTS = dict(novel="留出起点", cold="清空历史", standard="标准 T", short="短 T", elbow="L 形", far="远目标")
NAMES = {
    "B": "B/B",
    "D": "D/D",
    "BD": "B/D",
    "BD_lin": "B/D 对齐",
    "DB": "D/B",
    "DB_lin": "D/B 对齐",
    "frozen_B": "冻结 B",
    "frozen_D": "冻结 D",
}
KEYS = {
    "D-B": "Forward 独立贡献",
    "E-D": "SADL 增量",
    "frozen_D-B": "冻结重训 D−B",
    "frozen_change": "冻结后差距变化",
    "h_D-B": "只冻 ViT 重训差",
    "BD_lin-raw": "B/D 对齐改善",
    "DB_lin-raw": "D/B 对齐改善",
    "BD-native": "B/D 相对 D/D",
    "DB-native": "D/B 相对 B/B",
    "BD_lin-native": "B/D 对齐相对 D/D",
    "DB_lin-native": "D/B 对齐相对 B/B",
}
FACTOR_LABELS = {"F": "Forward", "L": "Local", "S": "SADL"}
PRIMARY = ("F", "L", "S", "FL", "FS", "LS", "FLS")


def conditional(fact):
    """Break down each effect while holding the remaining switches fixed."""
    from itertools import product
    import numpy as np

    controls = {tuple(v): g for g, v in GROUPS.items()}
    for term in PRIMARY[:6]:
        name = " × ".join(FACTOR_LABELS[k] for k in term)
        others = [k for k in FACTOR_LABELS if k not in term]
        parts = []
        for flags in product((0, 1), repeat=len(others)):
            fixed = dict(zip(others, flags))
            setting = "、".join(FACTOR_LABELS[k] + (" 开" if v else " 关") for k, v in fixed.items())
            if len(term) == 1:
                low, high = [controls[tuple(fixed.get(k, v) for k in FACTOR_LABELS)] for v in (0, 1)]
                key = high + "-" + low
                display = high + " − " + low
            else:
                key = term + "_" + others[0] + str(flags[0])
                a, b, c, d = [
                    controls[tuple((fixed | dict(zip(term, bit)))[k] for k in FACTOR_LABELS)]
                    for bit in product((0, 1), repeat=2)
                ]
                display = f"({d} − {b}) − ({c} − {a})"
                assert np.allclose(
                    np.array(fact[d + "-" + b]["by_seed"]) - fact[c + "-" + a]["by_seed"],
                    fact[key]["by_seed"],
                )
            x = fact[key]
            parts.append(x["by_seed"])
            yield name, setting, display, x
        assert np.allclose(np.mean(parts, axis=0), fact[term]["by_seed"])
        if len(term) == 2:
            assert np.allclose(np.subtract(parts[1], parts[0]), fact["FLS"]["by_seed"])


def val(x):
    return round(float(x), 5)


def row(label, q):
    return {
        "配对对照": label,
        **{str(s): val(d) for s, d in zip(SEEDS, q["by_seed"])},
        "平均差（百分点）": val(q["mean"]),
        "区间下限": val(q["lo"]),
        "区间上限": val(q["hi"]),
        "正向种子数": q["pos"],
        "负向种子数": q["neg"],
    }


def push():
    u = read(OUT / "statistics.json")
    assert u["seeds"] == SEEDS
    a = []
    b = []
    for k in SIX:
        name = TESTS[k]
        v = u["conditions"][k]
        meta = {"条件": name, "每种子回合": v["n"]}
        for j, seed in enumerate(SEEDS):
            a.append(
                {
                    **meta,
                    "训练种子": str(seed),
                    **{label: val(v["rates"][col]["by_seed"][j]) for col, label in NAMES.items()},
                }
            )
        a.append(
            {
                **meta,
                "训练种子": "等权均值",
                **{label: val(v["rates"][col]["mean"]) for col, label in NAMES.items()},
            }
        )
        for name, label in KEYS.items():
            if name in v["effects"]:
                b.append({**meta, **row(label, v["effects"][name])})
    table("速查/01_交换与重训成功率.csv", a)
    table("速查/02_配对差.csv", b)
    r = u["conditions"]["novel"]
    groups = []
    for name, bits in GROUPS.items():
        stats = r["rates"][name]
        groups.append(
            {
                "组别": name,
                **dict(zip(("Forward", "Local", "SADL"), [int(i) for i in bits])),
                **{str(s): val(x) for s, x in zip(SEEDS, stats["by_seed"])},
                "均值（%）": val(stats["mean"]),
            }
        )
    table("速查/03_八组留出起点.csv", groups)
    effects = []
    for label in PRIMARY:
        x = r["factorial"][label]
        title = " × ".join(FACTOR_LABELS[i] for i in label)
        effects.append(
            {
                "因子": title,
                **{str(s): val(v) for s, v in zip(SEEDS, x["by_seed"])},
                "均值（百分点）": val(x["effect"]),
                "同时区间下限": val(x["sim_low"]),
                "同时区间上限": val(x["sim_high"]),
            }
        )
    table("速查/04_协同.csv", effects)
    rows = [
        {
            "考察因素": name,
            "固定条件": setting,
            "对照": display,
            **{str(s): val(v) for s, v in zip(SEEDS, x["by_seed"])},
            "均值（百分点）": val(x["effect"]),
            "单项区间下限": val(x["low"]),
            "单项区间上限": val(x["high"]),
        }
        for name, setting, display, x in conditional(r["factorial"])
    ]
    assert len(rows) == 18
    table("速查/07_固定其他开关.csv", rows)


def robot():
    tests = []
    for task, caption in [("adjust_bottle", "调瓶"), ("grab_roller", "抓滚筒")]:
        for v, tag in [
            ("clean_test", "从初态独立完成"),
            ("guided_test", "训练均值轨迹辅助"),
            ("clean_held", "留出示范初态"),
            ("clean_approach", "专家接近后"),
            ("clean_pinch", "专家闭爪前"),
        ]:
            z = read(OUT / f"robotwin/{task}_{v}.json")
            assert z["seeds"] == SEEDS
            for k, title in [
                ("success", "完整成功"),
                ("contact", "触物"),
                ("contact_closed", "闭爪触物"),
                ("grasp", "闭爪触物抬升"),
                ("sustained", "持续三步"),
            ]:
                extra = v == "guided_test"
                x = z["summary"][k]["paired"] if extra else z["metrics"][k]
                e = x["effects"]["D-B"]
                assert all(len(q["hits"]) == 3 for q in x["rates"].values())
                r = {
                    "任务": caption,
                    "条件": tag,
                    "判定": title,
                    "每组每种子回合": z["n"],
                    **{g + str(s) + " 成功数": h for g in "BD" for s, h in zip(SEEDS, x["rates"][g]["hits"])},
                    "纯轨迹（%）": val(z["summary"][k]["reference_rate"]) if extra else "",
                    **{g + " 均值（%）": val(x["rates"][g]["mean"]) for g in "BD"},
                    **row("D−B", e),
                }
                if not sum(sum(t["hits"]) for t in x["rates"].values()):
                    r["区间下限"] = r["区间上限"] = "全零，无法估计"
                tests.append(r)
    table("速查/05_RoboTwin.csv", tests)


def updates():
    tests = []
    for task, caption in [("adjust_bottle", "调瓶"), ("grab_roller", "抓滚筒")]:
        data = read(OUT / f"robotwin/{task}_still.json")
        assert data["seeds"] == SEEDS and data["first_block_verified"] and data["n"] == 50
        for k, label in [
            ("success", "完整成功"),
            ("contact_closed", "闭爪触物"),
            ("grasp", "闭爪触物抬升"),
            ("sustained", "持续三步"),
        ]:
            x = data["metrics"][k]
            for g in ["B", "D", "D-B"]:
                which = "effects" if g == "D-B" else "rates"
                z = x["updates"][g]
                r = {
                    "任务": caption,
                    "判定": label,
                    "组别或组间差": g,
                    "每组每种子场景": data["n"],
                    "前两列数值单位": "百分点" if g == "D-B" else "%",
                    "每五步读图": val(x["live"][which][g]["mean"]),
                    "只用初始图": val(x["still"][which][g]["mean"]),
                    **row("实时减首帧", z),
                }
                if x["all_zero"] or (
                    g != "D-B" and x["live"]["rates"][g]["mean"] == x["still"]["rates"][g]["mean"] == 0
                ):
                    r["区间下限"] = r["区间上限"] = "全零，无法估计"
                tests.append(r)
    table("速查/06_实时视觉反馈.csv", tests)


if __name__ == "__main__":
    push()
    robot()
    updates()
